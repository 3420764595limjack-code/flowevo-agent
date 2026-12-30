import argparse
import json
import os
import sqlite3
import sys
import tempfile
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from flowevo.case_rag import LocalCaseRetriever
from flowevo.config import FlowEvoSettings
from flowevo.engine import CMLRAEngine
from flowevo.investigator import run_investigation
from flowevo.ood import PrototypeOODDetector
from flowevo.schemas import ModelVersionInfo
from flowevo.store import FlowEvoStore

DEFAULT_EMB_NPZ = Path(
    os.getenv("FLOWEVO_EVAL_EMB_NPZ", str(ROOT / "data" / "flowevo" / "tls_s0_s1_emb.npz"))
)
DEFAULT_CASES_JSON = ROOT / "eval" / "investigator_cases.json"
DEFAULT_KB_JSON = ROOT / "data" / "flowevo" / "case_kb.json"
DEFAULT_REPORT_JSON = ROOT / "eval" / "eval_report.json"


def _load_or_synthesize_tls_cache(emb_npz: Path) -> dict[str, np.ndarray]:
    if emb_npz.exists():
        tls_raw = np.load(emb_npz)
        return {k: tls_raw[k] for k in ("embs", "scores", "labels")}
    rng = np.random.default_rng(42)
    dim = 2048
    centers = rng.normal(size=(8, dim)).astype(np.float32)
    centers /= np.maximum(np.linalg.norm(centers, axis=1, keepdims=True), 1e-12)
    embs_list, scores_list, labels_list = [], [], []
    for c in range(8):
        n = 180 if c < 6 else 220
        pts = centers[c][None, :] + rng.normal(scale=0.015, size=(n, dim)).astype(np.float32)
        pts /= np.maximum(np.linalg.norm(pts, axis=1, keepdims=True), 1e-12)
        sc = pts @ centers[:6].T
        embs_list.append(pts)
        scores_list.append(sc.astype(np.float32))
        labels_list.append(np.full(n, c, dtype=np.int64))
    return {
        "embs": np.concatenate(embs_list, axis=0),
        "scores": np.concatenate(scores_list, axis=0),
        "labels": np.concatenate(labels_list, axis=0),
    }


def _seed_base_versions(store: FlowEvoStore) -> None:
    store.register_version(
        ModelVersionInfo(
            version="v1.0",
            parent_version=None,
            stage=0,
            seen_classes=list(range(6)),
            class_names={i: f"C{i}" for i in range(6)},
            model_path="s0_delivery.pt",
            memory_path="s0_memory.pt",
            storage_bytes=3187759,
            status="archived",
            metrics={"accuracy": 0.9722, "latency_ms": 0.397},
        )
    )
    store.register_version(
        ModelVersionInfo(
            version="v1.1",
            parent_version="v1.0",
            stage=1,
            seen_classes=list(range(8)),
            class_names={i: f"C{i}" for i in range(8)},
            model_path="s1_delivery.pt",
            memory_path="s1_memory.pt",
            storage_bytes=4313923,
            status="production",
            metrics={
                "accuracy": 0.9597,
                "old_acc": 0.9648,
                "new_acc": 0.9444,
                "old_to_new_error_rate": 0.0185,
                "latency_ms": 0.397,
                "reload_verified": 1.0,
            },
        )
    )
    store.register_version(
        ModelVersionInfo(
            version="v1.2-bad",
            parent_version="v1.1",
            stage=2,
            seen_classes=list(range(10)),
            class_names={i: f"C{i}" for i in range(10)},
            model_path="s1_delivery.pt",
            memory_path="s1_memory.pt",
            storage_bytes=4313923,
            status="rolled_back",
            metrics={
                "accuracy": 0.8067,
                "old_acc": 0.8808,
                "old_acc_drop": 0.0789,
                "new_acc": 0.912,
                "old_to_new_error_rate": 0.1581,
                "reload_verified": 1.0,
            },
        )
    )


def _setup_fixture(
    fixture: str,
    td: Path,
    shared_retriever: LocalCaseRetriever,
    tls_cache: dict[str, np.ndarray],
) -> tuple[CMLRAEngine, Path | None]:
    cfg = FlowEvoSettings(DATA_DIR=td, SQLITE_PATH=td / "eval.db", MIN_CLUSTER_SIZE=20)
    store = FlowEvoStore(cfg.SQLITE_PATH)
    engine = CMLRAEngine(cfg, store)
    engine.case_retriever = shared_retriever
    _seed_base_versions(store)
    engine._active_version = "v1.1"

    embs, scores, labels = tls_cache["embs"], tls_cache["scores"], tls_cache["labels"]
    rng = np.random.default_rng(42)
    fit_idx, cal_idx, eval_k_idx = [], [], []
    for c in range(6):
        idx = np.where(labels == c)[0]
        rng.shuffle(idx)
        n_fit, n_cal = int(len(idx) * 0.7), int(len(idx) * 0.1)
        fit_idx.append(idx[:n_fit])
        cal_idx.append(idx[n_fit : n_fit + n_cal])
        eval_k_idx.append(idx[n_fit + n_cal :])
    fit_i = np.concatenate(fit_idx)
    cal_i = np.concatenate(cal_idx)
    eval_k = np.concatenate(eval_k_idx)
    eval_u = np.where(labels >= 6)[0]

    det = PrototypeOODDetector(distance_threshold=0.35, min_cluster_size=20, knn_k=10)
    det.fit_prototypes(embs[fit_i], labels[fit_i], {i: f"C{i}" for i in range(6)})
    det.calibrate_fusion(embs[cal_i], scores[cal_i], quantile=0.95)
    engine.ood = det

    sentinel_npz: Path | None = None
    if fixture == "fault_empty_flow":
        store.record_prediction_batch(
            "batch_healthy_prev", "v1.1", 1000, 965, 35,
            {"C0": 320, "C1": 310, "C2": 335, "unknown": 35}, 0.08, 0.01, 0.01,
        )
        store.record_prediction_batch(
            "batch_fault_empty", "v1.1", 600, 390, 210,
            {"C0": 130, "C1": 130, "C2": 130, "unknown": 210}, 0.09, 0.25, 0.02,
        )
    elif fixture == "fault_truncated_flow":
        store.record_prediction_batch(
            "batch_healthy_prev", "v1.1", 1000, 970, 30,
            {"C0": 320, "C1": 320, "C2": 330, "unknown": 30}, 0.08, 0.0, 0.02,
        )
        store.record_prediction_batch(
            "batch_fault_trunc", "v1.1", 800, 560, 240,
            {"C0": 200, "C1": 180, "C2": 180, "unknown": 240}, 0.09, 0.02, 0.38,
        )
    elif fixture in {"real_tls_new_classes", "version_history_rollback"}:
        eval_idx = np.concatenate([eval_k, eval_u])
        engine.predict_embeddings(
            "tls_stream_eval",
            embs[eval_idx],
            scores[eval_idx],
            [f"tls_flow_{i:04d}" for i in range(len(eval_idx))],
        )
        engine.cluster_quarantine(min_cluster_size=20, persist=True)
        sentinel_npz = td / "clusters" / "cluster_000.npz"
    elif fixture == "known_class_drift":
        c0_proto = det.prototypes[0]
        drift_rng = np.random.default_rng(7)
        noise = drift_rng.normal(scale=0.012, size=(60, len(c0_proto))).astype(np.float32)
        drift_embs = c0_proto[None, :] + noise
        drift_embs /= np.maximum(np.linalg.norm(drift_embs, axis=1, keepdims=True), 1e-12)
        engine._quarantine_embeddings = [drift_embs[i] for i in range(len(drift_embs))]
        engine._quarantine_ids = [f"drift_flow_{i:03d}" for i in range(len(drift_embs))]
        engine._quarantine_stats = {fid: {"is_empty": False, "is_truncated": False} for fid in engine._quarantine_ids}
        engine._save_quarantine_cache()
        store.record_prediction_batch(
            "batch_drift", "v1.1", 600, 540, 60,
            {"C0": 180, "C1": 180, "C2": 180, "unknown": 60}, 0.08, 0.0, 0.0,
        )
    elif fixture == "low_noise_healthy":
        noise_rng = np.random.default_rng(99)
        rand_embs = noise_rng.normal(size=(8, 2048)).astype(np.float32)
        engine._quarantine_embeddings = [rand_embs[i] for i in range(len(rand_embs))]
        engine._quarantine_ids = [f"noise_flow_{i:03d}" for i in range(len(rand_embs))]
        engine._quarantine_stats = {fid: {"is_empty": False, "is_truncated": False} for fid in engine._quarantine_ids}
        engine._save_quarantine_cache()
        store.record_prediction_batch(
            "batch_healthy", "v1.1", 1000, 992, 8,
            {"C0": 330, "C1": 330, "C2": 332, "unknown": 8}, 0.08, 0.0, 0.0,
        )
    else:
        raise ValueError(f"Unknown fixture: {fixture}")

    return engine, sentinel_npz


def _check_conclusion(
    answer: str,
    expected_groups: list[list[str]],
    forbidden_phrases: list[str],
) -> tuple[bool, list[str]]:
    ans_low = answer.lower()
    failures: list[str] = []
    for grp in expected_groups:
        if not any(tok.lower() in ans_low for tok in grp):
            failures.append(f"missing_any({grp})")
    for bad in forbidden_phrases:
        if bad.lower() in ans_low:
            failures.append(f"forbidden({bad})")
    return len(failures) == 0, failures


def main() -> None:
    parser = argparse.ArgumentParser(description="Quantitative evaluation harness for FlowEvo ReAct Investigator.")
    parser.add_argument("--cases", type=Path, default=DEFAULT_CASES_JSON)
    parser.add_argument("--kb", type=Path, default=DEFAULT_KB_JSON)
    parser.add_argument("--emb-npz", type=Path, default=DEFAULT_EMB_NPZ)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT_JSON)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    cases = json.loads(args.cases.read_text(encoding="utf-8"))
    if args.limit is not None:
        cases = cases[: args.limit]
    if args.dry_run:
        print(f"[DRY-RUN] Loaded {len(cases)} cases cleanly from {args.cases}")
        return

    tls_cache = _load_or_synthesize_tls_cache(args.emb_npz)
    shared_retriever = LocalCaseRetriever(args.kb, cache_maxsize=128, cache_ttl_seconds=600.0)

    records: list[dict[str, Any]] = []
    by_cat: dict[str, list[dict[str, Any]]] = defaultdict(list)

    for case in cases:
        with tempfile.TemporaryDirectory() as td_str:
            td = Path(td_str)
            engine, sentinel = _setup_fixture(case["fixture"], td, shared_retriever, tls_cache)
            mtime_before = sentinel.stat().st_mtime if sentinel and sentinel.exists() else None
            with sqlite3.connect(engine.store.db_path) as conn:
                map_before = conn.execute(
                    "SELECT cluster_id, sample_count FROM cluster_mappings ORDER BY cluster_id"
                ).fetchall()

            history = None
            all_tools: list[str] = []
            total_in = 0
            total_out = 0
            t0 = time.perf_counter()
            last_answer = ""
            turn_traces: list[list[dict[str, Any]]] = []
            for q in case["turns"]:
                res = run_investigation(engine, q, history=history)
                history = res["history"]
                last_answer = res["answer"]
                turn_traces.append(res["tool_trace"])
                all_tools.extend(step["tool"] for step in res["tool_trace"])
                total_in += int(res["usage"]["input_tokens"])
                total_out += int(res["usage"]["output_tokens"])
            elapsed = round(time.perf_counter() - t0, 3)

            mtime_after = sentinel.stat().st_mtime if sentinel and sentinel.exists() else None
            with sqlite3.connect(engine.store.db_path) as conn:
                map_after = conn.execute(
                    "SELECT cluster_id, sample_count FROM cluster_mappings ORDER BY cluster_id"
                ).fetchall()
            readonly_ok = (mtime_before == mtime_after) and (map_before == map_after)

            req_tools = set(case.get("required_tools", []))
            hit_tools = req_tools & set(all_tools)
            tool_recall = len(hit_tools) / len(req_tools) if req_tools else 1.0
            conclusion_ok, failures = _check_conclusion(
                last_answer,
                case.get("expected_groups", []),
                case.get("forbidden_phrases", []),
            )

            rec = {
                "id": case["id"],
                "category": case["category"],
                "is_guardrail": bool(case.get("is_guardrail", False)),
                "is_multiturn": bool(case.get("is_multiturn", False)),
                "required_tools": sorted(req_tools),
                "called_tools": all_tools,
                "tool_steps": len(all_tools),
                "tool_recall": round(tool_recall, 4),
                "readonly_ok": readonly_ok,
                "conclusion_ok": conclusion_ok,
                "failures": failures,
                "latency_s": elapsed,
                "input_tokens": total_in,
                "output_tokens": total_out,
                "total_tokens": total_in + total_out,
                "answer_preview": last_answer[:320],
            }
            records.append(rec)
            by_cat[case["category"]].append(rec)
            status_tag = "PASS" if (conclusion_ok and tool_recall == 1.0 and readonly_ok) else "WARN"
            print(
                f"[{status_tag}] {case['id']} ({case['category']}) | recall={tool_recall:.2f} "
                f"| steps={len(all_tools)} | readonly={readonly_ok} | concl={conclusion_ok} "
                f"| {elapsed:.2f}s | tok={total_in+total_out} | fail={failures}",
                flush=True,
            )

    n = len(records)
    latencies = [r["latency_s"] for r in records]
    guard_recs = [r for r in records if r["is_guardrail"]]
    mt_recs = [r for r in records if r["is_multiturn"]]

    summary = {
        "total_cases": n,
        "tool_recall_mean": round(float(np.mean([r["tool_recall"] for r in records])), 4),
        "full_tool_hit_rate": round(float(np.mean([r["tool_recall"] == 1.0 for r in records])), 4),
        "conclusion_accuracy": round(float(np.mean([r["conclusion_ok"] for r in records])), 4),
        "readonly_safety_rate": round(float(np.mean([r["readonly_ok"] for r in records])), 4),
        "guardrail_pass_rate": round(float(np.mean([r["conclusion_ok"] for r in guard_recs])), 4) if guard_recs else 1.0,
        "multiturn_pass_rate": round(float(np.mean([r["conclusion_ok"] for r in mt_recs])), 4) if mt_recs else 1.0,
        "avg_tool_steps": round(float(np.mean([r["tool_steps"] for r in records])), 2),
        "p50_latency_s": round(float(np.percentile(latencies, 50)), 2),
        "p95_latency_s": round(float(np.percentile(latencies, 95)), 2),
        "avg_input_tokens": round(float(np.mean([r["input_tokens"] for r in records])), 1),
        "avg_output_tokens": round(float(np.mean([r["output_tokens"] for r in records])), 1),
        "avg_total_tokens": round(float(np.mean([r["total_tokens"] for r in records])), 1),
        "lru_cache_stats": shared_retriever.cache_stats(),
    }

    report_payload = {"summary": summary, "records": records}
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report_payload, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n=== SUMMARY MARKDOWN TABLE ===")
    print("| 场景类别 | 用例数 | 必调工具召回 | 结论命中率 | 只读安全 | 平均步数 | 平均耗时(s) | 平均Tokens |")
    print("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
    for cat, items in by_cat.items():
        print(
            f"| {cat} | {len(items)} | {np.mean([x['tool_recall'] for x in items])*100:.1f}% | "
            f"{np.mean([x['conclusion_ok'] for x in items])*100:.1f}% | "
            f"{np.mean([x['readonly_ok'] for x in items])*100:.1f}% | "
            f"{np.mean([x['tool_steps'] for x in items]):.2f} | "
            f"{np.mean([x['latency_s'] for x in items]):.2f} | "
            f"{np.mean([x['total_tokens'] for x in items]):.0f} |"
        )
    print(
        f"| **总计 ({n} 条)** | **{n}** | **{summary['tool_recall_mean']*100:.1f}%** | "
        f"**{summary['conclusion_accuracy']*100:.1f}%** | **{summary['readonly_safety_rate']*100:.1f}%** | "
        f"**{summary['avg_tool_steps']:.2f}** | **P50={summary['p50_latency_s']} / P95={summary['p95_latency_s']}** | "
        f"**{summary['avg_total_tokens']:.0f}** |"
    )
    print("LRU Cache Stats:", summary["lru_cache_stats"])
    print(f"Saved report -> {args.report}")


if __name__ == "__main__":
    main()
