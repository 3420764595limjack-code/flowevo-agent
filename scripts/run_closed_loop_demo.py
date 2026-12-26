import asyncio
import json
import sys
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
from langchain_core.messages import AIMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from agents.flowevo_agent.state import FlowEvoState
from flowevo.config import FlowEvoSettings
from flowevo.engine import CMLRAEngine
from flowevo.ood import PrototypeOODDetector
from flowevo.schemas import ApprovalRequest, ModelVersionInfo
from flowevo.store import FlowEvoStore

TLS_RESULT_JSON = Path(
    "/home/ll/lmy/tfe-gnn/TFE-GNN-main/pyg-TFE-GNN-class/results/cm_lra_tfegnn/"
    "tls-uu-cal/O0/cm_lra_alt_ridge/all_r64_dual64t10_stage_sym_rnn/seed12_v1/result.json"
)
EMB_NPZ = Path(
    "/home/ll/.gemini/antigravity/brain/38b57e08-ccf0-4f0a-a271-31ce88a5600f/scratch/tls_s0_s1_emb.npz"
)


def build_demo_graph(
    engine: CMLRAEngine,
    store: FlowEvoStore,
    candidate_artifact: dict[str, Any],
):
    workflow = StateGraph(FlowEvoState)

    def inspect_node(state: FlowEvoState) -> dict[str, Any]:
        health = engine.get_traffic_health(window_label="tls_s0_to_s1")
        clusters = engine.cluster_quarantine(min_cluster_size=20)
        return {"health": health.model_dump(), "cluster_report": clusters.model_dump()}

    def triage_node(state: FlowEvoState) -> dict[str, Any]:
        clusters = state.get("cluster_report", {}).get("clusters", [])
        if not clusters:
            return {"triage_decision": "no_action", "final_action": "no_action"}
        top = clusters[0]
        if top.get("suggested_kind") == "possible_drift":
            return {
                "triage_decision": "possible_drift",
                "selected_cluster_id": top["cluster_id"],
                "final_action": "paused",
            }
        return {
            "triage_decision": "candidate_new_class",
            "selected_cluster_id": top["cluster_id"],
            "messages": [
                AIMessage(
                    content=f"Discovered {len(clusters)} candidate cluster(s); "
                    f"top={top['cluster_id']} (size={top['size']}, compactness={top['compactness']}, "
                    f"nearest={top['nearest_known_class']}@{top['nearest_known_distance']})."
                )
            ],
        }

    def route_after_triage(state: FlowEvoState) -> str:
        return "human_approval" if state.get("triage_decision") == "candidate_new_class" else END

    def human_approval_node(state: FlowEvoState) -> dict[str, Any]:
        cid = state.get("selected_cluster_id") or ""
        req = ApprovalRequest(request_id=f"req_{cid}", cluster_id=cid, decision="pending")
        store.save_approval(req)
        resp = interrupt({"request_id": req.request_id, "cluster_id": cid})
        decision = resp.get("decision", "rejected")
        label = resp.get("label")
        req.decision = decision
        req.proposed_label = label
        store.save_approval(req)
        return {"human_decision": decision, "confirmed_label": label}

    def route_after_approval(state: FlowEvoState) -> str:
        if state.get("human_decision") == "approved" and state.get("confirmed_label"):
            return "update_and_gate"
        return END

    def update_and_gate_node(state: FlowEvoState) -> dict[str, Any]:
        label = state.get("confirmed_label") or ""
        upd = engine.incremental_update(
            base_version="production",
            new_class_names=[label],
            new_data_ref=state.get("selected_cluster_id") or "",
            candidate_artifact=candidate_artifact,
        )
        gate = engine.evaluate_candidate(candidate_version=upd.candidate_version)
        action = "promote" if gate.passed else "rollback"
        active = engine.promote_or_rollback(
            candidate_version=upd.candidate_version,
            action=action,
            reason="; ".join(gate.reasons) if gate.reasons else "all gates passed",
        )
        return {
            "candidate_version": upd.candidate_version,
            "gate_report": gate.model_dump(),
            "final_action": "promoted" if gate.passed else "rolled_back",
            "messages": [
                AIMessage(
                    content=f"Candidate {upd.candidate_version} -> {action.upper()} | "
                    f"active={active.version} | old_drop={gate.old_acc_drop*100:.2f}pp | "
                    f"new_acc={gate.new_class_acc*100:.2f}% | reasons={gate.reasons}"
                )
            ],
        }

    workflow.add_node("inspect", inspect_node)
    workflow.add_node("triage", triage_node)
    workflow.add_node("human_approval", human_approval_node)
    workflow.add_node("update_and_gate", update_and_gate_node)
    workflow.add_edge(START, "inspect")
    workflow.add_edge("inspect", "triage")
    workflow.add_conditional_edges("triage", route_after_triage, ["human_approval", END])
    workflow.add_conditional_edges("human_approval", route_after_approval, ["update_and_gate", END])
    workflow.add_edge("update_and_gate", END)

    return workflow.compile(checkpointer=InMemorySaver())


async def main() -> None:
    res = json.loads(TLS_RESULT_JSON.read_text(encoding="utf-8"))
    s0 = res["sessions"]["0"]
    s1 = res["sessions"]["1"]
    s0_metrics = s0["evaluation"]["development"]["metrics"]["raw"]
    s1_metrics = s1["evaluation"]["development"]["metrics"]["raw"]

    data = np.load(EMB_NPZ)
    embs, scores, labels = data["embs"], data["scores"], data["labels"]
    rng = np.random.default_rng(42)
    fit_idx, cal_idx, eval_k_idx = [], [], []
    for c in range(6):
        idx = np.where(labels == c)[0]
        rng.shuffle(idx)
        n_fit, n_cal = int(len(idx) * 0.7), int(len(idx) * 0.1)
        fit_idx.append(idx[:n_fit])
        cal_idx.append(idx[n_fit : n_fit + n_cal])
        eval_k_idx.append(idx[n_fit + n_cal :])
    fit_idx = np.concatenate(fit_idx)
    cal_idx = np.concatenate(cal_idx)
    eval_idx = np.concatenate([np.concatenate(eval_k_idx), np.where(labels >= 6)[0]])

    with tempfile.TemporaryDirectory() as td:
        cfg = FlowEvoSettings(SQLITE_PATH=Path(td) / "flowevo_demo.db", MIN_CLUSTER_SIZE=20)
        store = FlowEvoStore(cfg.SQLITE_PATH)
        engine = CMLRAEngine(cfg, store)

        det = PrototypeOODDetector(distance_threshold=0.35, min_cluster_size=20, knn_k=10)
        det.fit_prototypes(embs[fit_idx], labels[fit_idx], {i: f"C{i}" for i in range(6)})
        tau = det.calibrate_fusion(embs[cal_idx], scores[cal_idx], quantile=0.95)
        engine.ood = det

        store.register_version(
            ModelVersionInfo(
                version="v1.0",
                parent_version=None,
                stage=0,
                seen_classes=list(range(6)),
                class_names={i: f"C{i}" for i in range(6)},
                model_path=s0["delivery_path"],
                memory_path=s0["memory_path"],
                storage_bytes=int(s0["memory_logical_bytes"]),
                status="production",
                metrics={"accuracy": s0_metrics["accuracy"], "latency_ms": 0.397},
            )
        )
        engine._active_version = "v1.0"

        batch = engine.predict_embeddings(
            "tls_stream_s1",
            embs[eval_idx],
            scores[eval_idx],
            [f"flow_{i}" for i in range(len(eval_idx))],
        )
        print(f"[Fast Path] tau_p95={tau:.4f} | total={batch.total_flows} | unknown={batch.unknown_flows} ({batch.unknown_ratio*100:.1f}%) | latency={batch.mean_latency_ms:.4f} ms/flow")

        real_s1_art = {
            "model_path": s1["delivery_path"],
            "memory_path": s1["memory_path"],
            "storage_bytes": int(s1["memory_logical_bytes"]),
            "train_seconds": float(s1["adaptation"]["seconds"]),
            "trainable_params": int(s1["adaptation"]["trainable_params"]),
            "metrics": {
                "accuracy": s1_metrics["accuracy"],
                "old_acc": s1_metrics["old_acc"],
                "new_acc": s1_metrics["new_acc"],
                "old_to_new_error_rate": s1_metrics["old_to_new_error_rate"],
                "latency_ms": 0.405,
                "reload_verified": True,
            },
        }
        g_promote = build_demo_graph(engine, store, real_s1_art)
        t_cfg = {"configurable": {"thread_id": "scenario-a-promote"}}
        paused = await g_promote.ainvoke({"messages": []}, config=t_cfg)
        print("[Scenario A - Interrupt]", paused["__interrupt__"][0].value)
        done_a = await g_promote.ainvoke(
            Command(resume={"decision": "approved", "label": "C6_new_app"}),
            config=t_cfg,
        )
        print(f"[Scenario A - Done] final_action={done_a['final_action']} | active={store.get_version('production').version} | msg={done_a['messages'][-1].content}")

        bad_art = {
            "model_path": s1["delivery_path"],
            "memory_path": s1["memory_path"],
            "storage_bytes": int(s1["memory_logical_bytes"]),
            "train_seconds": 48.2,
            "trainable_params": int(s1["adaptation"]["trainable_params"]),
            "metrics": {
                "accuracy": 0.8067,
                "old_acc": 0.8808,
                "new_acc": 0.9120,
                "old_to_new_error_rate": 0.1581,
                "latency_ms": 0.405,
                "reload_verified": True,
            },
        }
        g_rollback = build_demo_graph(engine, store, bad_art)
        t_cfg_b = {"configurable": {"thread_id": "scenario-b-rollback"}}
        await g_rollback.ainvoke({"messages": []}, config=t_cfg_b)
        done_b = await g_rollback.ainvoke(
            Command(resume={"decision": "approved", "label": "C7_bad_label"}),
            config=t_cfg_b,
        )
        print(f"[Scenario B - Done] final_action={done_b['final_action']} | active={store.get_version('production').version} | msg={done_b['messages'][-1].content}")


if __name__ == "__main__":
    asyncio.run(main())
