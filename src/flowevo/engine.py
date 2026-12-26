import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

from .case_rag import LocalCaseRetriever
from .config import FlowEvoSettings
from .ood import PrototypeOODDetector
from .schemas import (
    BatchPredictionSummary,
    ClusterReport,
    ClusterSampleProfile,
    GateReport,
    ModelVersionInfo,
    TrafficHealthSummary,
    UpdateCandidateResult,
)
from .store import FlowEvoStore


class CMLRAEngine:
    def __init__(self, cfg: FlowEvoSettings, store: FlowEvoStore | None = None) -> None:
        self.cfg = cfg
        self.store = store or FlowEvoStore(cfg.SQLITE_PATH)
        self.ood = PrototypeOODDetector(
            distance_threshold=cfg.OOD_DISTANCE_THRESHOLD,
            min_cluster_size=cfg.MIN_CLUSTER_SIZE,
        )
        self._cmlra_mod: Any = None
        self._active_version: str = "uninitialized"
        self._active_model: Any = None
        self._active_memory: dict[str, Any] = {}
        self._active_codec: dict[str, Any] | None = None
        self._quarantine_embeddings: list[np.ndarray] = []
        self._quarantine_ids: list[str] = []
        self._quarantine_stats: dict[str, dict[str, Any]] = {}
        self._quarantine_dir = cfg.DATA_DIR / "quarantine"
        self._quarantine_npy = self._quarantine_dir / "embeddings.npy"
        self._quarantine_meta = self._quarantine_dir / "meta.json"
        self.case_retriever = LocalCaseRetriever(cfg.DATA_DIR / "case_kb.json")
        self._load_quarantine_cache()

    def _load_quarantine_cache(self) -> None:
        if not (self._quarantine_npy.exists() and self._quarantine_meta.exists()):
            return
        mat = np.load(self._quarantine_npy)
        meta = json.loads(self._quarantine_meta.read_text(encoding="utf-8"))
        ids = meta.get("flow_ids", [])
        stats = meta.get("stats", {})
        if len(mat) == len(ids):
            self._quarantine_embeddings = [mat[i] for i in range(len(mat))]
            self._quarantine_ids = list(ids)
            self._quarantine_stats = dict(stats)

    def _save_quarantine_cache(self) -> None:
        if not self._quarantine_embeddings:
            return
        self._quarantine_dir.mkdir(parents=True, exist_ok=True)
        mat = np.stack(self._quarantine_embeddings, axis=0).astype(np.float32)
        np.save(self._quarantine_npy, mat)
        self._quarantine_meta.write_text(
            json.dumps(
                {"flow_ids": self._quarantine_ids, "stats": self._quarantine_stats},
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )

    def _import_cmlra(self) -> Any:
        if self._cmlra_mod is not None:
            return self._cmlra_mod
        repo_str = str(self.cfg.CMLRA_REPO_ROOT)
        if repo_str not in sys.path:
            sys.path.insert(0, repo_str)
        import cm_lra_tfegnn  # type: ignore[import-not-found]

        self._cmlra_mod = cm_lra_tfegnn
        return self._cmlra_mod

    def load_version(self, version: str = "production") -> ModelVersionInfo:
        info = self.store.get_version(version)
        if info is None:
            raise ValueError(f"Model version not found: {version}")
        cmlra = self._import_cmlra()
        import torch  # type: ignore[import-not-found]

        device = cmlra.select_device(self.cfg.DEVICE)
        delivery = torch.load(info.model_path, map_location="cpu", weights_only=False)
        mem_payload = torch.load(info.memory_path, map_location="cpu", weights_only=False)

        self._active_model = delivery
        self._active_memory = mem_payload.get("memory", {})
        self._active_codec = mem_payload.get("codec")
        self._active_version = info.version
        self.ood.class_names = dict(info.class_names)
        self.store.log_event("version_loaded", {"version": info.version, "device": str(device)})
        return info

    def predict_embeddings(
        self,
        batch_id: str,
        embeddings: np.ndarray,
        scores: np.ndarray,
        flow_ids: list[str],
        flow_stats: list[dict[str, Any]] | None = None,
    ) -> BatchPredictionSummary:
        t0 = time.perf_counter()
        pred_cls = np.argmax(scores, axis=1)
        distances, _, is_unknown = self.ood.score(embeddings, scores=scores)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        mean_ms = elapsed_ms / max(1, len(flow_ids))

        dist: dict[str, int] = {}
        q_rows: list[dict[str, Any]] = []
        for i, fid in enumerate(flow_ids):
            if is_unknown[i]:
                key = "unknown"
                stats = flow_stats[i] if flow_stats else {}
                self._quarantine_embeddings.append(embeddings[i])
                self._quarantine_ids.append(fid)
                self._quarantine_stats[fid] = stats
                q_rows.append(
                    {
                        "flow_id": fid,
                        "batch_id": batch_id,
                        "pred_class": int(pred_cls[i]),
                        "ood_distance": float(distances[i]),
                        "stats": stats,
                    }
                )
            else:
                key = self.ood.class_names.get(int(pred_cls[i]), f"class_{int(pred_cls[i])}")
            dist[key] = dist.get(key, 0) + 1

        total = len(flow_ids)
        unknown_cnt = int(is_unknown.sum())
        empty_cnt = sum(1 for st in (flow_stats or []) if st.get("is_empty"))
        trunc_cnt = sum(1 for st in (flow_stats or []) if st.get("is_truncated"))
        empty_rate = round(empty_cnt / max(1, total), 4) if flow_stats else 0.0
        trunc_rate = round(trunc_cnt / max(1, total), 4) if flow_stats else 0.0

        if q_rows:
            for r in q_rows:
                r["embedding_ref"] = str(self._quarantine_npy)
            self.store.add_quarantine_flows(q_rows)
            self._save_quarantine_cache()

        self.store.record_prediction_batch(
            batch_id=batch_id,
            model_version=self._active_version,
            total_flows=total,
            known_flows=total - unknown_cnt,
            unknown_flows=unknown_cnt,
            class_distribution=dist,
            mean_latency_ms=round(mean_ms, 4),
            empty_flow_rate=empty_rate,
            truncated_rate=trunc_rate,
        )
        return BatchPredictionSummary(
            batch_id=batch_id,
            model_version=self._active_version,
            total_flows=total,
            known_flows=total - unknown_cnt,
            unknown_flows=unknown_cnt,
            unknown_ratio=round(unknown_cnt / max(1, total), 4),
            class_distribution=dist,
            mean_latency_ms=round(mean_ms, 4),
            empty_flow_rate=empty_rate,
            truncated_rate=trunc_rate,
        )

    def get_traffic_health(self, window_label: str = "latest") -> TrafficHealthSummary:
        q_size = self.store.count_quarantine()
        agg = self.store.get_aggregated_health_stats()
        total = int(agg["total_flows"])
        unknown = int(agg["unknown_flows"])
        empty_rate = float(agg["empty_flow_rate"])
        trunc_rate = float(agg["truncated_rate"])
        anomaly = (empty_rate > 0.15) or (trunc_rate > 0.30)
        return TrafficHealthSummary(
            window_label=window_label,
            model_version=self._active_version,
            total_flows=total,
            unknown_flows=unknown,
            unknown_ratio=round(unknown / max(1, total), 4),
            class_distribution=agg["class_distribution"],
            empty_flow_rate=empty_rate,
            truncated_rate=trunc_rate,
            quarantine_size=q_size,
            preprocessing_anomaly=anomaly,
        )

    def cluster_quarantine(
        self,
        min_cluster_size: int | None = None,
        persist: bool = True,
    ) -> ClusterReport:
        if not self._quarantine_embeddings:
            return ClusterReport(quarantine_total=0, noise_count=0, clusters=[])
        emb_mat = np.stack(self._quarantine_embeddings, axis=0)
        clusters, members_by_cluster, noise = self.ood.cluster_unknowns_with_members(
            emb_mat,
            self._quarantine_ids,
            min_cluster_size=min_cluster_size,
        )
        if persist:
            clusters_dir = self.cfg.DATA_DIR / "clusters"
            clusters_dir.mkdir(parents=True, exist_ok=True)
            id_to_pos = {fid: i for i, fid in enumerate(self._quarantine_ids)}
            for cl in clusters:
                m_ids = members_by_cluster.get(cl.cluster_id, [])
                m_pos = [id_to_pos[fid] for fid in m_ids if fid in id_to_pos]
                fusion_sources = []
                fusion_indices = []
                for fid in m_ids:
                    st = self._quarantine_stats.get(fid, {})
                    if "fusion_source" in st and "fusion_idx" in st:
                        fusion_sources.append(str(st["fusion_source"]))
                        fusion_indices.append(int(st["fusion_idx"]))
                out_npz = clusters_dir / f"{cl.cluster_id}.npz"
                np.savez(
                    out_npz,
                    cluster_id=np.array(cl.cluster_id),
                    flow_ids=np.array(m_ids),
                    embeddings=emb_mat[m_pos].astype(np.float32),
                    fusion_sources=np.array(fusion_sources),
                    fusion_indices=np.array(fusion_indices, dtype=np.int64),
                )
                self.store.save_cluster_mapping(cl.cluster_id, str(out_npz), len(m_ids))
        return ClusterReport(
            quarantine_total=len(self._quarantine_ids),
            noise_count=noise,
            clusters=clusters,
        )

    def inspect_cluster_samples(
        self,
        cluster_id: str,
        representative_flow_ids: list[str],
    ) -> ClusterSampleProfile:
        samples = [self._quarantine_stats.get(fid, {}) for fid in representative_flow_ids]
        query = f"{cluster_id} {json.dumps(samples, ensure_ascii=False)}"
        cases, cache_hit = self.case_retriever.search(query, top_k=3)
        return ClusterSampleProfile(
            cluster_id=cluster_id,
            sample_count=len(representative_flow_ids),
            flow_ids=representative_flow_ids,
            stats_summary={
                "sample_profiles": samples,
                "rag_cache_hit": cache_hit,
                "rag_cache_stats": self.case_retriever.cache_stats(),
            },
            similar_cases=cases,
        )

    def _run_gpu_worker(
        self,
        base_info: ModelVersionInfo,
        new_data_ref: str,
        out_dir: Path,
        eval_data_ref: str | None = None,
        conda_env: str = "pylmy",
        timeout_seconds: int = 300,
    ) -> dict[str, Any]:
        worker_script = Path(__file__).resolve().parents[2] / "workers" / "cmlra_worker.py"
        if not worker_script.exists():
            raise FileNotFoundError(f"GPU worker script not found: {worker_script}")
        out_json = out_dir / "worker_result.json"
        cmd = [
            "conda",
            "run",
            "-n",
            conda_env,
            "python",
            str(worker_script),
            "--repo-root",
            str(self.cfg.CMLRA_REPO_ROOT),
            "--base-delivery",
            base_info.model_path,
            "--base-memory",
            base_info.memory_path,
            "--new-data",
            new_data_ref,
            "--out-dir",
            str(out_dir),
            "--output-json",
            str(out_json),
            "--device",
            self.cfg.DEVICE,
            "--channel-rank",
            str(self.cfg.DEFAULT_CHANNEL_RANK),
            "--time-rank",
            str(self.cfg.DEFAULT_TIME_RANK),
            "--lora-rank",
            str(self.cfg.DEFAULT_LORA_RANK),
            "--lora-alpha",
            str(self.cfg.DEFAULT_LORA_ALPHA),
        ]
        if eval_data_ref:
            cmd.extend(["--eval-data", eval_data_ref])
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_seconds, check=False)
        if proc.returncode != 0:
            raise RuntimeError(
                f"GPU worker failed (rc={proc.returncode}): {proc.stderr.strip() or proc.stdout.strip()}"
            )
        return json.loads(out_json.read_text(encoding="utf-8"))

    def incremental_update(
        self,
        base_version: str,
        new_class_names: list[str],
        new_data_ref: str,
        candidate_artifact: dict[str, Any] | None = None,
        eval_data_ref: str | None = None,
    ) -> UpdateCandidateResult:
        base_info = self.store.get_version(base_version)
        if base_info is None:
            raise ValueError(f"Base version not found: {base_version}")
        resolved_data_ref = self.store.get_cluster_data_ref(new_data_ref) or new_data_ref
        next_stage = base_info.stage + 1
        cand_version = f"v1.{next_stage}"
        next_seen = list(base_info.seen_classes)
        next_names = dict(base_info.class_names)
        for name in new_class_names:
            cid = max(next_seen, default=-1) + 1
            next_seen.append(cid)
            next_names[cid] = name

        if candidate_artifact is None:
            out_dir = self.cfg.DATA_DIR / "candidates" / cand_version
            art = self._run_gpu_worker(base_info, resolved_data_ref, out_dir, eval_data_ref=eval_data_ref)
        else:
            art = candidate_artifact
        model_path = str(art.get("model_path", base_info.model_path))
        memory_path = str(art.get("memory_path", base_info.memory_path))
        storage_bytes = int(art.get("storage_bytes", base_info.storage_bytes))
        train_seconds = float(art.get("train_seconds", 0.0))
        trainable_params = int(art.get("trainable_params", 0))
        metrics = dict(art.get("metrics", {}))

        info = ModelVersionInfo(
            version=cand_version,
            parent_version=base_info.version,
            stage=next_stage,
            seen_classes=next_seen,
            class_names=next_names,
            model_path=model_path,
            memory_path=memory_path,
            storage_bytes=storage_bytes,
            status="candidate",
            metrics=metrics,
        )
        self.store.register_version(info)
        self.store.log_event(
            "candidate_created",
            {
                "candidate_version": cand_version,
                "parent_version": base_info.version,
                "added_classes": new_class_names,
                "new_data_ref": new_data_ref,
                "train_seconds": train_seconds,
                "trainable_params": trainable_params,
            },
        )
        return UpdateCandidateResult(
            candidate_version=cand_version,
            parent_version=base_info.version,
            added_classes=new_class_names,
            train_seconds=train_seconds,
            storage_bytes=storage_bytes,
            trainable_params=trainable_params,
            model_path=model_path,
            memory_path=memory_path,
        )

    def evaluate_candidate(
        self,
        candidate_version: str,
        production_version: str = "production",
    ) -> GateReport:
        cand = self.store.get_version(candidate_version)
        prod = self.store.get_version(production_version)
        if cand is None:
            raise ValueError(f"Candidate version not found: {candidate_version}")
        if prod is None:
            raise ValueError(f"Production version not found: {production_version}")

        old_before = float(prod.metrics.get("accuracy", 0.0))
        old_after = float(cand.metrics.get("old_acc", old_before))
        old_drop = old_before - old_after
        new_acc = float(cand.metrics.get("new_acc", 0.0))
        old_to_new = float(cand.metrics.get("old_to_new_error_rate", 0.0))
        lat_before = float(prod.metrics.get("latency_ms", 0.397))
        lat_after = float(cand.metrics.get("latency_ms", lat_before))
        reload_ok = bool(cand.metrics.get("reload_verified", False))

        reasons: list[str] = []
        if old_drop > self.cfg.MAX_OLD_ACC_DROP:
            reasons.append(
                f"old_acc_drop={old_drop*100:.2f}pp exceeds limit {self.cfg.MAX_OLD_ACC_DROP*100:.2f}pp"
            )
        if new_acc < self.cfg.MIN_NEW_CLASS_ACC:
            reasons.append(
                f"new_class_acc={new_acc*100:.2f}% below limit {self.cfg.MIN_NEW_CLASS_ACC*100:.2f}%"
            )
        max_lat = lat_before * (1.0 + self.cfg.MAX_LATENCY_INCREASE_RATIO)
        if lat_after > max_lat:
            reasons.append(f"latency={lat_after:.3f}ms exceeds limit {max_lat:.3f}ms")
        if self.cfg.REQUIRE_RELOAD_CHECK and not reload_ok:
            reasons.append("reload parity check failed")

        passed = len(reasons) == 0
        report = GateReport(
            candidate_version=cand.version,
            production_version=prod.version,
            passed=passed,
            old_acc_before=round(old_before, 4),
            old_acc_after=round(old_after, 4),
            old_acc_drop=round(old_drop, 4),
            new_class_acc=round(new_acc, 4),
            old_to_new_error_rate=round(old_to_new, 4),
            latency_before_ms=round(lat_before, 4),
            latency_after_ms=round(lat_after, 4),
            reload_verified=reload_ok,
            reasons=reasons,
        )
        self.store.log_event("gate_evaluated", report.model_dump())
        return report

    def _notify_data_plane_reload(
        self,
        version: str,
        calibration_npz: str | None = None,
    ) -> dict[str, Any]:
        try:
            import httpx

            payload: dict[str, Any] = {"version": version}
            if calibration_npz:
                payload["calibration_npz"] = calibration_npz
            resp = httpx.post(f"{self.cfg.DATA_PLANE_URL}/reload", json=payload, timeout=5.0)
            return resp.json() if resp.status_code == 200 else {"status": "error", "code": resp.status_code}
        except Exception as exc:
            return {"status": "skipped", "reason": str(exc)}

    def promote_or_rollback(
        self,
        candidate_version: str,
        action: str,
        reason: str = "",
        calibration_npz: str | None = None,
    ) -> ModelVersionInfo:
        if action not in {"promote", "rollback"}:
            raise ValueError(f"Unsupported action: {action}")
        target_status = "production" if action == "promote" else "rolled_back"
        reload_res: dict[str, Any] = {}
        if action == "promote":
            reload_res = self._notify_data_plane_reload(candidate_version, calibration_npz=calibration_npz)
            status = reload_res.get("status")
            if status == "error" or (self.cfg.STRICT_DATA_PLANE and status != "reloaded"):
                self.store.log_event(
                    "model_promote_aborted",
                    {"version": candidate_version, "strict": self.cfg.STRICT_DATA_PLANE, "detail": reload_res},
                )
                raise RuntimeError(f"Aborted promote: data plane reload not confirmed ({reload_res})")
            if status == "skipped":
                reload_res["mode"] = "offline_local_switch"
        self.store.set_version_status(candidate_version, target_status)
        self.store.log_event(
            f"model_{action}",
            {"version": candidate_version, "reason": reason, "data_plane_reload": reload_res},
        )
        active = self.store.get_version("production")
        if active is None:
            raise RuntimeError("No production model version available after operation.")
        if action == "promote":
            self._active_version = active.version
        return active
