import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from flowevo.config import settings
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


def main() -> None:
    if not TLS_RESULT_JSON.exists() or not EMB_NPZ.exists():
        raise FileNotFoundError("Missing TLS result.json or cached tls_s0_s1_emb.npz")

    settings.DATA_DIR.mkdir(parents=True, exist_ok=True)
    if settings.SQLITE_PATH.exists():
        settings.SQLITE_PATH.unlink()
    q_dir = settings.DATA_DIR / "quarantine"
    if q_dir.exists():
        for f in q_dir.glob("*"):
            f.unlink(missing_ok=True)

    store = FlowEvoStore(settings.SQLITE_PATH)
    engine = CMLRAEngine(settings, store)

    res = json.loads(TLS_RESULT_JSON.read_text(encoding="utf-8"))
    s0 = res["sessions"]["0"]
    s1 = res["sessions"]["1"]
    s0_raw = s0["evaluation"]["development"]["metrics"]["raw"]
    s1_raw = s1["evaluation"]["development"]["metrics"]["raw"]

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
            status="archived",
            metrics={"accuracy": s0_raw["accuracy"], "latency_ms": 0.397},
        )
    )
    store.register_version(
        ModelVersionInfo(
            version="v1.1",
            parent_version="v1.0",
            stage=1,
            seen_classes=list(range(8)),
            class_names={i: f"C{i}" for i in range(8)},
            model_path=s1["delivery_path"],
            memory_path=s1["memory_path"],
            storage_bytes=int(s1["memory_logical_bytes"]),
            status="production",
            metrics={
                "accuracy": s1_raw["accuracy"],
                "old_acc": s1_raw["old_acc"],
                "new_acc": s1_raw["new_acc"],
                "old_to_new_error_rate": s1_raw["old_to_new_error_rate"],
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
            model_path=s1["delivery_path"],
            memory_path=s1["memory_path"],
            storage_bytes=int(s1["memory_logical_bytes"]),
            status="rolled_back",
            metrics={"old_acc": 0.8808, "new_acc": 0.912, "old_to_new_error_rate": 0.1581},
        )
    )
    engine._active_version = "v1.1"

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

    det = PrototypeOODDetector(distance_threshold=0.35, min_cluster_size=20, knn_k=10)
    det.fit_prototypes(embs[fit_idx], labels[fit_idx], {i: f"C{i}" for i in range(6)})
    tau = det.calibrate_fusion(embs[cal_idx], scores[cal_idx], quantile=0.95)
    engine.ood = det

    new_data_pt = Path(
        "/home/ll/.gemini/antigravity/brain/38b57e08-ccf0-4f0a-a271-31ce88a5600f/scratch/tls_s1_new_data.pt"
    )
    unk_positions = np.where(labels >= 6)[0]
    unk_idx_map = {int(pos): i for i, pos in enumerate(unk_positions)}
    flow_stats = []
    for pos in eval_idx:
        st_row = {"is_empty": False, "is_truncated": False}
        if int(pos) in unk_idx_map and new_data_pt.exists():
            st_row["fusion_source"] = str(new_data_pt)
            st_row["fusion_idx"] = int(unk_idx_map[int(pos)])
        flow_stats.append(st_row)

    batch = engine.predict_embeddings(
        "tls_demo_stream_01",
        embs[eval_idx],
        scores[eval_idx],
        [f"tls_flow_{i:04d}" for i in range(len(eval_idx))],
        flow_stats=flow_stats,
    )
    cluster_rep = engine.cluster_quarantine(min_cluster_size=20)
    store.save_approval(
        ApprovalRequest(
            request_id="req_cluster_000",
            cluster_id="cluster_000",
            proposed_label="C6_new_app",
            decision="approved",
            notes="Verified via TLS S0->S1 replay.",
        )
    )
    store.log_event(
        "clusters_exported",
        {c.cluster_id: {"size": c.size, "data_ref": store.get_cluster_data_ref(c.cluster_id)} for c in cluster_rep.clusters},
    )
    store.log_event("ood_calibrated", {"tau_p95": round(tau, 4), "mode": "knn10_ridge_fusion"})
    store.log_event("model_promote", {"version": "v1.1", "old_acc_drop": 0.0074, "new_acc": 0.9444})
    store.log_event("model_rollback", {"version": "v1.2-bad", "reason": "old_acc_drop=7.89pp exceeds limit 2.00pp"})

    print(
        f"Seeded {settings.SQLITE_PATH} | total={batch.total_flows} | "
        f"known={batch.known_flows} | unknown={batch.unknown_flows} ({batch.unknown_ratio*100:.1f}%) | "
        f"quarantine_npy={engine._quarantine_npy}"
    )


if __name__ == "__main__":
    main()
