from pathlib import Path
from typing import Any

import numpy as np
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from .config import settings
from .engine import CMLRAEngine
from .ood import PrototypeOODDetector
from .schemas import BatchPredictionSummary
from .store import FlowEvoStore

app = FastAPI(title="FlowEvo Fast Data Plane", version="0.1.0")
_store = FlowEvoStore(settings.SQLITE_PATH)
_engine = CMLRAEngine(settings, _store)


class PredictRequest(BaseModel):
    batch_id: str
    embeddings: list[list[float]]
    scores: list[list[float]]
    flow_ids: list[str]
    flow_stats: list[dict[str, Any]] | None = None


class ReloadRequest(BaseModel):
    version: str = "production"
    calibration_npz: str | None = None
    quantile: float = Field(default=0.95, ge=0.5, le=0.999)


def _refresh_ood_from_npz(
    npz_path: Path,
    class_names: dict[int, str],
    seen_classes: list[int],
    quantile: float,
) -> dict[str, Any]:
    data = np.load(npz_path)
    embs = data["embs"].astype(np.float32)
    scores = data["scores"].astype(np.float32)
    labels = data["labels"].astype(np.int64)
    seen_set = set(seen_classes)
    mask = np.array([int(y) in seen_set for y in labels], dtype=bool)
    if not mask.any():
        raise ValueError(f"No samples matching seen_classes={seen_classes} in {npz_path}")

    known_e = embs[mask]
    known_s = scores[mask]
    known_y = labels[mask]

    rng = np.random.default_rng(42)
    fit_idx, cal_idx = [], []
    for cid in sorted(np.unique(known_y).tolist()):
        idx = np.where(known_y == cid)[0]
        rng.shuffle(idx)
        n_fit = max(1, int(len(idx) * 0.8))
        fit_idx.append(idx[:n_fit])
        cal_idx.append(idx[n_fit:] if n_fit < len(idx) else idx[-1:])
    fit_i = np.concatenate(fit_idx)
    cal_i = np.concatenate(cal_idx)

    det = PrototypeOODDetector(
        distance_threshold=settings.OOD_DISTANCE_THRESHOLD,
        min_cluster_size=settings.MIN_CLUSTER_SIZE,
    )
    det.fit_prototypes(known_e[fit_i], known_y[fit_i], class_names)
    tau = det.calibrate_fusion(known_e[cal_i], known_s[cal_i], quantile=quantile)
    _engine.ood = det
    return {"ood_mode": "fusion", "ood_threshold": round(tau, 4), "fit_samples": int(len(fit_i)), "cal_samples": int(len(cal_i))}


@app.get("/health")
def health() -> dict[str, Any]:
    return {
        "status": "ok",
        "model_version": _engine._active_version,
        "ood_mode": "fusion" if _engine.ood._use_fusion else "proto",
        "ood_threshold": (
            round(_engine.ood._score_threshold, 4)
            if _engine.ood._score_threshold is not None
            else _engine.ood.distance_threshold
        ),
        "quarantine_size": _store.count_quarantine(),
    }


@app.post("/predict", response_model=BatchPredictionSummary)
def predict(req: PredictRequest) -> BatchPredictionSummary:
    if not _engine.ood.prototypes:
        raise HTTPException(status_code=503, detail="OOD detector is not calibrated. Call /reload first.")
    embs = np.asarray(req.embeddings, dtype=np.float32)
    scores = np.asarray(req.scores, dtype=np.float32)
    if len(embs) != len(req.flow_ids) or len(scores) != len(req.flow_ids):
        raise HTTPException(status_code=400, detail="Batch length mismatch between embeddings, scores, and flow_ids.")
    return _engine.predict_embeddings(
        batch_id=req.batch_id,
        embeddings=embs,
        scores=scores,
        flow_ids=req.flow_ids,
        flow_stats=req.flow_stats,
    )


@app.post("/reload")
def reload_model(req: ReloadRequest) -> dict[str, Any]:
    info = _store.get_version(req.version)
    if info is None:
        raise HTTPException(status_code=404, detail=f"Model version not found: {req.version}")
    _engine._active_version = info.version
    _engine.ood.class_names = dict(info.class_names)

    ood_info: dict[str, Any] = {"ood_mode": "fusion" if _engine.ood._use_fusion else "proto"}
    if req.calibration_npz:
        npz_path = Path(req.calibration_npz)
        if not npz_path.exists():
            raise HTTPException(status_code=404, detail=f"Calibration file not found: {npz_path}")
        ood_info = _refresh_ood_from_npz(npz_path, info.class_names, info.seen_classes, req.quantile)

    _store.log_event("data_plane_reloaded", {"version": info.version, **ood_info})
    return {"status": "reloaded", "model_version": info.version, **ood_info}


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="127.0.0.1", port=8020)
