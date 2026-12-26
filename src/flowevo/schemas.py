from datetime import datetime, timezone
from typing import Any, Literal

from pydantic import BaseModel, Field


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


class FlowPrediction(BaseModel):
    flow_id: str
    pred_class: int
    pred_label: str
    max_score: float
    margin: float
    ood_distance: float
    is_unknown: bool


class BatchPredictionSummary(BaseModel):
    batch_id: str
    model_version: str
    total_flows: int
    known_flows: int
    unknown_flows: int
    unknown_ratio: float
    class_distribution: dict[str, int]
    mean_latency_ms: float
    empty_flow_rate: float = 0.0
    truncated_rate: float = 0.0


class TrafficHealthSummary(BaseModel):
    window_label: str
    model_version: str
    total_flows: int
    unknown_flows: int
    unknown_ratio: float
    class_distribution: dict[str, int]
    empty_flow_rate: float
    truncated_rate: float
    quarantine_size: int
    preprocessing_anomaly: bool


class ClusterInfo(BaseModel):
    cluster_id: str
    size: int
    compactness: float
    nearest_known_class: str
    nearest_known_distance: float
    representative_flow_ids: list[str]
    suggested_kind: Literal["candidate_new_class", "possible_drift", "noise"]


class ClusterReport(BaseModel):
    quarantine_total: int
    noise_count: int
    clusters: list[ClusterInfo]


class ClusterSampleProfile(BaseModel):
    cluster_id: str
    sample_count: int
    flow_ids: list[str]
    stats_summary: dict[str, Any]
    similar_cases: list[dict[str, Any]] = Field(default_factory=list)


class ApprovalRequest(BaseModel):
    request_id: str
    cluster_id: str
    proposed_label: str | None = None
    decision: Literal["pending", "approved", "rejected"] = "pending"
    notes: str = ""
    created_at: str = Field(default_factory=utc_now_iso)


class ModelVersionInfo(BaseModel):
    version: str
    parent_version: str | None
    stage: int
    seen_classes: list[int]
    class_names: dict[int, str]
    model_path: str
    memory_path: str
    storage_bytes: int
    status: Literal["production", "candidate", "archived", "rolled_back"]
    metrics: dict[str, float] = Field(default_factory=dict)
    created_at: str = Field(default_factory=utc_now_iso)


class UpdateCandidateResult(BaseModel):
    candidate_version: str
    parent_version: str
    added_classes: list[str]
    train_seconds: float
    storage_bytes: int
    trainable_params: int
    model_path: str
    memory_path: str


class GateReport(BaseModel):
    candidate_version: str
    production_version: str
    passed: bool
    old_acc_before: float
    old_acc_after: float
    old_acc_drop: float
    new_class_acc: float
    old_to_new_error_rate: float
    latency_before_ms: float
    latency_after_ms: float
    reload_verified: bool
    reasons: list[str] = Field(default_factory=list)
