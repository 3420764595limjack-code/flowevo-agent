from typing import Any, Literal

from mcp.server.fastmcp import FastMCP  # type: ignore[import-not-found]

from .config import settings
from .engine import CMLRAEngine
from .schemas import ApprovalRequest
from .store import FlowEvoStore

mcp = FastMCP("FlowEvo CM-LRA Expert", host="127.0.0.1", port=8010)
_store = FlowEvoStore(settings.SQLITE_PATH)
_engine = CMLRAEngine(settings, _store)


@mcp.tool()
def get_traffic_health(window_label: str = "latest") -> dict[str, Any]:
    """Return traffic throughput, unknown ratio, preprocessing health, and quarantine size."""
    return _engine.get_traffic_health(window_label=window_label).model_dump()


@mcp.tool()
def cluster_quarantine(min_cluster_size: int | None = None) -> dict[str, Any]:
    """Cluster quarantined 2048-d embeddings and compute nearest known prototype distances."""
    return _engine.cluster_quarantine(min_cluster_size=min_cluster_size).model_dump()


@mcp.tool()
def inspect_cluster_samples(
    cluster_id: str,
    representative_flow_ids: list[str],
) -> dict[str, Any]:
    """Return statistical profiles for representative flows in a candidate cluster."""
    return _engine.inspect_cluster_samples(
        cluster_id=cluster_id,
        representative_flow_ids=representative_flow_ids,
    ).model_dump()


@mcp.tool()
def request_human_label(
    request_id: str,
    cluster_id: str,
    proposed_label: str | None = None,
    notes: str = "",
) -> dict[str, Any]:
    """Record a pending human-in-the-loop labeling request for a candidate new class."""
    req = ApprovalRequest(
        request_id=request_id,
        cluster_id=cluster_id,
        proposed_label=proposed_label,
        decision="pending",
        notes=notes,
    )
    _store.save_approval(req)
    _store.log_event("approval_requested", req.model_dump())
    return req.model_dump()


@mcp.tool()
def run_cmlra_update(
    new_class_names: list[str],
    new_data_ref: str,
    base_version: str = "production",
) -> dict[str, Any]:
    """Trigger a single-step CM-LRA incremental update from an arbitrary model version."""
    result = _engine.incremental_update(
        base_version=base_version,
        new_class_names=new_class_names,
        new_data_ref=new_data_ref,
    )
    return result.model_dump()


@mcp.tool()
def evaluate_and_gate(
    candidate_version: str,
    production_version: str = "production",
) -> dict[str, Any]:
    """Evaluate old-class retention, new-class accuracy, reload parity, and latency gating."""
    report = _engine.evaluate_candidate(
        candidate_version=candidate_version,
        production_version=production_version,
    )
    return report.model_dump()


@mcp.tool()
def promote_or_rollback(
    candidate_version: str,
    action: Literal["promote", "rollback"],
    reason: str = "",
) -> dict[str, Any]:
    """Atomically promote a verified candidate to production or roll it back."""
    info = _engine.promote_or_rollback(
        candidate_version=candidate_version,
        action=action,
        reason=reason,
    )
    return info.model_dump()


if __name__ == "__main__":
    mcp.run(transport="streamable-http")
