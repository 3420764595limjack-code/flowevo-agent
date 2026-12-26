from typing import Annotated, Any, Literal, TypedDict

from langgraph.graph.message import add_messages


class FlowEvoState(TypedDict, total=False):
    messages: Annotated[list[Any], add_messages]
    health: dict[str, Any]
    cluster_report: dict[str, Any]
    selected_cluster_id: str | None
    triage_decision: Literal["preprocessing_fault", "possible_drift", "candidate_new_class", "no_action"]
    human_decision: Literal["approved", "rejected"] | None
    confirmed_label: str | None
    candidate_version: str | None
    gate_report: dict[str, Any]
    final_action: Literal["promoted", "rolled_back", "paused", "no_action"]
