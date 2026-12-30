import json
import sqlite3
from typing import Any

from langchain.agents import create_agent
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage
from langchain_core.tools import tool

from core import get_model, settings as core_settings

from .engine import CMLRAEngine

SYSTEM_PROMPT = (
    "You are FlowEvo, an encrypted-traffic investigation assistant. "
    "Autonomously choose and call the available read-only tools to investigate traffic health, "
    "batch trends, unknown clusters, historical cases, and model versions before answering. "
    "Never guess plaintext application names from encrypted traffic statistics alone. "
    "Always answer concisely in Chinese with concrete evidence from tool outputs and actionable next steps."
)


def build_investigation_agent(engine: CMLRAEngine):
    @tool
    def get_traffic_health(window_label: str = "latest") -> str:
        """Query aggregated traffic volume, unknown ratio, class distribution, and preprocessing fault status."""
        return json.dumps(engine.get_traffic_health(window_label=window_label).model_dump(), ensure_ascii=False)

    @tool
    def get_recent_batches(limit: int = 5) -> str:
        """Query recent per-batch prediction records in reverse chronological order to compare unknown-ratio and fault trends."""
        return json.dumps(engine.store.get_recent_batches(limit=limit), ensure_ascii=False)

    @tool
    def cluster_quarantine(min_cluster_size: int = 20) -> str:
        """Run read-only HDBSCAN clustering over quarantined 2048-d embeddings without mutating approval snapshots."""
        return json.dumps(
            engine.cluster_quarantine(min_cluster_size=min_cluster_size, persist=False).model_dump(),
            ensure_ascii=False,
        )

    @tool
    def search_historical_cases(query: str, top_k: int = 3) -> str:
        """Search the LRU-cached historical incident knowledge base for similar drift, fault, or new-class cases."""
        cases, cache_hit = engine.case_retriever.search(query, top_k=top_k)
        return json.dumps(
            {"cache_hit": cache_hit, "cache_stats": engine.case_retriever.cache_stats(), "cases": cases},
            ensure_ascii=False,
        )

    @tool
    def list_model_versions() -> str:
        """List registered CM-LRA model versions, their statuses, and evaluation metrics."""
        if not engine.store.db_path.exists():
            return json.dumps([])
        with sqlite3.connect(engine.store.db_path) as conn:
            conn.row_factory = sqlite3.Row
            rows = conn.execute(
                "SELECT version, parent_version, stage, status, storage_bytes, metrics_json FROM model_versions ORDER BY created_at DESC LIMIT 10"
            ).fetchall()
        out = [
            {
                "version": r["version"],
                "parent_version": r["parent_version"],
                "stage": r["stage"],
                "status": r["status"],
                "storage_bytes": r["storage_bytes"],
                "metrics": json.loads(r["metrics_json"]),
            }
            for r in rows
        ]
        return json.dumps(out, ensure_ascii=False)

    model = get_model(core_settings.DEFAULT_MODEL)
    return create_agent(
        model=model,
        tools=[
            get_traffic_health,
            get_recent_batches,
            cluster_quarantine,
            search_historical_cases,
            list_model_versions,
        ],
        system_prompt=SYSTEM_PROMPT,
        name="flowevo-investigator",
    )


def run_investigation(
    engine: CMLRAEngine,
    question: str,
    history: list[BaseMessage] | None = None,
) -> dict[str, Any]:
    agent = build_investigation_agent(engine)
    input_msgs: list[BaseMessage] = list(history or [])
    start_idx = len(input_msgs)
    input_msgs.append(HumanMessage(content=question))
    result = agent.invoke({"messages": input_msgs})
    all_msgs = result.get("messages", [])
    new_msgs = all_msgs[start_idx:]

    trace: list[dict[str, Any]] = []
    answer = ""
    input_tokens = 0
    output_tokens = 0
    for m in new_msgs:
        if isinstance(m, AIMessage):
            usage = getattr(m, "usage_metadata", None) or {}
            input_tokens += int(usage.get("input_tokens", 0) or 0)
            output_tokens += int(usage.get("output_tokens", 0) or 0)
            if getattr(m, "tool_calls", None):
                for tc in m.tool_calls:
                    trace.append({"tool": tc.get("name"), "args": tc.get("args")})
            if m.content:
                answer = str(m.content)
        elif isinstance(m, ToolMessage):
            if trace and "output_preview" not in trace[-1]:
                trace[-1]["output_preview"] = str(m.content)[:220]

    updated_history = list(history or [])
    updated_history.append(HumanMessage(content=question))
    if answer:
        updated_history.append(AIMessage(content=answer))
    return {
        "answer": answer,
        "tool_trace": trace,
        "history": updated_history,
        "usage": {
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "total_tokens": input_tokens + output_tokens,
        },
    }
