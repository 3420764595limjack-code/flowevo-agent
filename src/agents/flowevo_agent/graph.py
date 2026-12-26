import json
import logging
from typing import Any

from langchain_core.messages import AIMessage
from langchain_core.tools import BaseTool
from langchain_mcp_adapters.client import MultiServerMCPClient
from langchain_mcp_adapters.sessions import Connection, StreamableHttpConnection
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.types import interrupt

from agents.lazy_agent import LazyLoadingAgent
from core import get_model, settings
from flowevo.config import settings as flowevo_settings

from .state import FlowEvoState

logger = logging.getLogger(__name__)


class FlowEvoAgent(LazyLoadingAgent):
    def __init__(self) -> None:
        super().__init__()
        self._mcp_client: MultiServerMCPClient | None = None
        self._tools_by_name: dict[str, BaseTool] = {}

    async def load(self) -> None:
        try:
            connections: dict[str, Connection] = {
                "flowevo": StreamableHttpConnection(
                    transport="streamable_http",
                    url=flowevo_settings.MCP_SERVER_URL,
                )
            }
            self._mcp_client = MultiServerMCPClient(connections)
            tools = await self._mcp_client.get_tools()
            self._tools_by_name = {t.name: t for t in tools}
            logger.info("FlowEvo agent loaded %d MCP tools", len(tools))
        except Exception as exc:
            logger.warning("FlowEvo MCP server unavailable (%s); running graph without tools", exc)
            self._mcp_client = None
            self._tools_by_name = {}
        self._graph = self._build_graph()
        self._loaded = True

    async def _call_tool(self, name: str, payload: dict[str, Any]) -> dict[str, Any]:
        tool = self._tools_by_name.get(name)
        if tool is None:
            return {"status": "unavailable", "tool": name}
        result = await tool.ainvoke(payload)
        if isinstance(result, dict):
            return result
        if isinstance(result, list) and result:
            first = result[0]
            if isinstance(first, dict) and first.get("type") == "text":
                try:
                    parsed = json.loads(first.get("text", "{}"))
                    if isinstance(parsed, dict):
                        return parsed
                except json.JSONDecodeError:
                    pass
        if isinstance(result, str):
            try:
                parsed = json.loads(result)
                if isinstance(parsed, dict):
                    return parsed
            except json.JSONDecodeError:
                pass
        return {"result": result}

    def _build_graph(self) -> CompiledStateGraph:
        workflow = StateGraph(FlowEvoState)

        async def _llm_summarize(prompt: str, fallback: str) -> AIMessage:
            try:
                model = get_model(settings.DEFAULT_MODEL)
                reply = await model.ainvoke(prompt)
                if isinstance(reply, AIMessage):
                    return reply
                return AIMessage(content=str(getattr(reply, "content", reply)))
            except Exception as exc:
                logger.warning("LLM summary unavailable (%s); using fallback", exc)
                return AIMessage(content=fallback)

        async def inspect_node(state: FlowEvoState) -> dict[str, Any]:
            health = await self._call_tool("get_traffic_health", {"window_label": "latest"})
            clusters = await self._call_tool("cluster_quarantine", {})
            return {"health": health, "cluster_report": clusters}

        async def triage_node(state: FlowEvoState) -> dict[str, Any]:
            health = state.get("health", {})
            if health.get("preprocessing_anomaly"):
                fallback = (
                    f"Detected preprocessing anomaly (empty={health.get('empty_flow_rate')}, "
                    f"truncated={health.get('truncated_rate')}); update paused."
                )
                msg = await _llm_summarize(
                    f"Write a concise preprocessing fault alert for an encrypted-traffic pipeline "
                    f"and advise pausing continual updates based on: {health}",
                    fallback,
                )
                return {
                    "triage_decision": "preprocessing_fault",
                    "final_action": "paused",
                    "messages": [msg],
                }
            clusters = state.get("cluster_report", {}).get("clusters", [])
            if not clusters:
                return {
                    "triage_decision": "no_action",
                    "final_action": "no_action",
                    "messages": [AIMessage(content="No stable unknown cluster detected.")],
                }
            top = clusters[0]
            if top.get("suggested_kind") == "possible_drift":
                fallback = (
                    f"Cluster {top.get('cluster_id')} resembles existing class "
                    f"{top.get('nearest_known_class')}; flagged as possible drift."
                )
                msg = await _llm_summarize(
                    f"Write a concise drift report explaining why this cluster resembles an existing "
                    f"class and should not trigger new-class creation yet: {top}",
                    fallback,
                )
                return {
                    "triage_decision": "possible_drift",
                    "selected_cluster_id": top.get("cluster_id"),
                    "final_action": "paused",
                    "messages": [msg],
                }
            sample_profile = await self._call_tool(
                "inspect_cluster_samples",
                {
                    "cluster_id": top.get("cluster_id", ""),
                    "representative_flow_ids": top.get("representative_flow_ids", [])[:8],
                },
            )
            fallback = (
                f"Candidate new-class cluster {top.get('cluster_id')} (size={top.get('size')}, "
                f"compactness={top.get('compactness')}) awaiting human labeling."
            )
            summary = await _llm_summarize(
                f"Summarize this unknown encrypted-traffic cluster and its representative sample "
                f"profiles briefly for human review without guessing plaintext app identity. "
                f"Cluster: {top}. Samples: {sample_profile}",
                fallback,
            )
            return {
                "triage_decision": "candidate_new_class",
                "selected_cluster_id": top.get("cluster_id"),
                "messages": [summary],
            }

        def route_after_triage(state: FlowEvoState) -> str:
            if state.get("triage_decision") == "candidate_new_class":
                return "human_approval"
            return END

        def human_approval_node(state: FlowEvoState) -> dict[str, Any]:
            response = interrupt(
                {
                    "cluster_id": state.get("selected_cluster_id"),
                    "instruction": "Approve with confirmed class label or reject.",
                }
            )
            if isinstance(response, dict):
                decision = response.get("decision", "rejected")
                label = response.get("label")
            else:
                decision = "rejected"
                label = None
            return {"human_decision": decision, "confirmed_label": label}

        def route_after_approval(state: FlowEvoState) -> str:
            if state.get("human_decision") == "approved" and state.get("confirmed_label"):
                return "update_and_gate"
            return END

        async def update_and_gate_node(state: FlowEvoState) -> dict[str, Any]:
            label = state.get("confirmed_label") or ""
            upd = await self._call_tool(
                "run_cmlra_update",
                {"new_class_names": [label], "new_data_ref": state.get("selected_cluster_id", "")},
            )
            cand = upd.get("candidate_version")
            if not cand:
                return {
                    "final_action": "paused",
                    "messages": [AIMessage(content=f"Incremental update unavailable: {upd}")],
                }
            gate = await self._call_tool("evaluate_and_gate", {"candidate_version": cand})
            action = "promote" if gate.get("passed") else "rollback"
            await self._call_tool(
                "promote_or_rollback",
                {"candidate_version": cand, "action": action, "reason": str(gate.get("reasons", []))},
            )
            final = "promoted" if action == "promote" else "rolled_back"
            fallback = f"Candidate {cand} {final}. Gate: {gate}"
            if final == "rolled_back":
                msg = await _llm_summarize(
                    f"Diagnose why continual-learning candidate {cand} failed deployment gating "
                    f"and was rolled back, focusing on old-class forgetting and old-to-new errors. "
                    f"Gate report: {gate}",
                    fallback,
                )
            else:
                msg = AIMessage(content=fallback)
            return {
                "candidate_version": cand,
                "gate_report": gate,
                "final_action": final,
                "messages": [msg],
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

        return workflow.compile()


flowevo_agent = FlowEvoAgent()
