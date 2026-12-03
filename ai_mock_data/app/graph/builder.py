"""Wire the graph.

    START -> guard_input -> supervisor -> retrieval_agent -> supervisor (loop)
                                       -> research (RLM)  -> supervisor
                                       -> response_agent  -> validate -> END
                                                    ^-- one retry ---/
"""
from __future__ import annotations

from collections.abc import Awaitable, Callable
from typing import Any

from langchain_core.messages import HumanMessage
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph import END, START, StateGraph
from langgraph.runtime import Runtime

from app.agents.research import research_node
from app.agents.response import response_node
from app.agents.retrieval import retrieval_node
from app.agents.supervisor import supervisor_node
from app.agents.validator import after_validation, validate_node
from app.core.config import get_settings
from app.core.events import agent_state, emit
from app.graph.memory import trim_messages
from app.graph.state import GraphContext, State, reset_question_state
from app.security.guardrails import check_input

NodeFn = Callable[[State, GraphContext], Awaitable[dict[str, Any]]]

# What each agent is doing, in words a user understands (agent board in the UI).
AGENT_NAMES = {"guard_input": "input_guard", "supervisor": "supervisor", "retrieval_agent": "retrieval",
               "research": "research", "response_agent": "response", "validate": "validator"}
START_TASKS = {
    "guard_input": "Checking the question",
    "supervisor": "Deciding how to answer",
    "retrieval_agent": "Searching the documents",
    "research": "Running multi-document research (RLM)",
    "response_agent": "Writing the answer from the evidence",
    "validate": "Checking citations, quotes and safety rules",
}


def _done_task(name: str, state: State, update: dict[str, Any]) -> str:
    """A short summary of what the agent just finished."""
    merged = {**state, **update}
    if name == "guard_input":
        return "Input blocked" if update.get("outcome") == "blocked" else "Input accepted"
    if name == "supervisor":
        intent = (merged.get("plan") or {}).get("intent", "?")
        return f"Routed: {intent} -> {merged.get('route')}"
    if name == "retrieval_agent":
        ev = merged.get("evidence", [])
        return f"Found {len(ev)} passages in {len({e['doc_id'] for e in ev})} documents"
    if name == "research":
        result = merged.get("research_result") or {}
        return result.get("coverage") or "Research did not complete"
    if name == "response_agent":
        return "Draft ready for checking"
    if name == "validate":
        v = merged.get("validation_result") or {}
        if merged.get("validation_feedback"):
            return "Problems found: asking for one rewrite"
        return "Passed" if v.get("ok") else "Failed twice: safe fallback used"
    return "Done"


def _node(name: str, fn: NodeFn) -> Callable[[State, Runtime[GraphContext]], Awaitable[dict[str, Any]]]:
    """Adapt (state, ctx) functions to LangGraph nodes and emit start/end + agent-state events.

    No functools.wraps: LangGraph inspects the signature to inject `runtime`, and wraps
    would expose the inner (state, ctx) signature instead.
    """
    agent = AGENT_NAMES[name]

    async def wrapper(state: State, runtime: Runtime[GraphContext]) -> dict[str, Any]:
        emit("node_start", node=name)
        agent_state(agent, "working", START_TASKS[name])
        try:
            update = await fn(state, runtime.context)
        except Exception as exc:
            emit("error", node=name, error=type(exc).__name__)
            agent_state(agent, "failed", f"Failed: {type(exc).__name__}")
            raise
        emit("node_end", node=name)
        agent_state(agent, "done", _done_task(name, state, update))
        return update

    wrapper.__name__ = name
    return wrapper


async def guard_input_node(state: State, ctx: GraphContext) -> dict[str, Any]:
    """Trim memory, reset per-question state, then run cheap input checks."""
    messages = state["messages"]
    last = messages[-1]
    question = str(last.content) if isinstance(last, HumanMessage) else ""
    update: dict[str, Any] = reset_question_state(question)
    removed = trim_messages(messages, get_settings().memory_max_messages)
    if removed:
        update["messages"] = removed
    guard = check_input(question, get_settings().max_input_chars)
    if not guard.allowed:
        emit("error", node="guard_input", error=f"input blocked: {guard.reason}")
        update.update(outcome="blocked", route="respond")
    elif guard.role_claim:
        emit("node_end", node="guard_input_flag", flag="role_claim_ignored", role=ctx.user.role)
    return update


def _route(state: State) -> str:
    return {"retrieval": "retrieval_agent", "research": "research"}.get(state.get("route"), "response_agent")


def build_graph(checkpointer: BaseCheckpointSaver | None = None):
    g = StateGraph(State, context_schema=GraphContext)
    for name, fn in (("guard_input", guard_input_node), ("supervisor", supervisor_node),
                     ("retrieval_agent", retrieval_node), ("research", research_node),
                     ("response_agent", response_node), ("validate", validate_node)):
        g.add_node(name, _node(name, fn))
    g.add_edge(START, "guard_input")
    g.add_edge("guard_input", "supervisor")
    g.add_conditional_edges("supervisor", _route, ["retrieval_agent", "research", "response_agent"])
    g.add_edge("retrieval_agent", "supervisor")
    g.add_edge("research", "supervisor")
    g.add_edge("response_agent", "validate")
    g.add_conditional_edges("validate", after_validation, {"response_agent": "response_agent", "end": END})
    return g.compile(checkpointer=checkpointer)
