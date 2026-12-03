"""Activity events: the single place nodes and the gateway report what they are doing.

Each event goes to the structured log and, when running inside a graph, to LangGraph's
custom stream (`stream_mode="custom"`). The runner turns that stream into an async
iterator a UI can consume (server-sent events in step 5).
"""
from __future__ import annotations

import time
from dataclasses import asdict, dataclass, field
from typing import Any, Literal

from app.core.logging import get_logger, log_event

logger = get_logger("activity")

EventType = Literal[
    "node_start", "node_end", "tool_call", "retrieval", "error", "answer",
    # RLM (research agent)
    "round_started", "plan_produced", "code_checked", "sub_agent_started", "sub_agent_finished",
    "review_decision", "aggregation", "limit_hit",
    # step 5
    "agent_state", "memory_update", "validation",
]
AgentStatus = Literal["waiting", "working", "done", "failed", "skipped"]


@dataclass(frozen=True)
class ActivityEvent:
    type: EventType
    data: dict[str, Any] = field(default_factory=dict)
    ts: float = field(default_factory=time.time)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def agent_state(agent: str, status: AgentStatus, task: str = "", depth: int | None = None) -> None:
    """Who is working on what right now, in plain words, for the UI's agent board."""
    data: dict[str, Any] = {"agent": agent, "status": status, "task": task[:160]}
    if depth is not None:
        data["depth"] = depth
    emit("agent_state", **data)


def emit(event_type: EventType, **data: Any) -> None:
    event = ActivityEvent(event_type, data)
    log_event(logger, f"activity.{event_type}", 40 if event_type == "error" else 20, **data)
    try:
        from langgraph.config import get_stream_writer

        get_stream_writer()(event.to_dict())
    except RuntimeError:
        pass  # called outside a graph run (e.g. a direct gateway call in tests)
