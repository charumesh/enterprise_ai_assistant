"""Per-request context (request id, user, tool-call budget) carried in context variables.

Set once by the API/runner at the start of a turn. Logs pick up request_id/user_id/role from
here, and the gateway enforces the per-question tool-call cap with it. Context variables are
copied into every task LangGraph starts, so the values follow the whole run.
"""
from __future__ import annotations

from contextvars import ContextVar
from dataclasses import dataclass, field


@dataclass
class RequestContext:
    request_id: str
    user_id: str
    role: str
    tool_calls_left: int
    tool_calls_made: int = field(default=0)


current: ContextVar[RequestContext | None] = ContextVar("request_context", default=None)


def get() -> RequestContext | None:
    return current.get()
