"""Run one conversation turn and stream activity events.

    async for event in stream_turn(user, thread_id, "How do I restart ...?"):
        ...  # ActivityEvent: node_start/node_end/tool_call/retrieval/error, then one "answer"

The FastAPI layer (step 5) will forward these events to the UI as server-sent events.
"""
from __future__ import annotations

import uuid
from collections.abc import AsyncIterator, Callable
from pathlib import Path
from typing import Any

import aiosqlite
from langchain_core.messages import HumanMessage
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver

from app.core import request_context
from app.core.config import get_settings
from app.core.errors import AppError
from app.core.events import ActivityEvent
from app.core.llm import LLMClient, LLMError, get_llm
from app.core.logging import get_logger, log_event
from app.graph.builder import build_graph
from app.graph.state import GraphContext
from app.security.access import User
from app.tools.gateway import ToolGateway, gateway as default_gateway

logger = get_logger(__name__)
MSG_INTERNAL_ERROR = "Sorry, something went wrong while answering. Please try again."


class ThreadAccessError(AppError):
    """The thread belongs to another user."""


async def claim_thread(conn: aiosqlite.Connection, thread_id: str, user: User) -> None:
    """Bind a new thread to this user, or verify an existing one belongs to them."""
    await conn.execute("CREATE TABLE IF NOT EXISTS thread_owners "
                       "(thread_id TEXT PRIMARY KEY, user_id TEXT NOT NULL)")
    await conn.execute("INSERT OR IGNORE INTO thread_owners VALUES (?, ?)", (thread_id, user.user_id))
    await conn.commit()
    async with conn.execute("SELECT user_id FROM thread_owners WHERE thread_id = ?", (thread_id,)) as cur:
        row = await cur.fetchone()
    if row is None or row[0] != user.user_id:
        raise ThreadAccessError("thread belongs to another user")


def _default_llm() -> LLMClient | None:
    try:
        return get_llm()
    except LLMError as exc:
        log_event(logger, "llm.unavailable", 40, error=str(exc))
        return None


def _final_event(state: dict[str, Any]) -> ActivityEvent:
    evidence = state.get("evidence", [])
    return ActivityEvent("answer", {
        "answer": state.get("draft_answer") or MSG_INTERNAL_ERROR,
        "outcome": state.get("outcome"),
        "route": (state.get("plan") or {}).get("intent"),
        "coverage": state.get("coverage"),
        "citations": sorted({e["doc_id"] for e in evidence}),
        "evidence_ids": [e["chunk_id"] for e in evidence],
        "errors": state.get("errors", []),
        "research": {k: v for k, v in (state.get("research_result") or {}).items()
                     if k in ("status", "coverage", "label_counts", "unresolved", "budget", "rounds")} or None,
        "validation": state.get("validation_result"),
    })


async def thread_owner(thread_id: str, checkpoint_path: Path | None = None) -> str | None:
    """Owner user id of a thread, or None if it does not exist yet. Read-only."""
    path = checkpoint_path or get_settings().checkpoint_path
    if not path.exists():
        return None
    async with aiosqlite.connect(str(path)) as conn:
        try:
            async with conn.execute("SELECT user_id FROM thread_owners WHERE thread_id = ?", (thread_id,)) as cur:
                row = await cur.fetchone()
        except aiosqlite.OperationalError:  # table not created yet
            return None
    return row[0] if row else None


async def get_history(user: User, thread_id: str, checkpoint_path: Path | None = None) -> list[dict[str, str]] | None:
    """Messages of a thread, only for its owner. None means 'not found' (also for other users)."""
    path = checkpoint_path or get_settings().checkpoint_path
    if await thread_owner(thread_id, path) != user.user_id:
        return None
    async with AsyncSqliteSaver.from_conn_string(str(path)) as saver:
        snapshot = await build_graph(saver).aget_state({"configurable": {"thread_id": thread_id}})
    messages = (snapshot.values or {}).get("messages", [])
    return [{"role": "user" if m.type == "human" else "assistant", "content": str(m.content)} for m in messages]


async def stream_turn(
    user: User,
    thread_id: str,
    message: str,
    *,
    llm: LLMClient | None = None,
    gateway: ToolGateway | None = None,
    checkpoint_path: Path | None = None,
    request_id: str | None = None,
    charge_extra: Callable[[float], bool] | None = None,
) -> AsyncIterator[ActivityEvent]:
    s = get_settings()
    path = checkpoint_path or s.checkpoint_path
    path.parent.mkdir(parents=True, exist_ok=True)
    token = request_context.current.set(request_context.RequestContext(
        request_id=request_id or uuid.uuid4().hex[:12], user_id=user.user_id, role=user.role,
        tool_calls_left=s.max_tool_calls_per_question))
    try:
        async for event in _stream(user, thread_id, message, path, llm, gateway, charge_extra):
            yield event
    finally:
        try:
            request_context.current.reset(token)
        except ValueError:  # generator closed from another context; nothing to restore
            pass


async def _stream(user: User, thread_id: str, message: str, path: Path, llm: LLMClient | None,
                  gateway: ToolGateway | None, charge_extra: Callable[[float], bool] | None,
                  ) -> AsyncIterator[ActivityEvent]:
    async with AsyncSqliteSaver.from_conn_string(str(path)) as saver:
        await claim_thread(saver.conn, thread_id, user)  # raises before any graph work
        graph = build_graph(saver)
        context = GraphContext(user=user, gateway=gateway or default_gateway,
                               llm=llm if llm is not None else _default_llm(), charge_extra=charge_extra)
        config = {
            "configurable": {"thread_id": thread_id},
            "run_name": "enterprise_assistant_turn",
            "tags": ["enterprise-assistant", f"role:{user.role}"],
            "metadata": {"user_id": user.user_id, "user_role": user.role, "thread_id": thread_id},
        }
        final: dict[str, Any] = {}
        try:
            # subgraphs=True: events emitted inside the RLM subgraph reach this stream too.
            async for part in graph.astream({"messages": [HumanMessage(content=message)]}, config,
                                            context=context, stream_mode=["custom", "values"],
                                            version="v2", subgraphs=True):
                if part["type"] == "custom":
                    yield ActivityEvent(**part["data"])
                elif part["type"] == "values" and not part["ns"]:  # top-level state only
                    final = part["data"]
        except Exception as exc:  # noqa: BLE001 - the user gets a safe message; details are logged
            log_event(logger, "turn.failed", 40, error=type(exc).__name__, thread_id=thread_id)
            yield ActivityEvent("error", {"node": "runner", "error": type(exc).__name__})
            final = {"draft_answer": MSG_INTERNAL_ERROR}
        yield _final_event(final)


async def run_turn(user: User, thread_id: str, message: str, **kwargs: Any) -> tuple[dict[str, Any], list[ActivityEvent]]:
    """Convenience for scripts and tests: collect all events, return (answer data, events)."""
    events = [e async for e in stream_turn(user, thread_id, message, **kwargs)]
    return events[-1].data, events
