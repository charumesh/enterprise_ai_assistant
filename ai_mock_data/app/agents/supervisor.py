"""Supervisor: understands the question, plans, routes, and decides when work is done.

First visit per turn: one LLM call with structured output (intent + search query + filters),
falling back to keywords if the LLM fails. Later visits are deterministic: they read the
last agent's validated output and choose the next step.
"""
from __future__ import annotations

import re
from typing import Any

from langchain_core.messages import BaseMessage

from app.agents.prompts import DEPARTMENTS, DOCUMENT_TYPES, ROUTER_SCHEMA, ROUTER_SYSTEM
from app.core.config import get_settings
from app.core.events import emit
from app.core.llm import LLMClient, LLMError
from app.core.logging import get_logger, log_event
from app.graph.memory import saved_labels_summary
from app.graph.state import GraphContext, State
from app.rlm.prompts import CAUSE_LABELS
from app.security.users import can_research

logger = get_logger(__name__)

_BROAD = re.compile(r"\b(all|every|trends?|patterns?|across|compare|comparison|how many|"
                    r"most common|over the (last|past)|last \d+ months|summari[sz]e)\b", re.I)
_ISO = re.compile(r"^\d{4}-\d{2}-\d{2}$")


def keyword_plan(question: str) -> dict[str, Any]:
    """Fallback when the LLM is unavailable: crude but predictable."""
    words = re.findall(r"\w+", question)
    intent = "unclear" if len(words) < 3 else ("broad" if _BROAD.search(question) else "focused")
    return {"intent": intent, "search_query": question, "departments": None, "document_types": None,
            "date_from": None, "date_to": None, "clarification": None, "use_saved_findings": False,
            "saved_label": None, "source": "keywords"}


def _sanitize_plan(raw: dict[str, Any], question: str) -> dict[str, Any]:
    """Never trust LLM output shape: keep only known values. Filters can only narrow anyway."""
    intent = raw.get("intent") if raw.get("intent") in ("focused", "broad", "unclear") else "focused"
    keep = lambda vals, allowed: [v for v in vals if v in allowed] or None if isinstance(vals, list) else None  # noqa: E731
    date = lambda v: v if isinstance(v, str) and _ISO.match(v) else None  # noqa: E731
    query = raw.get("search_query") if isinstance(raw.get("search_query"), str) else ""
    clar = raw.get("clarification") if isinstance(raw.get("clarification"), str) else None
    return {"intent": intent, "search_query": query.strip()[:500] or question[:500],
            "departments": keep(raw.get("departments"), DEPARTMENTS),
            "document_types": keep(raw.get("document_types"), DOCUMENT_TYPES),
            "date_from": date(raw.get("date_from")), "date_to": date(raw.get("date_to")),
            "clarification": clar[:300] if clar else None,
            "use_saved_findings": raw.get("use_saved_findings") is True,
            "saved_label": raw.get("saved_label") if raw.get("saved_label") in CAUSE_LABELS else None,
            "source": "llm"}


def _history(messages: list[BaseMessage], limit: int = 4) -> str:
    recent = messages[-(limit + 1):-1]  # previous turns, excluding the current question
    return "\n".join(f"{m.type}: {str(m.content)[:300]}" for m in recent)


async def make_plan(question: str, messages: list[BaseMessage], llm: LLMClient | None,
                    saved_summary: str = "") -> dict[str, Any]:
    if llm is None:
        return keyword_plan(question)
    system = ROUTER_SYSTEM.format(today=get_settings().reference_date, departments=DEPARTMENTS,
                                  document_types=DOCUMENT_TYPES)
    history = _history(messages)
    user = ((f"Earlier conversation:\n{history}\n\n" if history else "")
            + (f"{saved_summary}\n\n" if saved_summary else "") + f"Question: {question}")
    try:
        raw = await llm.complete_json([{"role": "system", "content": system},
                                       {"role": "user", "content": user}], ROUTER_SCHEMA, "route")
        return _sanitize_plan(raw, question)
    except LLMError as exc:
        log_event(logger, "supervisor.llm_fallback", 30, error=str(exc))
        emit("error", node="supervisor", error="LLM unavailable, using keyword routing")
        return keyword_plan(question)


def first_route(plan: dict[str, Any], ctx: GraphContext, has_saved: bool = False) -> dict[str, Any]:
    intent = plan["intent"]
    if plan.get("use_saved_findings") and has_saved:
        # Follow-up on earlier research: a cheap retrieval over the saved doc_ids (access re-checked).
        return {"route": "retrieval", "outcome": "answer", "tasks": ["reuse_findings"],
                "current_task": "reuse_findings"}
    if intent == "unclear":
        return {"route": "respond", "outcome": "clarify"}
    if intent == "broad":
        if not can_research(ctx.user):
            return {"route": "respond", "outcome": "restricted"}
        return {"route": "research", "outcome": "answer", "tasks": ["research"], "current_task": "research"}
    return {"route": "retrieval", "outcome": "answer", "tasks": ["retrieve"], "current_task": "retrieve"}


def next_route(state: State, ctx: GraphContext) -> dict[str, Any]:
    """After an agent returns: finish, or escalate a thin focused search once to research."""
    last = state["findings"][-1]
    enough = len(state.get("evidence", [])) >= get_settings().min_evidence_hits
    if (last["agent"] == "retrieval" and last["status"] != "failed" and not enough
            and state.get("current_task") != "reuse_findings"  # a follow-up never re-runs research
            and can_research(ctx.user) and state.get("retry_count", 0) == 0):
        return {"route": "research", "retry_count": 1, "current_task": "research"}
    return {"route": "respond", "current_task": None}


async def supervisor_node(state: State, ctx: GraphContext) -> dict[str, Any]:
    steps = state.get("step_count", 0) + 1
    s = get_settings()
    if state.get("outcome") == "blocked":
        return {"step_count": steps, "route": "respond"}
    if steps > s.max_steps:
        emit("error", node="supervisor", error="step limit reached")
        return {"step_count": steps, "route": "respond", "coverage": "partial",
                "errors": [*state.get("errors", []), "step limit reached"]}
    if state.get("plan") is None:
        saved = state.get("saved_findings") or []
        plan = await make_plan(state["question"], state.get("messages", []), ctx.llm,
                               saved_labels_summary(saved))
        update = {"plan": plan, **first_route(plan, ctx, has_saved=bool(saved))}
    else:
        update = next_route(state, ctx)
    emit("node_end", node="supervisor_decision", route=update["route"],
         intent=(update.get("plan") or state.get("plan") or {}).get("intent"))
    return {"step_count": steps, **update}
