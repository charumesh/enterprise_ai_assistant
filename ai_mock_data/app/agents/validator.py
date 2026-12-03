"""Validation node: checks the draft in code; one retry with feedback; then a safe fallback.

Only the validated answer is added to the conversation and streamed to the client.
"""
from __future__ import annotations

from typing import Any

from langchain_core.messages import AIMessage

from app.agents import prompts as P
from app.agents.response import canned_reply, research_fallback, sources_list
from app.core.events import emit
from app.graph.state import GraphContext, State
from app.graph.validation import feedback_text, output_filter, validate_answer

MAX_ATTEMPTS = 2  # first draft + one retry


def fallback_answer(state: State, role: str) -> str:
    """Safe answer built from computed data only. If even this fails the filter, say so plainly."""
    research = state.get("research_result")
    if research and research.get("status") != "failed":
        text = research_fallback(research)
    elif state.get("evidence"):
        text = f"{P.MSG_VALIDATION_FALLBACK}\n{sources_list(state['evidence'])}"
    else:
        text = P.MSG_NOTHING_FOUND
    return P.MSG_SAFE_FALLBACK if output_filter(text, role) else text


async def validate_node(state: State, ctx: GraphContext) -> dict[str, Any]:
    answer = state.get("draft_answer") or ""
    grounded = canned_reply(state) is None  # canned replies used no evidence
    result = validate_answer(answer, role=ctx.user.role, evidence=state.get("evidence", []),
                             research=state.get("research_result"), grounded=grounded)
    attempts = state.get("validation_attempts", 0) + 1
    if result.ok:
        emit("validation", ok=True, attempt=attempts)
        return _final(answer, result.to_dict(), attempts)
    # Retry once, but only for drafts the LLM wrote; canned text cannot improve by retrying.
    if grounded and attempts < MAX_ATTEMPTS and ctx.llm is not None:
        emit("validation", ok=False, attempt=attempts, problems=result.problems[:5], action="retry")
        return {"validation_attempts": attempts, "validation_feedback": feedback_text(result),
                "validation_result": result.to_dict()}
    fallback = fallback_answer(state, ctx.user.role)
    emit("validation", ok=False, attempt=attempts, problems=result.problems[:5], action="fallback")
    return _final(fallback, {**result.to_dict(), "fallback": True}, attempts)


def _final(answer: str, result: dict[str, Any], attempts: int) -> dict[str, Any]:
    return {"draft_answer": answer, "validation_result": result, "validation_attempts": attempts,
            "validation_feedback": None, "messages": [AIMessage(content=answer)]}


def after_validation(state: State) -> str:
    """Retry goes back to the response agent; otherwise the turn ends."""
    return "response_agent" if state.get("validation_feedback") else "end"
