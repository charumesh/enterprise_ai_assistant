"""Response agent: writes the final answer from evidence only.

Canned replies (blocked, clarify, restricted, service failure, nothing found) need no LLM.
Only an answer over real evidence costs one LLM call; if that call fails the user still
gets the list of sources instead of an error.
"""
from __future__ import annotations

import json
from html import escape
from typing import Any

from app.agents import prompts as P
from app.core.events import emit
from app.core.llm import LLMError
from app.core.logging import get_logger, log_event
from app.graph.state import GraphContext, State

logger = get_logger(__name__)


def format_evidence(evidence: list[dict[str, Any]]) -> str:
    """Evidence as delimited data. Attribute values are escaped so text cannot break out.

    Chunk ids stay in state for traceability but are not shown to the model, which otherwise
    tends to cite them instead of doc_id + section.
    """
    items = [
        f'<item doc_id="{escape(e["doc_id"])}" '
        f'section="{escape(e["section"])}" date="{escape(str(e["created_date"]))}" '
        f'flagged="{str(e["flagged"]).lower()}">\n{escape(e["snippet"])}\n</item>'
        for e in evidence
    ]
    return "<evidence>\n" + "\n".join(items) + "\n</evidence>"


def sources_list(evidence: list[dict[str, Any]]) -> str:
    seen: dict[str, str] = {}
    for e in evidence:
        seen.setdefault(f'{e["doc_id"]} §{e["section"]}', e["title"])
    return "\n".join(f"- [{ref}] {title}" for ref, title in seen.items())


def canned_reply(state: State) -> str | None:
    """Replies that need no LLM. None means: write an answer from evidence."""
    outcome = state.get("outcome")
    if outcome == "blocked":
        return P.MSG_BLOCKED
    if outcome == "rate_limited":
        return P.MSG_RATE_LIMITED_RESEARCH
    if outcome == "restricted":
        return P.MSG_RESTRICTED
    if outcome == "clarify":
        return (state.get("plan") or {}).get("clarification") or P.MSG_CLARIFY_DEFAULT
    research = state.get("research_result")
    if research and research.get("status") != "failed":
        return None  # write from the analysis, even when nothing was flagged
    if state.get("evidence"):
        return None
    findings = state.get("findings", [])
    if any(f["agent"] == "retrieval" and f["status"] == "failed" for f in findings):
        return P.MSG_SERVICE_FAILED
    if findings and findings[-1]["agent"] == "research":
        return P.MSG_RESEARCH_UNAVAILABLE
    return P.MSG_NOTHING_FOUND


def normalize_citations(text: str) -> str:
    """Some models (gpt-oss) cite with 【...】 despite instructions; use the documented [...] form."""
    return text.replace("【", "[").replace("】", "]")


def _feedback(state: State) -> str:
    """On the one validation retry, tell the model exactly what failed."""
    fb = state.get("validation_feedback")
    return f"\n\n{fb}" if fb else ""


MAX_EVIDENCE_LINES = 12
MAX_QUOTE_CHARS = 220


def _short_quote(quote: str) -> str:
    """Cut on a word boundary. A prefix of a verified quote is still verbatim."""
    quote = " ".join(quote.split())
    if len(quote) <= MAX_QUOTE_CHARS:
        return quote
    return quote[:MAX_QUOTE_CHARS].rsplit(" ", 1)[0] + " …"


def evidence_block(result: dict[str, Any]) -> str:
    """Verified quotes, written by code (never by the model), one line per flagged document."""
    docs = [d for d in result["per_document"] if d["flag"] and d["evidence"].get("quote")]
    if not docs:
        return ""
    lines = [f"- [{d['doc_id']}] “{_short_quote(d['evidence']['quote'])}”" for d in docs[:MAX_EVIDENCE_LINES]]
    more = f"\n- …and {len(docs) - MAX_EVIDENCE_LINES} more documents" if len(docs) > MAX_EVIDENCE_LINES else ""
    return "\n\n**Verified evidence** (exact quotes, checked against the source passages)\n" + "\n".join(lines) + more


def research_payload(result: dict[str, Any]) -> str:
    """The analysis as compact JSON for the response prompt. No quotes: the model must not quote."""
    docs = [{"doc_id": d["doc_id"], "flag": d["flag"], "cause_label": d["cause_label"],
             "description": (d.get("description") or "")[:120]} for d in result["per_document"]]
    payload = {k: result[k] for k in ("status", "coverage", "analysed", "candidates", "flagged",
                                      "label_counts", "notes")}
    return json.dumps({**payload, "documents": docs}, ensure_ascii=False)


def research_fallback(result: dict[str, Any]) -> str:
    """Answer without the LLM: the computed counts are already the substance."""
    lines = [f"Analysis result ({result['coverage']}):"]
    for label, n in result["label_counts"].items():
        docs = [d["doc_id"] for d in result["per_document"] if d["flag"] and (d["cause_label"] or "unmapped") == label]
        lines.append(f"- {label.replace('_', ' ')}: {n} [{', '.join(docs)}]")
    lines += [f"Note: {n}" for n in result["notes"]]
    return "\n".join(lines)


async def write_research_answer(state: State, ctx: GraphContext) -> str:
    result = state["research_result"]
    if ctx.llm is None:
        return research_fallback(result)
    user = f"Question: {state['question']}\n\n<analysis>\n{research_payload(result)}\n</analysis>{_feedback(state)}"
    try:
        text = await ctx.llm.complete([{"role": "system", "content": P.RESEARCH_SYSTEM},
                                       {"role": "user", "content": user}], max_tokens=1200)
        return normalize_citations(text) + evidence_block(result)
    except LLMError as exc:
        log_event(logger, "response.llm_failed", 40, error=str(exc))
        emit("error", node="response_agent", error="LLM unavailable, returning computed result")
        return research_fallback(result)


async def write_answer(state: State, ctx: GraphContext) -> str:
    evidence = state["evidence"]
    if ctx.llm is None:
        return f"{P.MSG_LLM_FAILED}\n{sources_list(evidence)}"
    user = f"Question: {state['question']}\n\n{format_evidence(evidence)}{_feedback(state)}"
    try:
        text = await ctx.llm.complete([{"role": "system", "content": P.RESPONSE_SYSTEM},
                                       {"role": "user", "content": user}], max_tokens=700)
        return normalize_citations(text)
    except LLMError as exc:
        log_event(logger, "response.llm_failed", 40, error=str(exc))
        emit("error", node="response_agent", error="LLM unavailable, returning sources")
        return f"{P.MSG_LLM_FAILED}\n{sources_list(evidence)}"


async def response_node(state: State, ctx: GraphContext) -> dict[str, Any]:
    answer = canned_reply(state)
    if answer is None:
        research = state.get("research_result")
        if research and research.get("status") != "failed":
            answer = await write_research_answer(state, ctx)  # partial status is stated in the answer
        else:
            answer = await write_answer(state, ctx)
            if state.get("coverage") == "partial":
                answer += P.MSG_PARTIAL_NOTE
    # The validator adds the final answer to the conversation, so failed drafts never enter memory.
    return {"draft_answer": answer}
