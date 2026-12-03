"""Research agent: broad multi-document questions via the RLM (step 4).

The supervisor only routes here for roles that may research. The check is repeated here so
the agent is safe even if routing changes.
"""
from __future__ import annotations

from typing import Any

from app.core.budget import Budget
from app.core.config import get_settings
from app.core.events import emit
from app.graph.memory import save_findings
from app.graph.state import AgentOutput, GraphContext, State
from app.rlm.cache import FindingCache
from app.rlm.graph import run_rlm
from app.rlm.runtime import RLMRuntime
from app.security.users import can_research


def _evidence(result: dict[str, Any]) -> list[dict[str, Any]]:
    """Verified quotes become evidence items, in the same shape retrieval uses."""
    return [{"chunk_id": d["evidence"]["chunk_id"], "doc_id": d["doc_id"], "title": d.get("title") or "",
             "section": d["evidence"].get("section") or "", "created_date": "",
             "snippet": d["evidence"]["quote"] or "", "flagged": False}
            for d in result["per_document"] if d["flag"]]


def _failed(state: State, reason: str) -> dict[str, Any]:
    output = AgentOutput(agent="research", status="failed", errors=[reason])
    emit("error", node="research", error=reason)
    return {"findings": [*state.get("findings", []), output.model_dump(exclude={"results"})],
            "coverage": "partial" if state.get("evidence") else "failed",
            "errors": [*state.get("errors", []), reason], "research_result": None}


async def research_node(state: State, ctx: GraphContext) -> dict[str, Any]:
    if not can_research(ctx.user):
        return _failed(state, "research is not permitted for this role")
    if ctx.llm is None:
        return _failed(state, "research needs the language model, which is unavailable")
    s = get_settings()
    if ctx.charge_extra is not None and not ctx.charge_extra(s.rate_rlm_extra_cost):
        emit("error", node="research", error="rate limit: not enough allowance for research")
        return {**_failed(state, "rate limited"), "outcome": "rate_limited"}
    rt = RLMRuntime(user=ctx.user, gateway=ctx.gateway, llm=ctx.llm, settings=s,
                    budget=Budget.from_settings(s), cache=FindingCache(s.rlm_cache_dir, s.rlm_cache_enabled))
    result = await run_rlm(state["question"], rt)
    evidence = _evidence(result)
    errors = [*result["errors"], *result["notes"]]
    if result["status"] == "failed" and not errors:
        errors = ["research could not analyse any document"]
    output = AgentOutput(agent="research", status=result["status"],
                         evidence_ids=[] if result["status"] == "failed" else [e["chunk_id"] for e in evidence],
                         errors=errors)
    update: dict[str, Any] = {}
    if result["status"] != "failed":
        update["saved_findings"] = save_findings(state.get("saved_findings") or [], state["question"], result)
    return {
        **update,
        "research_result": result,
        "evidence": [] if result["status"] == "failed" else evidence,
        "findings": [*state.get("findings", []), output.model_dump(exclude={"results"})],
        "coverage": result["status"],
        "errors": [*state.get("errors", []), *errors],
    }
