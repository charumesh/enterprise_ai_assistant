"""Retrieval agent: one focused hybrid search through the tool gateway. No LLM call.

The query rewrite and any explicit filters come from the supervisor's plan, so retrieval
costs no extra tokens. Evidence keeps chunk ids and short snippets only.
"""
from __future__ import annotations

from typing import Any

from app.core.config import get_settings
from app.core.events import emit
from app.graph.memory import pick_saved_docs
from app.graph.state import AgentOutput, GraphContext, State


def build_search_args(plan: dict[str, Any], question: str) -> dict[str, Any]:
    args: dict[str, Any] = {"query": plan.get("search_query") or question,
                            "top_k": get_settings().max_evidence_chunks}
    for key in ("departments", "document_types", "date_from", "date_to"):
        if plan.get(key):
            args[key] = plan[key]
    return args


def to_evidence(items: list[dict[str, Any]], flagged: set[str]) -> list[dict[str, Any]]:
    keep = ("chunk_id", "doc_id", "title", "section", "created_date", "snippet")
    return [{**{k: i.get(k) for k in keep}, "flagged": i.get("chunk_id") in flagged} for i in items]


MAX_REUSED_DOCS = 8


async def reuse_saved_findings(state: State, ctx: GraphContext) -> dict[str, Any]:
    """Follow-up on earlier research. Saved doc_ids are re-checked against what THIS user may see
    now (catalog through the gateway), then fresh evidence is fetched through the gateway."""
    plan = state.get("plan") or {}
    wanted = pick_saved_docs(state.get("saved_findings") or [], plan.get("saved_label"))
    visible = await ctx.gateway.call("list_documents", {}, ctx.user)
    if not visible.ok:
        output = AgentOutput(agent="retrieval", status="failed", errors=[visible.error or "catalog unavailable"])
        return {"evidence": [], "coverage": "failed",
                "findings": [*state.get("findings", []), output.model_dump(exclude={"results"})],
                "errors": [*state.get("errors", []), *output.errors]}
    allowed = {d["doc_id"] for d in (visible.data or {}).get("items", [])}
    keep = [d for d in wanted if d in allowed]
    emit("memory_update", action="reused_saved_findings", documents=len(keep),
         dropped_by_access=len(wanted) - len(keep), label=plan.get("saved_label"))
    evidence: list[dict[str, Any]] = []
    errors: list[str] = []
    for doc_id in keep[:MAX_REUSED_DOCS]:
        r = await ctx.gateway.call("hybrid_search", {"query": plan.get("search_query") or state["question"],
                                                     "doc_id": doc_id, "top_k": 1}, ctx.user)
        if r.ok:
            evidence += to_evidence((r.data or {}).get("items", []), set(r.flagged_ids))
        else:
            errors.append(f"{doc_id}: {r.error}")
    status = "partial" if errors or len(keep) > MAX_REUSED_DOCS else "success"
    output = AgentOutput(agent="retrieval", status=status, results=evidence,
                         evidence_ids=[e["chunk_id"] for e in evidence], errors=errors)
    emit("retrieval", status=status, hits=len(evidence), doc_ids=sorted({e["doc_id"] for e in evidence}),
         source="saved_findings")
    return {"evidence": evidence, "coverage": status,
            "findings": [*state.get("findings", []), output.model_dump(exclude={"results"})],
            "errors": [*state.get("errors", []), *errors]}


async def retrieval_node(state: State, ctx: GraphContext) -> dict[str, Any]:
    if state.get("current_task") == "reuse_findings":
        return await reuse_saved_findings(state, ctx)
    args = build_search_args(state.get("plan") or {}, state["question"])
    result = await ctx.gateway.call("hybrid_search", args, ctx.user)

    if not result.ok:
        output = AgentOutput(agent="retrieval", status="failed", errors=[result.error or result.status])
        evidence: list[dict[str, Any]] = []
    else:
        data = result.data or {}
        evidence = to_evidence(data.get("items", []), set(result.flagged_ids))
        status = "partial" if data.get("status") == "partial" else "success"
        output = AgentOutput(agent="retrieval", status=status, results=evidence,
                             evidence_ids=[e["chunk_id"] for e in evidence],
                             errors=[f"search leg failed: {leg}" for leg in data.get("degraded", [])])

    emit("retrieval", status=output.status, hits=len(evidence),
         doc_ids=sorted({e["doc_id"] for e in evidence}), flagged=len(result.flagged_ids))
    return {
        "evidence": evidence,
        "findings": [*state.get("findings", []), output.model_dump(exclude={"results"})],
        "coverage": output.status,
        "errors": [*state.get("errors", []), *output.errors],
    }
