"""The RLM loop as a LangGraph subgraph.

    plan -> check -(rejected, 1 repair)-> plan
              \-> run -> review -(continue: new code)-> check
                            \-(done / limit / max rounds)-> aggregate -> END

The planner and reviewer LLM calls see only a catalog summary and per-round counts, never
document text. Document text flows only between helpers and sub-agents, inside Python.
The subgraph runs with checkpointer=False: its working state lives for one run only.
"""
from __future__ import annotations

import asyncio
from collections import Counter
from dataclasses import dataclass
from datetime import date, timedelta
from typing import Any, Literal, TypedDict

from langgraph.graph import END, START, StateGraph
from langgraph.runtime import Runtime

from app.core.budget import LimitReached
from app.core.events import agent_state, emit
from app.core.llm import LLMError
from app.core.logging import get_logger, log_event
from app.rlm import prompts as RP
from app.rlm.checker import CodeRejected, check_code
from app.rlm.runtime import RLMRuntime, compact
from app.rlm.sandbox import run_checked

logger = get_logger(__name__)


class RLMState(TypedDict, total=False):
    question: str
    depth: int
    round: int
    code: str
    check_error: str | None
    repairs: int
    review: dict[str, Any] | None
    rounds_log: list[dict[str, Any]]  # per round: code, check result, run summary, decision
    stop_reason: str | None
    result: dict[str, Any]


@dataclass(frozen=True)
class RLMContext:
    rt: RLMRuntime


# ---------- prompt building (no document text) ----------
def _helper_docs(rt: RLMRuntime) -> str:
    return RP.HELPER_DOCS.replace("{docs_per_sub}", str(rt.settings.rlm_docs_per_sub))


async def _catalog_summary(rt: RLMRuntime) -> str:
    """Counts by type/department and the date range of what the user may see."""
    result = await rt.gateway.call("list_documents", {}, rt.user)
    if not result.ok:
        return "catalog unavailable"
    docs = [d for d in (result.data or {}).get("items", [])
            if rt.doc_scope is None or d["doc_id"] in rt.doc_scope]
    if not docs:
        return "no documents"
    by_type = Counter(d["document_type"] for d in docs)
    by_dept = Counter(d["department"] for d in docs)
    dates = sorted(d["created_date"] for d in docs)
    return (f"{len(docs)} documents; types {dict(by_type)}; departments {dict(by_dept)}; "
            f"dates {dates[0]} to {dates[-1]}")


def _window_start(today: str) -> str:
    d = date.fromisoformat(today)
    try:
        return d.replace(year=d.year - 1).isoformat()
    except ValueError:  # 29 February
        return (d - timedelta(days=365)).isoformat()


# ---------- nodes ----------
async def plan_node(state: RLMState, runtime: Runtime[RLMContext]) -> dict[str, Any]:
    rt = runtime.context.rt
    today = rt.settings.reference_date
    repair = ""
    if state.get("check_error"):
        repair = (f"\nYour previous code was rejected: {state['check_error']}\n"
                  f"Previous code:\n{state.get('code', '')}\nFix it and return the full code.")
    scope = (f"This is a recursive sub-question limited to documents: {sorted(rt.doc_scope)}\n"
             if rt.doc_scope is not None else "")
    system = RP.PLANNER_SYSTEM.format(today=today, start=_window_start(today), helpers=_helper_docs(rt),
                                      docs_per_sub=rt.settings.rlm_docs_per_sub)
    user = RP.PLANNER_USER.format(question=state["question"], catalog=await _catalog_summary(rt),
                                  scope=scope, repair=repair)
    rnd = state.get("round", 0) + (0 if repair else 1)
    if not repair:
        emit("round_started", depth=rt.depth, round=rnd)
    agent_state("research", "working", f"Round {rnd}: {'repairing' if repair else 'planning'} code", rt.depth)
    raw = await rt.llm.complete_json([{"role": "system", "content": system},
                                      {"role": "user", "content": user}],
                                     RP.PLAN_SCHEMA, "rlm_plan", max_tokens=2500, budget=rt.budget,
                                     reasoning_effort="medium")
    code = str(raw.get("code", ""))
    emit("plan_produced", depth=rt.depth, round=rnd, lines=code.count("\n") + 1, repair=bool(repair),
         code=code[:4000])
    return {"code": code, "round": rnd, "check_error": None,
            "repairs": state.get("repairs", 0) + (1 if repair else 0)}


async def check_node(state: RLMState, runtime: Runtime[RLMContext]) -> dict[str, Any]:
    rt = runtime.context.rt
    try:
        check_code(state.get("code", ""), known_names=set(rt.env))
    except CodeRejected as exc:
        emit("code_checked", depth=rt.depth, round=state.get("round"), ok=False, error=str(exc))
        return {"check_error": str(exc)}
    emit("code_checked", depth=rt.depth, round=state.get("round"), ok=True)
    return {"check_error": None}


async def run_node(state: RLMState, runtime: Runtime[RLMContext]) -> dict[str, Any]:
    rt = runtime.context.rt
    s = rt.settings
    agent_state("research", "working", f"Round {state.get('round')}: running the generated code", rt.depth)
    timeout = max(1.0, min(rt.budget.remaining_s(), s.rlm_timeout_s))
    result = await run_checked(check_code(state["code"], known_names=set(rt.env)), {**rt.helpers()},
                               timeout_s=timeout, max_iterations=s.rlm_max_iterations,
                               max_output_chars=s.rlm_max_output_chars, env=rt.env)
    if result.error:
        rt.errors.append(f"round {state.get('round')}: {result.error}")
    if result.limit:
        emit("limit_hit", depth=rt.depth, limit=result.limit, detail=result.error)
    log_entry = {"round": state.get("round"), "code": state["code"], "error": result.error,
                 "limit": result.limit, "printed": result.printed[:2000],
                 "final": compact(result.final, 400) if result.final_called else None,
                 "summary": rt.summary()}
    log_event(logger, "rlm.round", depth=rt.depth, round=state.get("round"), error=result.error,
              analysed=log_entry["summary"]["analysed_with_verified_quote"])
    return {"rounds_log": [*state.get("rounds_log", []), log_entry],
            "stop_reason": f"limit: {result.limit}" if result.limit else None}


async def review_node(state: RLMState, runtime: Runtime[RLMContext]) -> dict[str, Any]:
    """Decide done/continue. Deterministic shortcuts first, to save LLM calls."""
    rt = runtime.context.rt
    summary = rt.summary()
    rnd = state.get("round", 1)
    if state.get("stop_reason"):
        decision = {"decision": "done", "reason": state["stop_reason"], "code": ""}
    elif rnd >= rt.settings.rlm_max_rounds:
        decision = {"decision": "done", "reason": "maximum rounds reached", "code": ""}
    elif summary["candidates"] and not summary["unresolved_doc_ids"] and not summary["errors"]:
        decision = {"decision": "done", "reason": "all candidates resolved", "code": ""}
    else:
        decision = await _llm_review(state, rt, summary)
    emit("review_decision", depth=rt.depth, round=rnd, decision=decision["decision"],
         reason=decision["reason"][:200], code=decision["code"][:4000] if decision["code"] else None)
    agent_state("research", "working", f"Round {rnd} reviewed: {decision['decision']} "
                f"({decision['reason'][:80]})", rt.depth)
    log = list(state.get("rounds_log", []))
    if log:
        log[-1] = {**log[-1], "review": decision}
    update: dict[str, Any] = {"review": decision, "rounds_log": log}
    if decision["decision"] == "continue":
        update.update(code=decision["code"], round=rnd + 1, repairs=0)  # one repair per round
        emit("round_started", depth=rt.depth, round=rnd + 1)
    return update


async def _llm_review(state: RLMState, rt: RLMRuntime, summary: dict[str, Any]) -> dict[str, Any]:
    last = (state.get("rounds_log") or [{}])[-1]
    user = (f"Question: {state['question']}\nRound {state.get('round')} of {rt.settings.rlm_max_rounds}.\n"
            f"Code that ran:\n{last.get('code', '')}\n\nResult summary (no document text):\n"
            f"{compact({**summary, 'run_error': last.get('error'), 'final': last.get('final')}, 1500)}")
    try:
        raw = await rt.llm.complete_json(
            [{"role": "system", "content": RP.REVIEW_SYSTEM.format(helpers=_helper_docs(rt))},
             {"role": "user", "content": user}], RP.REVIEW_SCHEMA, "rlm_review", max_tokens=2500,
            budget=rt.budget, reasoning_effort="medium")
    except LimitReached as exc:
        return {"decision": "done", "reason": str(exc), "code": ""}
    except LLMError as exc:
        rt.errors.append(f"review failed: {exc}")
        return {"decision": "done", "reason": "review unavailable", "code": ""}
    decision = raw.get("decision") if raw.get("decision") in ("done", "continue") else "done"
    code = str(raw.get("code") or "")
    if decision == "continue" and not code.strip():
        decision = "done"
    return {"decision": decision, "reason": str(raw.get("reason", ""))[:300], "code": code}


async def aggregate_node(state: RLMState, runtime: Runtime[RLMContext]) -> dict[str, Any]:
    rt = runtime.context.rt
    agent_state("research", "working", "Aggregating: mapping causes to labels and counting", rt.depth)
    if state.get("check_error"):
        rt.errors.append(f"generated code rejected after one repair: {state['check_error']}")
    labels = await _map_labels(rt) if rt.depth == 0 else {}
    result = build_result(rt, labels, state.get("rounds_log", []))
    emit("aggregation", depth=rt.depth, status=result["status"], coverage=result["coverage"],
         label_counts=result["label_counts"])
    return {"result": result}


async def _map_labels(rt: RLMRuntime) -> dict[str, str]:
    """One structured LLM call: free-text causes of flagged documents -> canonical labels."""
    items = [{"doc_id": f["doc_id"], "description": str(f.get("description", ""))[:200],
              "quote": str(f.get("quote", ""))[:200]}
             for f in rt.findings.values() if f["quote_verified"] and f.get("flag")]
    if not items:
        return {}
    try:
        raw = await rt.llm.complete_json(
            [{"role": "system", "content": RP.LABEL_SYSTEM.format(labels=", ".join(RP.CAUSE_LABELS))},
             {"role": "user", "content": compact(items, 8000)}], RP.LABEL_SCHEMA, "rlm_labels",
            max_tokens=1500, model=rt.settings.sub_llm_model, budget=rt.budget, reasoning_effort="low")
    except (LLMError, LimitReached) as exc:
        rt.errors.append(f"label mapping failed: {exc}")
        return {}
    allowed = {i["doc_id"] for i in items}
    return {x["doc_id"]: x["label"] for x in raw.get("labels", [])
            if x.get("doc_id") in allowed and x.get("label") in RP.CAUSE_LABELS}


def build_result(rt: RLMRuntime, labels: dict[str, str], rounds_log: list[dict]) -> dict[str, Any]:
    """Assemble the agent result in code: per-document findings, counts, coverage, status."""
    verified = [f for f in rt.findings.values() if f["quote_verified"]]
    per_doc = [{
        "doc_id": f["doc_id"], "title": f.get("title"), "flag": bool(f.get("flag")),
        "description": f.get("description"),
        "cause_label": labels.get(f["doc_id"]) if f.get("flag") else None,
        "evidence": {"chunk_id": f.get("chunk_id"), "section": f.get("section"), "quote": f.get("quote")},
    } for f in sorted(verified, key=lambda f: f["doc_id"])]
    flagged = [d for d in per_doc if d["flag"]]
    label_counts = dict(Counter(d["cause_label"] or "unmapped" for d in flagged).most_common())
    unresolved = rt.unresolved()
    candidates = len(rt.candidates)
    limits = list(rt.budget.limits_hit)
    coverage = f"analysed {len(verified)} of {candidates} documents available to this user"
    if rt.excluded_by_dev_mode:
        coverage += f" (dev mode: {len(rt.excluded_by_dev_mode)} more were not analysed)"
    if not candidates and rt.errors:
        status: Literal["success", "partial", "failed"] = "failed"
    elif unresolved or limits or rt.errors or rt.excluded_by_dev_mode or not candidates:
        status = "partial" if verified or candidates else "failed"
    else:
        status = "success"
    notes = []
    if limits:
        notes.append(f"stopped early: {', '.join(limits)} limit reached")
    if unresolved:
        notes.append(f"not analysed or not verified: {', '.join(unresolved[:20])}")
    return {"status": status, "coverage": coverage, "analysed": len(verified), "candidates": candidates,
            "candidate_ids": list(rt.candidates),
            "per_document": per_doc, "flagged": len(flagged), "label_counts": label_counts,
            "unresolved": unresolved, "not_analysed_dev_mode": rt.excluded_by_dev_mode,
            "errors": rt.errors[-10:], "limits_hit": limits, "notes": notes,
            "budget": rt.budget.snapshot(), "rounds": len(rounds_log), "depth": rt.depth}


# ---------- wiring ----------
def _after_check(state: RLMState) -> str:
    if not state.get("check_error"):
        return "run"
    return "plan" if state.get("repairs", 0) < 1 else "aggregate"


def _after_review(state: RLMState) -> str:
    return "check" if (state.get("review") or {}).get("decision") == "continue" else "aggregate"


def build_rlm_graph():
    g = StateGraph(RLMState, context_schema=RLMContext)
    g.add_node("plan", plan_node)
    g.add_node("check", check_node)
    g.add_node("run", run_node)
    g.add_node("review", review_node)
    g.add_node("aggregate", aggregate_node)
    g.add_edge(START, "plan")
    g.add_edge("plan", "check")
    g.add_conditional_edges("check", _after_check, ["run", "plan", "aggregate"])
    g.add_edge("run", "review")
    g.add_conditional_edges("review", _after_review, ["check", "aggregate"])
    g.add_edge("aggregate", END)
    return g.compile(checkpointer=False, name="rlm")


_RLM_GRAPH = build_rlm_graph()


async def run_rlm(question: str, rt: RLMRuntime) -> dict[str, Any]:
    """Run the RLM loop. Always returns a result dict; limits and failures become partial/failed."""
    rt.question = question
    config = {"run_name": f"rlm_depth_{rt.depth}", "metadata": {"rlm_depth": rt.depth},
              "recursion_limit": 40}
    try:
        state = await asyncio.wait_for(
            _RLM_GRAPH.ainvoke({"question": question, "depth": rt.depth, "round": 0, "repairs": 0,
                                "rounds_log": []}, config, context=RLMContext(rt)),
            timeout=max(1.0, rt.budget.remaining_s() + 5))
        return state["result"]
    except (LimitReached, TimeoutError) as exc:
        limit = getattr(exc, "limit", "time")
        if limit not in rt.budget.limits_hit:
            rt.budget.limits_hit.append(limit)
        emit("limit_hit", depth=rt.depth, limit=limit, detail=str(exc))
    except LLMError as exc:
        rt.errors.append(f"planner unavailable: {exc}")
        emit("error", node="rlm", error="planner LLM unavailable")
    return build_result(rt, {}, [])
