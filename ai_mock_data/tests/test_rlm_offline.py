"""Offline RLM runs: scripted planner/reviewer/sub-agent, fake gateway backends."""
import dataclasses
import json
import re
import uuid

import pytest

from app.core.budget import Budget
from app.core.config import get_settings
from app.graph.runner import run_turn
from app.rlm.cache import FindingCache
from app.rlm.graph import run_rlm
from app.rlm.runtime import RLMRuntime
from app.security.users import login
from tests.fakes import FakeLLM, ScriptedLLM, doc, fake_gateway, item, plan

ANALYST, ADMIN, VIEWER = login("john.analyst"), login("ada.admin"), login("jane.viewer")

TEXT = {
    "INC-101": "Card payments failed for two hours because the TLS certificate on the edge proxy expired.",
    "INC-102": "The database connection pool was exhausted, so payment authorisations timed out.",
    "INC-103": "Statements were late. Customers could pay normally; no payment outage occurred.",
    "INC-104": "A partner bank's API was down, so outbound transfers failed for 40 minutes.",
}
DOCS = [doc("INC-101"), doc("INC-102"), doc("INC-103"), doc("INC-104", level="restricted")]

PLAN = """docs = list_documents(departments=['payments'], document_types=['incident'])
chunks = []
for d in docs:
    chunks.extend(search('cause of outage', doc_id=d['doc_id'], top_k=2))
found = []
for i in range(0, len(chunks), 2):
    found.extend(ask_sub('flag = payment outage; description = cause', chunks[i:i + 2]))
final({'n': len(found)})"""

RETRY = """chunks = search('root cause', doc_id='INC-103', top_k=2)
found = ask_sub('flag = payment outage; description = cause', chunks)
final({'retry': len(found)})"""


def search_fn(args):
    ids = [args.doc_id] if args.doc_id else [d["doc_id"] for d in DOCS]
    return [item(f"{i}#00-0", level=next(d["access_level"] for d in DOCS if d["doc_id"] == i),
                 snippet=TEXT[i]) for i in ids]


def sub_agent(bad_first: set[str] | None = None):
    """Quotes copied from the text; docs in bad_first get a made-up quote the first time."""
    seen: set[str] = set()

    def reply(messages):
        content = messages[-1]["content"]
        findings = []
        for doc_id in re.findall(r'<doc doc_id="([^"]+)"', content):
            fake = doc_id in (bad_first or set()) and doc_id not in seen
            seen.add(doc_id)
            findings.append({"doc_id": doc_id, "chunk_id": f"{doc_id}#00-0",
                             "quote": "an invented sentence that is not in the text" if fake else TEXT[doc_id][:60],
                             "flag": doc_id != "INC-103", "description": TEXT[doc_id][:50]})
        return {"findings": findings}
    return reply


def labels(messages):
    items = json.loads(messages[-1]["content"].split("...(truncated)")[0])
    table = {"INC-101": "certificate_expiry", "INC-102": "resource_exhaustion", "INC-104": "third_party_dependency"}
    return {"labels": [{"doc_id": i["doc_id"], "label": table.get(i["doc_id"], "other")} for i in items]}


def make_rt(llm, user=ANALYST, tmp_path=None, **overrides):
    s = dataclasses.replace(get_settings(), rlm_cache_enabled=tmp_path is not None, rlm_docs_per_sub=2,
                            **overrides)
    gw, calls = fake_gateway(docs=DOCS, search_fn=search_fn)
    cache = FindingCache(tmp_path or get_settings().rlm_cache_dir, s.rlm_cache_enabled)
    return RLMRuntime(user, gw, llm, s, Budget.from_settings(s), cache), calls


async def test_full_loop_verifies_quotes_and_counts_in_code():
    llm = ScriptedLLM({"rlm_plan": [{"code": PLAN}], "rlm_sub": sub_agent(), "rlm_labels": labels})
    rt, _ = make_rt(llm)
    result = await run_rlm("What caused payment outages?", rt)
    assert result["status"] == "success" and result["candidates"] == 3  # analyst: INC-104 is restricted
    assert result["coverage"] == "analysed 3 of 3 documents available to this user"
    assert result["label_counts"] == {"certificate_expiry": 1, "resource_exhaustion": 1}
    assert all(d["evidence"]["quote"] in TEXT[d["doc_id"]] for d in result["per_document"])
    assert "rlm_review" not in llm.calls  # all resolved: review needed no LLM call


async def test_analyst_never_sees_restricted_admin_does():
    for user, expected in ((ANALYST, False), (ADMIN, True)):
        llm = ScriptedLLM({"rlm_plan": [{"code": PLAN}], "rlm_sub": sub_agent(), "rlm_labels": labels})
        rt, _ = make_rt(llm, user=user)
        result = await run_rlm("q", rt)
        assert ("INC-104" in {d["doc_id"] for d in result["per_document"]}) is expected
        assert ("INC-104" in rt.chunks.get("INC-104#00-0", {}).get("doc_id", "")) is expected


async def test_planner_never_sees_document_text():
    llm = ScriptedLLM({"rlm_plan": [{"code": PLAN}], "rlm_sub": sub_agent({"INC-103"}),
                       "rlm_review": [{"decision": "done", "reason": "ok", "code": ""}], "rlm_labels": labels})
    rt, _ = make_rt(llm)
    await run_rlm("q", rt)
    planner_prompts = [p for name, p in zip(llm.calls, llm.prompts) if name in ("rlm_plan", "rlm_review")]
    assert planner_prompts and not any(text[:40] in p for p in planner_prompts for text in TEXT.values())


async def test_unverified_quote_leads_to_adapted_second_round():
    llm = ScriptedLLM({"rlm_plan": [{"code": PLAN}], "rlm_sub": sub_agent({"INC-103"}),
                       "rlm_review": [{"decision": "continue", "reason": "INC-103 unverified", "code": RETRY}],
                       "rlm_labels": labels})
    rt, _ = make_rt(llm)
    result = await run_rlm("q", rt)
    assert result["rounds"] == 2 and result["status"] == "success" and result["unresolved"] == []


async def test_rejected_code_gets_one_repair():
    llm = ScriptedLLM({"rlm_plan": [{"code": "import os\n" + PLAN}, {"code": PLAN}],
                       "rlm_sub": sub_agent(), "rlm_labels": labels})
    rt, _ = make_rt(llm)
    result = await run_rlm("q", rt)
    assert llm.calls.count("rlm_plan") == 2 and result["status"] == "success"
    assert "imports are not allowed" in llm.prompts[1]


async def test_tiny_budget_returns_partial_with_clear_message():
    llm = ScriptedLLM({"rlm_plan": [{"code": PLAN}], "rlm_sub": sub_agent(), "rlm_labels": labels})
    rt, _ = make_rt(llm, rlm_max_sub_calls=1)
    result = await run_rlm("q", rt)
    assert result["status"] == "partial" and result["limits_hit"] == ["sub_calls"]
    assert result["coverage"] == "analysed 2 of 3 documents available to this user"
    assert any("sub_calls limit reached" in n for n in result["notes"])
    assert any("not analysed" in n and "INC-103" in n for n in result["notes"])


async def test_recursive_call_runs_at_depth_one_with_shared_budget():
    parent = "r = rlm_query('What caused INC-101?', ['INC-101', 'INC-104'])\nfinal(r['status'])"
    child = ("chunks = search('cause', doc_id='INC-101', top_k=1)\n"
             "found = ask_sub('flag = payment outage; description = cause', chunks)\nfinal(len(found))")
    llm = ScriptedLLM({"rlm_plan": [{"code": parent}, {"code": child}], "rlm_sub": sub_agent(),
                       "rlm_review": [{"decision": "done", "reason": "ok", "code": ""}], "rlm_labels": labels})
    rt, _ = make_rt(llm)  # analyst: INC-104 must be dropped from the child's scope
    result = await run_rlm("q", rt)
    assert [d["doc_id"] for d in result["per_document"]] == ["INC-101"]
    assert rt.findings["INC-101"]["depth"] == 1 and rt.budget.sub_calls == 1


async def test_recursion_depth_limit():
    code = "r = rlm_query('sub', ['INC-101'])\nfinal(r)"
    llm = ScriptedLLM({"rlm_plan": [{"code": code}], "rlm_review": [{"decision": "done", "reason": "x", "code": ""}]})
    rt, _ = make_rt(llm, rlm_max_depth=0)
    rt.budget.max_depth = 0
    result = await run_rlm("q", rt)
    assert any("maximum recursion depth" in e for e in result["errors"])


async def test_sub_agent_cache_is_content_keyed(tmp_path):
    for expected_llm_subs in (2, 0):  # second identical run: all from cache
        llm = ScriptedLLM({"rlm_plan": [{"code": PLAN}], "rlm_sub": sub_agent(), "rlm_labels": labels})
        rt, _ = make_rt(llm, tmp_path=tmp_path)
        await run_rlm("q", rt)
        assert llm.calls.count("rlm_sub") == expected_llm_subs


@pytest.mark.parametrize("quote,ok", [
    ("Handshake failure reason captured.", True),
    ("the TLS  certificate on the EDGE proxy expired", True),  # spacing and case ignored
    ("Card payments failed ... the TLS certificate on the edge proxy expired.", True),  # verbatim fragments
    ("Handshake failure reason captured. Replacement credential issued.", False),  # stitched lines
    ("the edge proxy expired ... Card payments failed", False),  # fragments out of order
    ("certificate", False),  # too short to be evidence
])
def test_quote_verification(quote, ok):
    from app.rlm.runtime import quote_in_text
    text = ("Card payments failed for two hours because the TLS certificate on the edge proxy expired.\n"
            "- 06:29 Handshake failure reason captured.\n- 06:55 Replacement credential issued.")
    assert quote_in_text(quote, text) is ok


async def test_helpers_reject_identity_arguments():
    rt, _ = make_rt(ScriptedLLM({}))
    with pytest.raises(TypeError):
        await rt.list_documents(role="admin")
    with pytest.raises(TypeError):
        await rt.search("x", user="u-admin-01")


async def test_viewer_is_denied_before_any_rlm_code(tmp_path):
    llm = ScriptedLLM({"route": [plan("broad")], "rlm_plan": [{"code": PLAN}]})
    gw, calls = fake_gateway(docs=DOCS, search_fn=search_fn)
    answer, _ = await run_turn(VIEWER, uuid.uuid4().hex, "What are the recurring causes across last "
                               "year's payment outages?", llm=llm, gateway=gw, checkpoint_path=tmp_path / "c.db")
    assert answer["outcome"] == "restricted" and llm.calls == ["route"] and calls == []


async def test_broad_question_as_analyst_runs_rlm_end_to_end(tmp_path):
    llm = ScriptedLLM({"route": [plan("broad")], "rlm_plan": [{"code": PLAN}], "rlm_sub": sub_agent(),
                       "rlm_labels": labels}, answer="Two causes [INC-101] [INC-102].")
    gw, _ = fake_gateway(docs=DOCS, search_fn=search_fn)
    answer, events = await run_turn(ANALYST, uuid.uuid4().hex, "Recurring causes of payment outages?",
                                    llm=llm, gateway=gw, checkpoint_path=tmp_path / "c.db")
    assert answer["research"]["status"] == "success" and answer["citations"] == ["INC-101", "INC-102"]
    types = {e.type for e in events}
    assert {"round_started", "plan_produced", "code_checked", "sub_agent_started", "aggregation"} <= types
    assert "analysed 3 of 3" in llm.prompts[-1]  # response prompt got the coverage sentence


async def test_research_with_llm_down_is_failed_not_empty(tmp_path):
    gw, _ = fake_gateway(docs=DOCS, search_fn=search_fn)
    answer, _ = await run_turn(ANALYST, uuid.uuid4().hex, "Recurring causes across all incidents?",
                               llm=FakeLLM(fail=True), gateway=gw, checkpoint_path=tmp_path / "c.db")
    assert answer["coverage"] == "failed" and "couldn't complete" in answer["answer"]
