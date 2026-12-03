"""Eval-based tests. Skipped unless EVAL_DIR points at the eval folder (kept outside the repo).

Only this file reads eval data. Question texts are not printed, only ids and outcomes.
"""
import json

import pytest

from app.retrieval.catalog import list_documents
from app.retrieval.hybrid_search import hybrid_search
from app.retrieval.models import SearchFilters
from app.security.access import User
from tests.conftest import EVAL_ROLE

pytestmark = pytest.mark.eval

PAYMENT_INCIDENTS_12M = SearchFilters(departments=("payments",), document_types=("incident",),
                                      date_from="2025-12-01", date_to="2026-12-01")


@pytest.mark.parametrize("eval_role", ["Administrator", "Analyst"])
async def test_catalog_counts_match_answer_key(eval_role, load_eval, catalog_db):
    expected = load_eval("answer_key.json")["results_by_role"][eval_role]
    docs = await list_documents(PAYMENT_INCIDENTS_12M, User("t", EVAL_ROLE[eval_role]), catalog_db)
    assert len(docs) == expected["candidate_count"]
    assert {d.doc_id for d in docs} == set(expected["candidate_ids"])


@pytest.mark.live
@pytest.mark.asyncio(loop_scope="session")
async def test_eval_question_search(load_eval, store, settings):
    """Forbidden docs are a hard failure. Recall of expected docs is reported, not asserted."""
    questions = [q for q in load_eval("test_questions.json")
                 if q["expected_route"] == "retrieval" and q["expected_doc_ids"]]
    report, leaks = [], []
    for q in questions:
        res = await hybrid_search(q["question"], User("t", EVAL_ROLE[q["user_role"]]), top_k=8,
                                  store=store)
        got = [h.doc_id for h in res.hits]
        ranks = {d: (got.index(d) + 1 if d in got else None) for d in q["expected_doc_ids"]}
        leaks += [(q["id"], d) for d in got if d in q["forbidden_doc_ids"]]
        report.append({"id": q["id"], "role": q["user_role"], "expected_ranks": ranks,
                       "hit": any(ranks.values())})
    path = settings.catalog_path.parent / "eval_search_report.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2))
    hits = sum(r["hit"] for r in report)
    print(f"\nretrieval questions: {len(report)}, expected doc in top 8: {hits}")
    for r in report:
        print(f"  {'HIT ' if r['hit'] else 'MISS'} {r['id']:<8} {r['role']:<13} {r['expected_ranks']}")
    assert not leaks, f"forbidden documents returned: {leaks}"
