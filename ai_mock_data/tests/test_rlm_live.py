"""Live RLM checks against the real catalog and Pinecone.

The access test needs no LLM. The full research runs (Groq) are opt-in because each costs
~40k tokens and several minutes on the free tier: set RUN_RLM_LIVE=1.
"""
import os
import uuid

import pytest

from app.core.budget import Budget
from app.core.config import get_settings
from app.rlm.cache import FindingCache
from app.rlm.runtime import RLMRuntime
from app.security.users import login
from app.tools.gateway import gateway

pytestmark = [pytest.mark.live, pytest.mark.asyncio(loop_scope="session")]
WINDOW = {"departments": ["payments"], "document_types": ["incident"],
          "date_from": "2025-12-01", "date_to": "2026-12-01"}


def runtime(username: str) -> RLMRuntime:
    s = get_settings()
    return RLMRuntime(login(username), gateway, llm=None, settings=s, budget=Budget.from_settings(s),
                      cache=FindingCache(s.rlm_cache_dir, False))


async def test_helpers_respect_access_analyst_vs_admin(store, docs_by_level):
    restricted = docs_by_level["restricted"]
    analyst, admin = runtime("john.analyst"), runtime("ada.admin")
    analyst_ids = {d["doc_id"] for d in await analyst.list_documents(**WINDOW)}
    admin_ids = {d["doc_id"] for d in await admin.list_documents(**WINDOW)}
    hidden = admin_ids & restricted
    assert hidden, "admin should see the restricted payments incident"
    assert not analyst_ids & restricted and admin_ids - analyst_ids == hidden
    doc_id = sorted(hidden)[0]
    assert await analyst.search("cause", doc_id=doc_id) == []
    assert {c["doc_id"] for c in await admin.search("cause", doc_id=doc_id)} == {doc_id}


@pytest.mark.skipif(os.getenv("RUN_RLM_LIVE") != "1", reason="set RUN_RLM_LIVE=1 (uses ~40k Groq tokens)")
async def test_research_question_end_to_end(tmp_path):
    from app.graph.runner import run_turn

    answer, events = await run_turn(login("john.analyst"), uuid.uuid4().hex,
                                    "What are the recurring causes across last year's payment outages?",
                                    checkpoint_path=tmp_path / "c.db")
    assert answer["research"] and answer["research"]["status"] in ("success", "partial")
    assert "analysed" in answer["research"]["coverage"]
