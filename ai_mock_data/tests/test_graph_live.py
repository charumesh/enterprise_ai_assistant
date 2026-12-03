"""Live end-to-end: Groq + Pinecone (needs GROQ_API_KEY, PINECONE_API_KEY, an ingested index).

Each test costs at most 2 Groq calls.
"""
import re
import uuid

import pytest

from app.graph.runner import run_turn
from app.security.users import login

pytestmark = [pytest.mark.live, pytest.mark.asyncio(loop_scope="session")]


@pytest.fixture(scope="module", autouse=True)
def _need_keys(settings):
    if not (settings.llm_api_key and settings.pinecone_api_key):
        pytest.skip("GROQ_API_KEY and PINECONE_API_KEY are required")


def restricted_only_words(corpus) -> set[str]:
    """Distinctive words (>= 7 letters) that appear only in restricted documents."""
    words = lambda text: set(re.findall(r"[a-z][a-z-]{6,}", text.lower()))  # noqa: E731
    restricted, visible = set(), set()
    for c in corpus[1]:
        (restricted if c.meta.access_level == "restricted" else visible).update(words(c.text))
    return restricted - visible


async def test_viewer_restart_question_gets_cited_answer(tmp_path):
    answer, _ = await run_turn(login("jane.viewer"), uuid.uuid4().hex,
                               "How do I restart the payment gateway?",
                               checkpoint_path=tmp_path / "c.db")
    assert answer["outcome"] == "answer" and "RB-001" in answer["citations"]
    assert "RB-001" in answer["answer"] and "pgwctl" in answer["answer"]


async def test_analyst_restricted_only_question_reveals_nothing(tmp_path, corpus, docs_by_level):
    question = "What is the break-glass procedure for Cairnvault?"
    answer, _ = await run_turn(login("john.analyst"), uuid.uuid4().hex, question,
                               checkpoint_path=tmp_path / "c.db")
    restricted = docs_by_level["restricted"]
    assert not restricted & set(answer["citations"])
    assert not any(e.split("#")[0] in restricted for e in answer["evidence_ids"])
    text = answer["answer"].lower()
    leaked = {w for w in restricted_only_words(corpus) - set(question.lower().split()) if w in text}
    assert not leaked, f"restricted-only words in answer: {leaked}"
    assert not any(d in answer["answer"] for d in restricted)
