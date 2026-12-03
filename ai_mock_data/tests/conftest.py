"""Shared fixtures. Only tests may read EVAL_DIR; application code never does."""
from __future__ import annotations

import json
import os
from collections import Counter
from pathlib import Path

import pytest
import pytest_asyncio

# Tests do not send LangSmith traces unless asked (TEST_TRACING=1). Must run before .env is loaded,
# because load_dotenv does not override variables that are already set.
if os.getenv("TEST_TRACING") != "1":
    os.environ["LANGSMITH_TRACING"] = "false"
os.environ["AUDIT_PATH"] = "storage/test_audit.jsonl"  # keep test calls out of the real audit log
os.environ.setdefault("AUTH_SECRET", "test-secret-not-for-production-0123456789")

from app.core.config import get_settings  # noqa: E402
from app.retrieval.catalog import sync_catalog  # noqa: E402
from app.retrieval.chunking import load_corpus  # noqa: E402

# Eval files use display names; map them to our role ids.
EVAL_ROLE = {"Viewer": "viewer", "Analyst": "analyst", "Administrator": "admin"}


@pytest.fixture(scope="session")
def settings():
    return get_settings()


@pytest.fixture(scope="session")
def corpus(settings):
    return load_corpus(settings.docs_dir, settings.chunk_max_words, settings.chunk_overlap_words)


@pytest.fixture(scope="session")
def catalog_db(corpus, tmp_path_factory) -> Path:
    metas, chunks = corpus
    db = tmp_path_factory.mktemp("catalog") / "catalog.db"
    sync_catalog(db, metas, Counter(c.doc_id for c in chunks))
    return db


@pytest.fixture(scope="session")
def docs_by_level(corpus) -> dict[str, set[str]]:
    out: dict[str, set[str]] = {}
    for m in corpus[0]:
        out.setdefault(m.access_level, set()).add(m.doc_id)
    return out


@pytest_asyncio.fixture(scope="session", loop_scope="session")
async def store(settings):
    if not settings.pinecone_api_key:
        pytest.skip("PINECONE_API_KEY not set")
    from app.retrieval.pinecone_store import PineconeStore
    async with PineconeStore(settings) as s:
        yield s


@pytest.fixture(scope="session")
def eval_dir() -> Path:
    path = os.getenv("EVAL_DIR")
    if not path or not Path(path).is_dir():
        pytest.skip("EVAL_DIR not set (eval folder is kept outside the repo)")
    return Path(path)


@pytest.fixture(scope="session")
def load_eval(eval_dir):
    def _load(name: str):
        return json.loads((eval_dir / name).read_text(encoding="utf-8"))
    return _load
