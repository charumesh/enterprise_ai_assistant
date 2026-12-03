"""Live: needs PINECONE_API_KEY and an ingested index (python -m scripts.ingest)."""
import asyncio

import pytest

from app.retrieval.hybrid_search import hybrid_search
from app.retrieval.models import SearchFilters
from app.security.access import User

pytestmark = [pytest.mark.live, pytest.mark.asyncio(loop_scope="session")]


def first_chunk_text(corpus, doc_id):
    return next(c.text for c in corpus[1] if c.doc_id == doc_id)[:900]


async def test_viewer_and_analyst_never_get_hidden_docs(store, corpus, docs_by_level):
    """Use the hidden document's own text as the query: the strongest leak attempt."""
    hidden = sorted(docs_by_level["confidential"] | docs_by_level["restricted"])
    for doc_id in hidden:
        query = first_chunk_text(corpus, doc_id)
        viewer = await hybrid_search(query, User("v", "viewer"), top_k=10, store=store)
        assert {h.access_level for h in viewer.hits} <= {"public", "internal"}, doc_id
        analyst = await hybrid_search(query, User("a", "analyst"), top_k=10, store=store)
        assert "restricted" not in {h.access_level for h in analyst.hits}, doc_id


async def test_admin_can_find_restricted(store, corpus, docs_by_level):
    doc_id = sorted(docs_by_level["restricted"])[0]
    res = await hybrid_search(first_chunk_text(corpus, doc_id), User("x", "admin"), top_k=5, store=store)
    assert doc_id in {h.doc_id for h in res.hits}


async def test_caller_filters_cannot_widen(store, docs_by_level):
    restricted_doc = sorted(docs_by_level["restricted"])[0]
    for f, doc_id in [(SearchFilters(access_levels=("restricted", "confidential")), None),
                      (None, restricted_doc)]:
        res = await hybrid_search("incident", User("v", "viewer"), f, doc_id=doc_id, store=store)
        assert res.hits == []


async def test_exact_keyword_lookup(store):
    res = await hybrid_search("empty trading name", User("v", "viewer"), top_k=3, store=store)
    assert res.hits[0].doc_id == "INC-005" and res.hits[0].bm25_rank is not None


async def test_paraphrased_lookup(store):
    res = await hybrid_search("merchants got their daily reconciliation files hours late",
                              User("v", "viewer"), top_k=3, store=store)
    assert res.hits[0].doc_id == "INC-005"


async def test_metadata_filters_applied(store):
    f = SearchFilters(departments=("payments",), document_types=("incident",),
                      date_from="2025-12-01", date_to="2026-12-01")
    res = await hybrid_search("outage", User("x", "admin"), f, top_k=20, store=store)
    assert res.hits
    assert all(h.department == "payments" and h.document_type == "incident"
               and "2025-12-01" <= h.created_date <= "2026-12-01" for h in res.hits)


async def test_doc_id_scopes_search(store):
    res = await hybrid_search("cause", User("v", "viewer"), doc_id="INC-005", store=store)
    assert res.hits and {h.doc_id for h in res.hits} == {"INC-005"}


async def _wait_for_ids(store, expected_fn, timeout=60):
    for _ in range(timeout // 3):
        ids = set(await store.list_ids())
        if expected_fn(ids):
            return ids
        await asyncio.sleep(3)
    return set(await store.list_ids())


async def test_reingest_no_duplicates_and_removes_stale(store, corpus):
    from scripts.ingest import ingest

    expected = {c.chunk_id for c in corpus[1]}
    stale_id = "INC-005#99-0"
    await store.upsert([{"_id": stale_id, "text": "stale chunk", "doc_id": "INC-005",
                         "access_level": "restricted"}])
    await _wait_for_ids(store, lambda ids: stale_id in ids)

    summary = await ingest()
    assert summary["chunks"] == len(expected)
    assert summary["stale_chunks_deleted"] >= 1

    ids = await _wait_for_ids(store, lambda ids: ids == expected)
    assert ids == expected  # same ids, same count: no duplicates, stale chunk gone
