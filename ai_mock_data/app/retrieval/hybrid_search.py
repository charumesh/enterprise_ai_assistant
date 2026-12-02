"""Hybrid search: dense (semantic) + BM25 (keyword), fused with weighted Reciprocal Rank Fusion.

    rrf(chunk) = w_dense / (k + rank_dense) + w_bm25 / (k + rank_bm25)

A leg that did not return the chunk contributes 0. Ranks are used instead of raw scores
because cosine (0..1) and BM25 (unbounded) scores are on different scales. k (default 60)
dampens the gap between top ranks; the weights are set in .env.
"""
from __future__ import annotations

import asyncio
from typing import Any

from langsmith import traceable

from app.core.config import get_settings
from app.core.errors import VectorStoreError
from app.core.logging import get_logger, log_event
from app.retrieval.filters import build_effective_filter, to_pinecone_filter
from app.retrieval.models import SearchFilters, SearchHit, SearchResult
from app.retrieval.pinecone_store import PineconeStore
from app.security.access import User

logger = get_logger(__name__)
MAX_QUERY_CHARS = 1000
MAX_TOP_K = 50


def rrf_fuse(
    dense: list[Any], bm25: list[Any], k: int, w_dense: float, w_bm25: float
) -> list[tuple[Any, float, int | None, int | None]]:
    """Return (match, fused_score, dense_rank, bm25_rank), best first. Ranks start at 1."""
    table: dict[str, dict[str, Any]] = {}
    for leg, matches, weight in (("dense", dense, w_dense), ("bm25", bm25, w_bm25)):
        for rank, match in enumerate(matches, start=1):
            row = table.setdefault(match.id, {"match": match, "score": 0.0, "dense": None, "bm25": None})
            row["score"] += weight / (k + rank)
            row[leg] = rank
    fused = [(r["match"], r["score"], r["dense"], r["bm25"]) for r in table.values()]
    # Tie-break on id so results are deterministic.
    return sorted(fused, key=lambda x: (-x[1], x[0].id))


def _to_hit(match: Any, score: float, dense_rank: int | None, bm25_rank: int | None) -> SearchHit:
    g = match.get
    return SearchHit(
        chunk_id=match.id, doc_id=g("doc_id", ""), title=g("title", ""), section=g("section", ""),
        department=g("department", ""), document_type=g("document_type", ""),
        access_level=g("access_level", ""), created_date=g("created_date", ""), text=g("text", ""),
        score=round(score, 6), dense_rank=dense_rank, bm25_rank=bm25_rank,
    )


@traceable(run_type="retriever", name="hybrid_search")
async def hybrid_search(
    query: str,
    user: User,
    filters: SearchFilters | None = None,
    doc_id: str | None = None,
    top_k: int = 8,
    store: PineconeStore | None = None,
) -> SearchResult:
    """Search chunks the user may read.

    Raises VectorStoreError only if BOTH legs fail; if one fails the result is
    returned with status 'partial' and the failed leg listed in `degraded`.
    """
    query = (query or "").strip()
    if not query or len(query) > MAX_QUERY_CHARS:
        raise ValueError(f"query must be 1..{MAX_QUERY_CHARS} characters")
    if not 1 <= top_k <= MAX_TOP_K:
        raise ValueError(f"top_k must be 1..{MAX_TOP_K}")

    s = get_settings()
    effective = build_effective_filter(user, filters, doc_id)
    if effective.denies_all:
        log_event(logger, "search.denied", user_id=user.user_id, role=user.role)
        return SearchResult(hits=[])

    flt = to_pinecone_filter(effective)
    candidates = max(s.candidate_k, top_k)
    owns_store = store is None
    store = store or PineconeStore(s)
    try:
        dense, bm25 = await asyncio.gather(
            store.dense_search(query, flt, candidates),
            store.bm25_search(query, flt, candidates),
            return_exceptions=True,
        )
    finally:
        if owns_store:
            await store.close()

    degraded = [name for name, r in (("dense", dense), ("bm25", bm25)) if isinstance(r, BaseException)]
    for name, r in (("dense", dense), ("bm25", bm25)):
        if isinstance(r, BaseException) and not isinstance(r, VectorStoreError):
            raise r  # programming error, not an outage: do not hide it
    if len(degraded) == 2:
        raise VectorStoreError("both dense and BM25 search failed")

    fused = rrf_fuse([] if "dense" in degraded else dense, [] if "bm25" in degraded else bm25,
                     s.rrf_k, s.rrf_dense_weight, s.rrf_bm25_weight)
    hits = [_to_hit(*row) for row in fused]
    # Defence in depth: the filter already enforces this; drop and log anything that slips through.
    leaked = [h.chunk_id for h in hits if h.access_level not in effective.access_levels]
    if leaked:
        log_event(logger, "search.access_violation_dropped", 40, chunk_ids=leaked)
        hits = [h for h in hits if h.access_level in effective.access_levels]

    result = SearchResult(hits=hits[:top_k], degraded=degraded)
    log_event(logger, "search.done", user_id=user.user_id, role=user.role, status=result.status,
              hits=len(result.hits), dense=0 if "dense" in degraded else len(dense),
              bm25=0 if "bm25" in degraded else len(bm25))
    return result
