"""Thin async wrapper around a Pinecone document index (API 2026-07, SDK v10).

Index schema: one string field `text` with
  - `embed`: Pinecone-hosted llama-text-embed-v2 (dense, semantic), and
  - `full_text_search`: Pinecone's BM25 keyword scoring.
Every other record key (doc_id, access_level, created_date_num, ...) is metadata and is
filterable without being declared.

Reliability: the SDK retries 408/429/5xx with jittered backoff (RetryConfig, limited to
`vector_max_retries`); each call also has a timeout. Every SDK failure is re-raised as
VectorStoreError so callers can tell "failed" from "nothing found".
"""
from __future__ import annotations

import asyncio
import time
from collections.abc import Awaitable, Callable, Sequence
from typing import Any, TypeVar

from pinecone import AsyncPinecone, EmbedQuery, PineconeError, RetryConfig, TextQuery

from app.core.config import Settings, get_settings
from app.core.errors import VectorStoreError
from app.core.logging import get_logger, log_event

logger = get_logger(__name__)
T = TypeVar("T")

TEXT_FIELD = "text"
RETURN_FIELDS = ["text", "doc_id", "title", "section", "department", "document_type",
                 "access_level", "created_date"]


class PineconeStore:
    def __init__(self, settings: Settings | None = None) -> None:
        self.s = settings or get_settings()
        if not self.s.pinecone_api_key:
            raise VectorStoreError("PINECONE_API_KEY is not set")
        self._pc = AsyncPinecone(
            api_key=self.s.pinecone_api_key,
            timeout=self.s.vector_timeout_s,
            retry_config=RetryConfig(max_retries=self.s.vector_max_retries),
        )
        self._index = None

    async def __aenter__(self) -> PineconeStore:
        return self

    async def __aexit__(self, *exc: object) -> None:
        await self.close()

    async def close(self) -> None:
        if self._index is not None:
            await self._index.close()
        await self._pc.close()

    async def _call(self, op: str, fn: Callable[[], Awaitable[T]], timeout: float | None = None) -> T:
        """Run one SDK call with an overall deadline; map every failure to VectorStoreError."""
        start = time.perf_counter()
        # Overall deadline covers the SDK's own retries.
        deadline = timeout or self.s.vector_timeout_s * (self.s.vector_max_retries + 1)
        try:
            result = await asyncio.wait_for(fn(), timeout=deadline)
        except (PineconeError, TimeoutError, OSError) as exc:
            log_event(logger, "vector.error", 40, op=op, error=type(exc).__name__,
                      ms=round((time.perf_counter() - start) * 1000))
            raise VectorStoreError(f"vector store {op} failed: {type(exc).__name__}") from exc
        log_event(logger, "vector.call", op=op, ms=round((time.perf_counter() - start) * 1000))
        return result

    # ---------- index lifecycle ----------
    def schema(self) -> dict[str, Any]:
        return {"fields": {TEXT_FIELD: {
            "type": "string",
            "embed": {"model": self.s.embed_model, "dimension": self.s.embed_dimension,
                      "metric": "cosine"},
            "full_text_search": {"language": "en", "stemming": True},
        }}}

    async def ensure_index(self) -> None:
        """Create the index on first run (AWS us-east-1 is the only Starter-plan region)."""
        names = await self._call("list_indexes", self._list_index_names)
        if self.s.pinecone_index not in names:
            log_event(logger, "vector.create_index", index=self.s.pinecone_index)
            await self._call("create_index", lambda: self._pc.indexes.create(
                name=self.s.pinecone_index,
                schema=self.schema(),
                deployment={"deployment_type": "managed", "cloud": "aws", "region": "us-east-1"},
            ), timeout=300)

    async def _list_index_names(self) -> list[str]:
        return [ix.name async for ix in self._pc.indexes.list()]  # AsyncPaginator, not a coroutine

    async def index(self):
        if self._index is None:
            self._index = await self._call("open_index", lambda: self._pc.index(name=self.s.pinecone_index))
        return self._index

    # ---------- writes ----------
    async def upsert(self, records: Sequence[dict[str, Any]], batch_size: int = 50) -> None:
        idx = await self.index()
        for start in range(0, len(records), batch_size):
            batch = list(records[start:start + batch_size])
            await self._call("upsert", lambda b=batch: idx.documents.upsert(
                namespace=self.s.pinecone_namespace, documents=b), timeout=120)

    async def list_ids(self, prefix: str | None = None) -> list[str]:
        idx = await self.index()

        async def _collect() -> list[str]:
            return [d.id async for d in idx.documents.list(namespace=self.s.pinecone_namespace,
                                                           prefix=prefix)]
        return await self._call("list_ids", _collect, timeout=120)

    async def delete_ids(self, ids: Sequence[str], batch_size: int = 1000) -> None:
        idx = await self.index()
        for start in range(0, len(ids), batch_size):
            batch = list(ids[start:start + batch_size])
            await self._call("delete", lambda b=batch: idx.documents.delete(
                namespace=self.s.pinecone_namespace, ids=b))

    # ---------- reads ----------
    async def dense_search(self, query: str, flt: dict[str, Any], top_k: int) -> list[Any]:
        return await self._search("dense_search", EmbedQuery(field=TEXT_FIELD, query=query), flt, top_k)

    async def bm25_search(self, query: str, flt: dict[str, Any], top_k: int) -> list[Any]:
        return await self._search("bm25_search", TextQuery(fields=[TEXT_FIELD], query=query), flt, top_k)

    async def _search(self, op: str, clause: Any, flt: dict[str, Any], top_k: int) -> list[Any]:
        idx = await self.index()
        resp = await self._call(op, lambda: idx.documents.search(
            namespace=self.s.pinecone_namespace, score_by=[clause], top_k=top_k,
            include_fields=RETURN_FIELDS, filter=flt))
        return list(resp.matches)
