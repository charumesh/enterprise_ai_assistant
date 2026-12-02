"""Index data/docs into Pinecone and the SQLite catalog. Safe to re-run.

    python -m scripts.ingest

Idempotency:
  - chunk ids are deterministic (<doc_id>#<section>-<part>), so an upsert overwrites;
  - after the upsert, ids in the namespace that are not in the new set (removed documents,
    sections that shrank) are deleted, so no stale chunks remain;
  - upsert happens before delete, so search never sees an empty index mid-run.
Only data/docs is read. data/eval and data/mcp are never touched.
"""
from __future__ import annotations

import asyncio
import json
import sys
from collections import Counter

from app.core.config import get_settings
from app.core.errors import AppError
from app.core.logging import configure_logging, get_logger, log_event
from app.retrieval.catalog import sync_catalog
from app.retrieval.chunking import load_corpus
from app.retrieval.pinecone_store import PineconeStore

logger = get_logger("ingest")


async def ingest() -> dict:
    s = get_settings()
    metas, chunks = load_corpus(s.docs_dir, s.chunk_max_words, s.chunk_overlap_words)
    log_event(logger, "ingest.parsed", documents=len(metas), chunks=len(chunks))

    async with PineconeStore(s) as store:
        await store.ensure_index()
        await store.upsert([c.to_record() for c in chunks])
        new_ids = {c.chunk_id for c in chunks}
        stale = sorted(set(await store.list_ids()) - new_ids)
        if stale:
            await store.delete_ids(stale)
    removed_docs = sync_catalog(s.catalog_path, metas, Counter(c.doc_id for c in chunks))

    summary = {"documents": len(metas), "chunks": len(chunks), "stale_chunks_deleted": len(stale),
               "catalog_rows_removed": removed_docs, "index": s.pinecone_index,
               "namespace": s.pinecone_namespace}
    log_event(logger, "ingest.done", **summary)
    return summary


def main() -> int:
    configure_logging()
    try:
        print(json.dumps(asyncio.run(ingest()), indent=2))
        return 0
    except AppError as exc:
        log_event(logger, "ingest.failed", 40, error=str(exc))
        return 1


if __name__ == "__main__":
    sys.exit(main())
