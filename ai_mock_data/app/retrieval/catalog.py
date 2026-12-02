"""SQLite document catalog: one row per document, for listing and exact counts.

Vector search is approximate and top-k limited; counting questions ("how many payments
incidents in the last 12 months?") must come from here instead.
"""
from __future__ import annotations

import asyncio
import sqlite3
from collections.abc import Sequence
from pathlib import Path

from langsmith import traceable

from app.core.config import get_settings
from app.core.errors import CatalogError
from app.core.logging import get_logger, log_event
from app.retrieval.filters import build_effective_filter, to_sql_where
from app.retrieval.models import DocumentMeta, SearchFilters
from app.security.access import User

logger = get_logger(__name__)

_SCHEMA = """
CREATE TABLE IF NOT EXISTS documents (
    doc_id           TEXT PRIMARY KEY,
    title            TEXT NOT NULL,
    department       TEXT NOT NULL,
    document_type    TEXT NOT NULL,
    access_level     TEXT NOT NULL,
    created_date     TEXT NOT NULL,
    created_date_num INTEGER NOT NULL,
    path             TEXT NOT NULL,
    content_hash     TEXT NOT NULL,
    chunk_count      INTEGER NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_docs_filter
    ON documents (department, document_type, created_date_num);
"""
_COLUMNS = ("doc_id", "title", "department", "document_type", "access_level", "created_date",
            "path", "content_hash")


def _connect(db_path: Path) -> sqlite3.Connection:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(db_path, timeout=5)
    conn.executescript(_SCHEMA)
    return conn


def sync_catalog(db_path: Path, metas: Sequence[DocumentMeta], chunk_counts: dict[str, int]) -> int:
    """Make the catalog match `metas` exactly (upsert + remove documents no longer present).

    Returns the number of removed rows.
    """
    try:
        with _connect(db_path) as conn:
            conn.executemany(
                "INSERT INTO documents VALUES (?,?,?,?,?,?,?,?,?,?) ON CONFLICT(doc_id) DO UPDATE SET "
                "title=excluded.title, department=excluded.department, "
                "document_type=excluded.document_type, access_level=excluded.access_level, "
                "created_date=excluded.created_date, created_date_num=excluded.created_date_num, "
                "path=excluded.path, content_hash=excluded.content_hash, chunk_count=excluded.chunk_count",
                [(m.doc_id, m.title, m.department, m.document_type, m.access_level, m.created_date,
                  m.created_date_num, m.path, m.content_hash, chunk_counts.get(m.doc_id, 0))
                 for m in metas],
            )
            keep = [m.doc_id for m in metas]
            cur = conn.execute(
                f"DELETE FROM documents WHERE doc_id NOT IN ({','.join('?' * len(keep))})", keep
            )
            return cur.rowcount
    except sqlite3.Error as exc:
        raise CatalogError(f"catalog sync failed: {exc}") from exc


def _query(db_path: Path, where: str, params: list) -> list[DocumentMeta]:
    sql = f"SELECT {', '.join(_COLUMNS)} FROM documents WHERE {where} ORDER BY created_date, doc_id"
    try:
        with _connect(db_path) as conn:
            rows = conn.execute(sql, params).fetchall()
    except sqlite3.Error as exc:
        raise CatalogError(f"catalog query failed: {exc}") from exc
    return [DocumentMeta(**dict(zip(_COLUMNS, row))) for row in rows]


@traceable(run_type="tool", name="list_documents")
async def list_documents(
    filters: SearchFilters | None, user: User, db_path: Path | None = None
) -> list[DocumentMeta]:
    """Documents the user may see that match the filters. Access comes from the role only."""
    effective = build_effective_filter(user, filters)
    if effective.denies_all:
        log_event(logger, "catalog.denied", user_id=user.user_id, role=user.role)
        return []
    where, params = to_sql_where(effective)
    docs = await asyncio.to_thread(_query, db_path or get_settings().catalog_path, where, params)
    log_event(logger, "catalog.list", user_id=user.user_id, role=user.role, count=len(docs))
    return docs
