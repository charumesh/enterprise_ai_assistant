"""Data types shared by ingestion, the catalog and hybrid search."""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class DocumentMeta:
    doc_id: str
    title: str
    department: str
    document_type: str
    access_level: str
    created_date: str  # ISO YYYY-MM-DD
    path: str = ""
    content_hash: str = ""

    @property
    def created_date_num(self) -> int:
        """YYYYMMDD as an int: Pinecone range filters ($gte/$lte) work on numbers only."""
        return date_to_num(self.created_date)


@dataclass(frozen=True)
class Chunk:
    chunk_id: str  # "<doc_id>#<section:02d>-<part>", stable across re-runs
    doc_id: str
    section: str
    chunk_index: int
    text: str  # embedded/indexed text: "<title> | <section>\n\n<body>"
    meta: DocumentMeta

    def to_record(self) -> dict:
        """Pinecone document. `text` is the searched field; the rest is filterable metadata."""
        return {
            "_id": self.chunk_id,
            "text": self.text,
            "doc_id": self.doc_id,
            "title": self.meta.title,
            "section": self.section,
            "chunk_index": self.chunk_index,
            "department": self.meta.department,
            "document_type": self.meta.document_type,
            "access_level": self.meta.access_level,
            "created_date": self.meta.created_date,
            "created_date_num": self.meta.created_date_num,
        }


@dataclass(frozen=True)
class SearchFilters:
    """Optional caller filters. They can only narrow what the user's role allows."""

    departments: tuple[str, ...] | None = None
    document_types: tuple[str, ...] | None = None
    access_levels: tuple[str, ...] | None = None
    date_from: str | None = None  # inclusive ISO date
    date_to: str | None = None  # inclusive ISO date


@dataclass(frozen=True)
class SearchHit:
    chunk_id: str
    doc_id: str
    title: str
    section: str
    department: str
    document_type: str
    access_level: str
    created_date: str
    text: str
    score: float  # fused RRF score
    dense_rank: int | None
    bm25_rank: int | None


@dataclass(frozen=True)
class SearchResult:
    """Hits plus how they were produced. `degraded` lists search legs that failed."""

    hits: list[SearchHit]
    degraded: list[str] = field(default_factory=list)

    @property
    def status(self) -> str:
        return "partial" if self.degraded else "success"


def date_to_num(iso_date: str) -> int:
    return int(iso_date.replace("-", ""))
