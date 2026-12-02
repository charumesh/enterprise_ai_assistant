"""Turn (user, caller filters) into an access-safe filter for Pinecone and SQLite.

The access-level restriction is always derived from the user's role here, in the backend.
Caller filters are intersected with it, so they can narrow access but never widen it.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

from app.core.errors import InvalidFilterError
from app.retrieval.models import SearchFilters, date_to_num
from app.security.access import User, allowed_access_levels

_ISO_DATE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_DOC_ID = re.compile(r"^[A-Z]+-\d{3}$")


@dataclass(frozen=True)
class EffectiveFilter:
    """Validated filter. `access_levels` empty means the user may see nothing."""

    access_levels: tuple[str, ...]
    departments: tuple[str, ...] | None
    document_types: tuple[str, ...] | None
    date_from: int | None
    date_to: int | None
    doc_id: str | None

    @property
    def denies_all(self) -> bool:
        return not self.access_levels


def _clean_values(name: str, values: tuple[str, ...] | None) -> tuple[str, ...] | None:
    if values is None:
        return None
    if isinstance(values, str) or not all(isinstance(v, str) and v for v in values):
        raise InvalidFilterError(f"{name} must be a list of non-empty strings")
    return tuple(sorted(set(values)))


def _clean_date(name: str, value: str | None) -> int | None:
    if value is None:
        return None
    if not isinstance(value, str) or not _ISO_DATE.match(value):
        raise InvalidFilterError(f"{name} must be YYYY-MM-DD")
    return date_to_num(value)


def build_effective_filter(
    user: User, filters: SearchFilters | None = None, doc_id: str | None = None
) -> EffectiveFilter:
    filters = filters or SearchFilters()
    requested = _clean_values("access_levels", filters.access_levels)
    if doc_id is not None and not _DOC_ID.match(doc_id):
        raise InvalidFilterError("doc_id has an invalid format")
    date_from = _clean_date("date_from", filters.date_from)
    date_to = _clean_date("date_to", filters.date_to)
    if date_from and date_to and date_from > date_to:
        raise InvalidFilterError("date_from is after date_to")
    return EffectiveFilter(
        access_levels=tuple(sorted(allowed_access_levels(user, requested))),
        departments=_clean_values("departments", filters.departments),
        document_types=_clean_values("document_types", filters.document_types),
        date_from=date_from,
        date_to=date_to,
        doc_id=doc_id,
    )


def to_pinecone_filter(f: EffectiveFilter) -> dict[str, Any]:
    clauses: list[dict[str, Any]] = [{"access_level": {"$in": list(f.access_levels)}}]
    if f.departments is not None:
        clauses.append({"department": {"$in": list(f.departments)}})
    if f.document_types is not None:
        clauses.append({"document_type": {"$in": list(f.document_types)}})
    if f.date_from is not None:
        clauses.append({"created_date_num": {"$gte": f.date_from}})
    if f.date_to is not None:
        clauses.append({"created_date_num": {"$lte": f.date_to}})
    if f.doc_id is not None:
        clauses.append({"doc_id": {"$eq": f.doc_id}})
    return {"$and": clauses}


def to_sql_where(f: EffectiveFilter) -> tuple[str, list[Any]]:
    """Parameterised WHERE clause for the catalog (never string-formatted values)."""
    parts: list[str] = []
    params: list[Any] = []

    def _in(column: str, values: tuple[str, ...]) -> None:
        parts.append(f"{column} IN ({','.join('?' * len(values))})")
        params.extend(values)

    _in("access_level", f.access_levels)
    if f.departments is not None:
        _in("department", f.departments)
    if f.document_types is not None:
        _in("document_type", f.document_types)
    if f.date_from is not None:
        parts.append("created_date_num >= ?")
        params.append(f.date_from)
    if f.date_to is not None:
        parts.append("created_date_num <= ?")
        params.append(f.date_to)
    if f.doc_id is not None:
        parts.append("doc_id = ?")
        params.append(f.doc_id)
    return " AND ".join(parts), params
