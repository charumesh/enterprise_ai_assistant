"""Offline: role -> access levels, and caller filters can never widen access."""
import pytest

from app.core.errors import InvalidFilterError
from app.retrieval.filters import build_effective_filter, to_pinecone_filter
from app.retrieval.models import SearchFilters
from app.security.access import User, allowed_access_levels


@pytest.mark.parametrize("role,expected", [
    ("viewer", {"public", "internal"}),
    ("analyst", {"public", "internal", "confidential"}),
    ("admin", {"public", "internal", "confidential", "restricted"}),
    ("superuser", set()),
    ("", set()),
    ("Admin", set()),  # role ids are exact; no case folding
])
def test_role_levels(role, expected):
    assert allowed_access_levels(User("u", role)) == expected


@pytest.mark.parametrize("role,requested,expected", [
    ("viewer", ("restricted", "confidential"), set()),
    ("viewer", ("internal", "restricted"), {"internal"}),
    ("analyst", ("restricted",), set()),
    ("admin", ("public",), {"public"}),
])
def test_caller_cannot_widen(role, requested, expected):
    f = build_effective_filter(User("u", role), SearchFilters(access_levels=requested))
    assert set(f.access_levels) == expected
    assert f.denies_all == (not expected)


def test_pinecone_filter_always_has_role_access_clause():
    f = build_effective_filter(User("u", "viewer"), SearchFilters(
        departments=("payments",), date_from="2025-12-01", date_to="2026-12-01"), doc_id="INC-005")
    clauses = to_pinecone_filter(f)["$and"]
    assert clauses[0] == {"access_level": {"$in": ["internal", "public"]}}
    assert {"created_date_num": {"$gte": 20251201}} in clauses
    assert {"created_date_num": {"$lte": 20261201}} in clauses
    assert {"doc_id": {"$eq": "INC-005"}} in clauses


@pytest.mark.parametrize("filters,doc_id", [
    (SearchFilters(date_from="01-12-2025"), None),
    (SearchFilters(date_from="2026-12-01", date_to="2025-12-01"), None),
    (SearchFilters(departments="payments"), None),  # a bare string, not a list
    (None, "INC-005'; DROP"),
])
def test_invalid_filters_rejected(filters, doc_id):
    with pytest.raises(InvalidFilterError):
        build_effective_filter(User("u", "admin"), filters, doc_id)
