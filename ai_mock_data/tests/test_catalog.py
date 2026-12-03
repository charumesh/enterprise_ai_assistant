"""Offline: catalog listing respects roles; filters narrow but never widen."""
from app.retrieval.catalog import list_documents
from app.retrieval.models import SearchFilters
from app.security.access import User


async def test_viewer_sees_only_public_internal(catalog_db):
    docs = await list_documents(None, User("u", "viewer"), catalog_db)
    assert docs and {d.access_level for d in docs} <= {"public", "internal"}


async def test_analyst_never_sees_restricted(catalog_db):
    docs = await list_documents(None, User("u", "analyst"), catalog_db)
    assert "restricted" not in {d.access_level for d in docs}
    assert "confidential" in {d.access_level for d in docs}


async def test_admin_sees_all(catalog_db):
    assert len(await list_documents(None, User("u", "admin"), catalog_db)) == 70


async def test_filters_cannot_widen(catalog_db):
    f = SearchFilters(access_levels=("restricted", "confidential"))
    assert await list_documents(f, User("u", "viewer"), catalog_db) == []
    analyst = await list_documents(f, User("u", "analyst"), catalog_db)
    assert analyst and {d.access_level for d in analyst} == {"confidential"}


async def test_unknown_role_gets_nothing(catalog_db):
    assert await list_documents(None, User("u", "hacker"), catalog_db) == []


async def test_date_and_department_filters(catalog_db):
    f = SearchFilters(departments=("payments",), document_types=("incident",),
                      date_from="2025-12-01", date_to="2026-12-01")
    docs = await list_documents(f, User("u", "admin"), catalog_db)
    assert docs and all(d.department == "payments" and "2025-12-01" <= d.created_date <= "2026-12-01"
                        for d in docs)
