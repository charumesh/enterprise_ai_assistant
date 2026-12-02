"""Role-based document access.

The user (id + role) comes from the backend login and is read-only runtime context.
It is never graph state, a tool argument or anything the LLM can set.
"""
from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

ACCESS_LEVELS: tuple[str, ...] = ("public", "internal", "confidential", "restricted")

ROLE_ACCESS: dict[str, frozenset[str]] = {
    "viewer": frozenset({"public", "internal"}),
    "analyst": frozenset({"public", "internal", "confidential"}),
    "admin": frozenset(ACCESS_LEVELS),
}


@dataclass(frozen=True)
class User:
    user_id: str
    role: str


def allowed_access_levels(user: User, requested: Iterable[str] | None = None) -> frozenset[str]:
    """Access levels this user may read, optionally narrowed by the caller.

    - Unknown role -> empty set (no access).
    - `requested` can only narrow: the result is always a subset of the role's levels.
    """
    role_levels = ROLE_ACCESS.get(user.role, frozenset())
    if requested is None:
        return role_levels
    return role_levels & frozenset(requested)
