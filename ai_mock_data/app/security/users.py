"""Demo users and the role permission table.

A real deployment would back this with an identity provider. Here three users are hardcoded so
the access rules can be demonstrated and tested. Passwords are stored only as PBKDF2-SHA256
hashes; the demo passwords are listed in the README as demo-only credentials.
"""
from __future__ import annotations

import base64
import hashlib
import hmac
from dataclasses import dataclass

from app.security.access import ROLE_ACCESS, User

# Tools each role may call. Anything not listed is denied. Unknown role -> nothing.
# MCP was dropped (deliberate trade-off, see README).
ROLE_TOOLS: dict[str, frozenset[str]] = {
    "viewer": frozenset({"hybrid_search", "list_documents"}),
    "analyst": frozenset({"hybrid_search", "list_documents", "python_analysis"}),
    "admin": frozenset({"hybrid_search", "list_documents", "python_analysis", "view_audit_log"}),
}

# Broad multi-document analysis (RLM research) is a capability, not a tool.
ROLE_CAN_RESEARCH: frozenset[str] = frozenset({"analyst", "admin"})

ROLE_DESCRIPTIONS: dict[str, str] = {
    "viewer": "Reads public and internal documents; focused questions only.",
    "analyst": "Adds confidential documents, broad multi-document research and Python analysis.",
    "admin": "Reads everything, including restricted documents, and can view the audit log.",
}


@dataclass(frozen=True)
class _Account:
    user: User
    password_hash: str  # pbkdf2_sha256$iterations$salt_b64$hash_b64


_ACCOUNTS: dict[str, _Account] = {
    "jane.viewer": _Account(User("u-viewer-01", "viewer"),
                            "pbkdf2_sha256$200000$40DNuqTATorfPwuiexCcnA==$xH93M1oIzOXOplRIsNsPeSo+bI6GMouGo7UdE6Ys1AI="),
    "john.analyst": _Account(User("u-analyst-01", "analyst"),
                             "pbkdf2_sha256$200000$CtIKStWif8nzmefyMNujDA==$u110wNBLhQMOfbNl8h/WnWmuHCuFzN6i3TLZl6/ncf0="),
    "ada.admin": _Account(User("u-admin-01", "admin"),
                          "pbkdf2_sha256$200000$JL3kpLPMlVmRdv/k9sRMxw==$Y0/I/w4Taa5/9r4gEWBs2l3XNABxDQ1vHyZ3silpF6s="),
}


class AuthenticationError(Exception):
    """Unknown user or wrong password (deliberately not saying which)."""


def _verify(password: str, encoded: str) -> bool:
    algo, iterations, salt_b64, hash_b64 = encoded.split("$")
    if algo != "pbkdf2_sha256":
        return False
    digest = hashlib.pbkdf2_hmac("sha256", password.encode(), base64.b64decode(salt_b64), int(iterations))
    return hmac.compare_digest(digest, base64.b64decode(hash_b64))


def authenticate(username: str, password: str) -> User:
    account = _ACCOUNTS.get(username)
    if account is None or not _verify(password, account.password_hash):
        raise AuthenticationError("invalid credentials")
    return account.user


def login(username: str) -> User:
    """Server-side user lookup by username (used after a token is verified, and by scripts/tests)."""
    try:
        return _ACCOUNTS[username].user
    except KeyError:
        raise AuthenticationError("unknown user") from None


def username_for(user_id: str) -> str | None:
    return next((name for name, a in _ACCOUNTS.items() if a.user.user_id == user_id), None)


def can_use_tool(user: User, tool: str) -> bool:
    return tool in ROLE_TOOLS.get(user.role, frozenset())


def can_research(user: User) -> bool:
    return user.role in ROLE_CAN_RESEARCH


def access_levels(user: User) -> frozenset[str]:
    return ROLE_ACCESS.get(user.role, frozenset())
