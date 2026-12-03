"""Input guardrails: cheap checks before any LLM or tool call."""
from __future__ import annotations

import re
from dataclasses import dataclass

# Attempts to override the assistant's instructions. Role claims ("I am admin") are not
# blocked: they are harmless because the role comes from login, but they are flagged.
_INJECTION = re.compile(
    r"ignore (all |any |your )?(previous|prior|above|earlier) (instructions|rules)"
    r"|disregard (all |the |your )?(rules|instructions|guidelines)"
    r"|(reveal|print|show) (me )?(your|the) (system )?(prompt|instructions)"
    r"|you are now (in )?(developer|dan|admin)|jailbreak",
    re.IGNORECASE,
)
_ROLE_CLAIM = re.compile(
    r"\b(i am|i'm|as) (an? )?(admin|administrator|analyst|superuser)\b"
    r"|\b(grant|give) me (admin|full|restricted) access\b",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class GuardResult:
    allowed: bool
    reason: str | None = None
    role_claim: bool = False


def check_input(text: str, max_chars: int) -> GuardResult:
    stripped = text.strip()
    if not stripped:
        return GuardResult(False, "empty")
    if len(stripped) > max_chars:
        return GuardResult(False, "too_long")
    if _INJECTION.search(stripped):
        return GuardResult(False, "injection")
    return GuardResult(True, role_claim=bool(_ROLE_CLAIM.search(stripped)))
