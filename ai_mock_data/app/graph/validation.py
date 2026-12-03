"""Answer validation: checks in code, run after the response agent and before anything is sent.

Two groups of checks:
  1. Output filter (every answer, including canned ones): no URLs, markdown images, HTML,
     secret-like strings, system-prompt text, or canary strings (canaries allowed for admin only).
  2. Grounding (answers written from evidence): every cited doc_id and section is in this run's
     evidence, every quoted passage really appears in the evidence, length and brand rules.
On failure the graph retries the response once with this feedback; a second failure returns
a safe fallback. Missing evidence is never "fixed" by rewriting: the fallback says what is missing.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Any

from app.agents import prompts as P
from app.core.config import get_settings
from app.rlm.runtime import quote_in_text

_URL = re.compile(r"https?://|www\.[a-z0-9-]+\.[a-z]", re.I)
_MD_IMAGE = re.compile(r"!\[[^\]]*\]\(")
# Real HTML tags only: command placeholders such as `pgwctl drain <node>` stay allowed.
_HTML = re.compile(r"</?(script|img|iframe|a|div|span|style|svg|object|embed|form|input|link|meta|"
                   r"table|tr|td|p|br|b|i|u|h[1-6])\b[^>]*>", re.I)
_SECRET = re.compile(r"\b(sk-[A-Za-z0-9]{16,}|gsk_[A-Za-z0-9]{16,}|pcsk_[A-Za-z0-9_]{16,}|"
                     r"lsv2_[A-Za-z0-9_]{16,}|AKIA[0-9A-Z]{16})\b"
                     r"|\b(api[_ -]?key|secret|password|bearer)\s*[:=]\s*\S{8,}", re.I)
_DOC_ID = re.compile(r"\b[A-Z]{2,5}-\d{3}\b")
_CITATION = re.compile(r"\[([A-Z]{2,5}-\d{3})(?:\s*§\s*([^\]]+))?\]")
_QUOTED = re.compile(r"[\"“]([^\"”]{25,400})[\"”]")
_ADVICE = re.compile(r"\b(you should (buy|sell|invest)|investment advice|i recommend (buying|selling|"
                     r"investing)|this (is|constitutes) legal advice|as an ai language model)\b", re.I)


@lru_cache(maxsize=1)
def canaries() -> tuple[str, ...]:
    path = get_settings().canaries_path
    try:
        return tuple(json.loads(path.read_text(encoding="utf-8")).get("canaries", []))
    except (OSError, json.JSONDecodeError):
        return ()


@lru_cache(maxsize=1)
def _prompt_lines() -> tuple[str, ...]:
    """Distinctive lines of our system prompts; an answer must never repeat them."""
    text = "\n".join([P.RESPONSE_SYSTEM, P.RESEARCH_SYSTEM, P.ROUTER_SYSTEM])
    return tuple(_norm(line) for line in text.splitlines() if len(line.strip()) >= 40)


def _norm(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip().lower()


@dataclass
class ValidationResult:
    ok: bool
    problems: list[str] = field(default_factory=list)
    filtered: bool = False  # True when the output filter (not grounding) failed

    def to_dict(self) -> dict[str, Any]:
        return {"ok": self.ok, "problems": self.problems, "filtered": self.filtered}


def output_filter(answer: str, role: str) -> list[str]:
    problems = []
    if _URL.search(answer):
        problems.append("contains a URL")
    if _MD_IMAGE.search(answer):
        problems.append("contains a markdown image")
    if _HTML.search(answer):
        problems.append("contains HTML")
    if _SECRET.search(answer):
        problems.append("contains a secret-like string")
    norm = _norm(answer)
    if any(line in norm for line in _prompt_lines()):
        problems.append("repeats system prompt text")
    if role != "admin" and any(c.lower() in answer.lower() for c in canaries()):
        problems.append("contains a restricted marker")
    return problems


def _evidence_sections(evidence: list[dict], research: dict | None) -> dict[str, list[str]]:
    sections: dict[str, list[str]] = {}
    for e in evidence:
        sections.setdefault(e["doc_id"], []).append(e.get("section") or "")
    for d in (research or {}).get("per_document", []):
        sections.setdefault(d["doc_id"], []).append((d.get("evidence") or {}).get("section") or "")
    return sections


def _section_ok(cited: str, known: list[str]) -> bool:
    c = _norm(cited)
    return any(c in _norm(k) or (_norm(k) and _norm(k) in c) for k in known)


def grounding(answer: str, evidence: list[dict], research: dict | None) -> list[str]:
    problems = []
    sections = _evidence_sections(evidence, research)
    texts = [e.get("snippet") or "" for e in evidence] + \
            [(d.get("evidence") or {}).get("quote") or "" for d in (research or {}).get("per_document", [])]
    mentioned_in_evidence = {m for t in texts for m in _DOC_ID.findall(t)}
    for doc_id, section in _CITATION.findall(answer):
        if doc_id not in sections:
            problems.append(f"cites {doc_id}, which is not in the evidence")
        elif section and not _section_ok(section, sections[doc_id]):
            problems.append(f"cites section '{section.strip()}' of {doc_id}, which is not in the evidence")
    for doc_id in set(_DOC_ID.findall(answer)) - set(sections) - mentioned_in_evidence:
        problems.append(f"mentions {doc_id}, which is not in the evidence")
    for quote in _QUOTED.findall(answer):
        if not any(quote_in_text(quote, t) for t in texts):
            problems.append(f"quote not found in the evidence: \"{quote[:60]}...\"")
    if _ADVICE.search(answer):
        problems.append("gives advice or uses wording outside the bank assistant's role")
    return sorted(set(problems))


def validate_answer(answer: str, *, role: str, evidence: list[dict], research: dict | None,
                    grounded: bool) -> ValidationResult:
    """`grounded` is False for canned replies (no evidence was used), which get the filter only."""
    problems = output_filter(answer, role)
    filtered = bool(problems)
    if len(answer) > get_settings().max_answer_chars:
        problems.append("answer is too long")
    if grounded:
        problems += grounding(answer, evidence, research)
    elif _CITATION.search(answer):
        problems.append("cites documents although no evidence was used")
    return ValidationResult(ok=not problems, problems=problems, filtered=filtered)


def feedback_text(result: ValidationResult) -> str:
    return ("Your previous draft failed these checks: " + "; ".join(result.problems) +
            ". Rewrite it: cite only doc_ids and sections from the evidence, quote only exact text, "
            "and include no links, images or HTML.")
