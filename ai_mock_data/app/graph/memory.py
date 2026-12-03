"""Session memory: a bounded message window and saved RLM findings.

- Messages: only the last N are kept in the checkpoint (older ones are removed with
  RemoveMessage). A running LLM summary was left out for time; the window is enough for
  short follow-ups.
- saved_findings: compact results of research runs (doc_ids, labels, evidence chunk ids; never
  document text). Follow-ups reuse them, after re-checking access on every document.
"""
from __future__ import annotations

from typing import Any

from langchain_core.messages import AnyMessage, RemoveMessage

from app.core.events import emit

MAX_SAVED = 3


def trim_messages(messages: list[AnyMessage], keep: int) -> list[RemoveMessage]:
    """RemoveMessage markers for everything except the last `keep` messages."""
    if len(messages) <= keep:
        return []
    removed = [RemoveMessage(id=m.id) for m in messages[:-keep] if m.id]
    if removed:
        emit("memory_update", action="trimmed", removed=len(removed), kept=keep)
    return removed


def findings_entry(question: str, result: dict[str, Any]) -> dict[str, Any]:
    flagged = [d for d in result["per_document"] if d["flag"]]
    return {
        "question": question[:300],
        "doc_ids": [d["doc_id"] for d in flagged],
        "labels": {d["doc_id"]: d["cause_label"] for d in flagged},
        "evidence_ids": [d["evidence"]["chunk_id"] for d in flagged],
        "coverage": result["coverage"],
    }


def save_findings(existing: list[dict[str, Any]], question: str, result: dict[str, Any]) -> list[dict[str, Any]]:
    entry = findings_entry(question, result)
    saved = [*existing, entry][-MAX_SAVED:]
    emit("memory_update", action="saved_findings", documents=len(entry["doc_ids"]),
         labels=sorted({v for v in entry["labels"].values() if v}))
    return saved


def saved_labels_summary(saved: list[dict[str, Any]]) -> str:
    """For the router prompt: labels and counts only, no text."""
    if not saved:
        return ""
    latest = saved[-1]
    counts: dict[str, int] = {}
    for label in latest["labels"].values():
        counts[label or "unlabelled"] = counts.get(label or "unlabelled", 0) + 1
    return f"Saved findings from earlier research ({latest['question'][:80]}): {counts}"


def pick_saved_docs(saved: list[dict[str, Any]], label: str | None) -> list[str]:
    if not saved:
        return []
    latest = saved[-1]
    return [d for d in latest["doc_ids"] if label is None or latest["labels"].get(d) == label]
