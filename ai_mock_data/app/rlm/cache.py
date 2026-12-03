"""Disk cache for sub-agent findings, keyed on CONTENT, per document.

key = sha256(model, instruction, doc_id, the exact chunk ids + texts the sub-agent was given)

Because the key contains the document text itself, a cached result can only be returned to a
caller that already fetched that exact text through the gateway, i.e. a user allowed to see it.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any


def cache_key(model: str, instruction: str, doc_id: str, chunks: list[tuple[str, str]]) -> str:
    payload = json.dumps([model, instruction.strip(), doc_id, sorted(chunks)], ensure_ascii=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


class FindingCache:
    def __init__(self, directory: Path, enabled: bool = True) -> None:
        self.dir, self.enabled = directory, enabled
        if enabled:
            directory.mkdir(parents=True, exist_ok=True)

    def get(self, key: str) -> dict[str, Any] | None:
        if not self.enabled:
            return None
        path = self.dir / f"{key}.json"
        try:
            return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None
        except (OSError, json.JSONDecodeError):
            return None  # a broken cache entry is a miss, never an error

    def set(self, key: str, value: dict[str, Any]) -> None:
        if self.enabled:
            (self.dir / f"{key}.json").write_text(json.dumps(value), encoding="utf-8")
