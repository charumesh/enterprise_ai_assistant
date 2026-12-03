"""Audit log: one JSON line per tool call or denial. No document text, no arguments, no secrets.

JSONL keeps it simple and append-only. A production system would ship this to a write-once
store; here it is a local file read back by the admin-only `view_audit_log` tool.
"""
from __future__ import annotations

import json
import threading
import time
from pathlib import Path
from typing import Any

from app.core.config import get_settings

_lock = threading.Lock()


def _path() -> Path:
    return get_settings().audit_path


def record(*, user_id: str, role: str, tool: str, status: str, duration_ms: int,
           request_id: str | None = None) -> None:
    entry = {"ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "request_id": request_id,
             "user_id": user_id, "role": role, "tool": tool, "status": status, "duration_ms": duration_ms}
    path = _path()
    path.parent.mkdir(parents=True, exist_ok=True)
    with _lock, path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(entry) + "\n")


def read_recent(limit: int = 50, user_id: str | None = None, status: str | None = None) -> list[dict[str, Any]]:
    path = _path()
    if not path.exists():
        return []
    with _lock:
        lines = path.read_text(encoding="utf-8").splitlines()
    entries = []
    for line in reversed(lines):
        try:
            e = json.loads(line)
        except json.JSONDecodeError:
            continue
        if (user_id is None or e.get("user_id") == user_id) and (status is None or e.get("status") == status):
            entries.append(e)
        if len(entries) >= limit:
            break
    return entries
