"""Test doubles: scripted LLMs and a gateway over fake tools (no network)."""
from __future__ import annotations

import asyncio
from collections.abc import Callable
from typing import Any

from app.core.errors import VectorStoreError
from app.core.llm import LLMError
from app.tools.gateway import ToolGateway, ToolSpec, default_registry
from app.tools.schemas import HybridSearchArgs, ListDocumentsArgs


def plan(intent: str = "focused", query: str = "restart payment gateway", **extra: Any) -> dict[str, Any]:
    return {"intent": intent, "search_query": query, "departments": None, "document_types": None,
            "date_from": None, "date_to": None, "clarification": None, **extra}


class FakeLLM:
    """Returns a fixed plan and answer, or raises LLMError when told to fail."""

    def __init__(self, route: dict | None = None, answer: str = "Answer [RB-001 §Steps].",
                 fail: bool = False) -> None:
        self.route, self.answer, self.fail = route or plan(), answer, fail
        self.calls = 0

    async def complete(self, messages, *, max_tokens: int = 800, **opts) -> str:
        self.calls += 1
        if self.fail:
            raise LLMError("simulated outage")
        return self.answer

    async def complete_json(self, messages, schema, name, *, max_tokens: int = 400, **opts) -> dict:
        self.calls += 1
        if self.fail:
            raise LLMError("simulated outage")
        return dict(self.route)


class ScriptedLLM:
    """Answers by schema name. Each entry is a list (consumed in order) or a function(messages)."""

    def __init__(self, script: dict[str, Any], answer: str = "Research answer.") -> None:
        self.script, self.answer = script, answer
        self.calls: list[str] = []
        self.prompts: list[str] = []

    async def complete(self, messages, *, max_tokens: int = 800, **opts) -> str:
        self.calls.append("answer")
        self.prompts.append(messages[-1]["content"])
        return self.answer

    async def complete_json(self, messages, schema, name, *, max_tokens: int = 400, **opts) -> dict:
        self.calls.append(name)
        self.prompts.append(messages[-1]["content"])
        budget = opts.get("budget")
        if budget:
            budget.check_tokens(100)
            budget.charge_tokens(100)
        entry = self.script.get(name)
        if callable(entry):
            return entry(messages)
        if isinstance(entry, list) and entry:
            return entry.pop(0) if len(entry) > 1 else entry[0]
        raise LLMError(f"no scripted reply for {name}")


def item(chunk_id: str, level: str = "internal", snippet: str = "Run pgwctl drain <node>.") -> dict:
    doc_id = chunk_id.split("#")[0]
    return {"chunk_id": chunk_id, "doc_id": doc_id, "title": f"Title {doc_id}", "section": "Steps",
            "access_level": level, "created_date": "2026-06-02", "snippet": snippet, "score": 0.03,
            "dense_rank": 1, "bm25_rank": 1}


def doc(doc_id: str, level: str = "internal", date: str = "2026-03-01") -> dict:
    return {"doc_id": doc_id, "title": f"Title {doc_id}", "department": "payments",
            "document_type": "incident", "access_level": level, "created_date": date}


def fake_gateway(items: list[dict] | None = None, error: Exception | None = None, delay: float = 0.0,
                 docs: list[dict] | None = None,
                 search_fn: Callable[[HybridSearchArgs], list[dict]] | None = None,
                 ) -> tuple[ToolGateway, list[tuple[str, dict, str]]]:
    """Real gateway logic (permissions, validation, access re-check), fake backends."""
    calls: list[tuple[str, dict, str]] = []

    async def search(args: HybridSearchArgs, user) -> dict:
        calls.append(("hybrid_search", args.model_dump(), user.role))
        if delay:
            await asyncio.sleep(delay)
        if error:
            raise error
        found = search_fn(args) if search_fn else list(items or [])
        return {"status": "success", "degraded": [], "items": found}

    async def list_docs(args: ListDocumentsArgs, user) -> dict:
        calls.append(("list_documents", args.model_dump(), user.role))
        return {"count": len(docs or []), "items": list(docs or [])}

    registry = default_registry()
    registry["hybrid_search"] = ToolSpec(HybridSearchArgs, search, timeout_s=0.2 if delay else None,
                                         items_key="items")
    if docs is not None:
        registry["list_documents"] = ToolSpec(ListDocumentsArgs, list_docs, items_key="items")
    return ToolGateway(registry), calls


SEARCH_DOWN = VectorStoreError("pinecone unreachable")
