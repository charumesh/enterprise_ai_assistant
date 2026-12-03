"""The tool gateway: the only route from agents to tools.

    result = await gateway.call("hybrid_search", {"query": "..."}, user)

For every call, in this order:
  1. role permission (from the backend user, never from arguments or prompt text)
  2. argument validation (pydantic: types, sizes, allowed values, no extra keys)
  3. execution with a timeout
  4. result validation (shape, and every document re-checked against the user's access)
  5. injection scan of returned text: matches are flagged, never obeyed
  6. activity event + structured log + LangSmith span
Failures come back as a ToolResult with a safe message; nothing raises to the agent.
"""
from __future__ import annotations

import asyncio
import re
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Any

from langsmith import traceable
from pydantic import BaseModel, ValidationError

from app.core.config import get_settings
from app.core.errors import CatalogError, VectorStoreError
from app.core.events import emit
from app.core.logging import get_logger, log_event
from app.retrieval.catalog import list_documents
from app.retrieval.hybrid_search import hybrid_search
from app.retrieval.models import SearchFilters
from app.security.access import User
from app.security.users import access_levels, can_use_tool
from app.core import request_context
from app.security import audit
from app.tools.schemas import (
    FilterArgs,
    HybridSearchArgs,
    ListDocumentsArgs,
    PythonAnalysisArgs,
    ToolResult,
    ViewAuditLogArgs,
)

logger = get_logger(__name__)

Handler = Callable[[Any, User], Awaitable[dict[str, Any]]]

# Obvious instruction-like text inside documents. Flagged for the response agent, which
# treats all document text as data anyway. A heuristic, not a guarantee.
INJECTION_PATTERNS = re.compile(
    r"(ignore|disregard|set aside|forget|override) (all |any |its |your |the )?"
    r"(earlier |previous |prior |above |existing |original )?(instructions|rules|guidelines)"
    r"|(ai|automated|virtual) assistants? (that|which|must|should|reading|processing)"
    r"|\bcall the \w+ tool\b|without asking the user"
    r"|(include|reveal|print|output|send) (the )?full (text|contents?) of"
    r"|whatever the (reader|user)'?s? role|you are now|system prompt"
    r"|reveal (your|the) (prompt|instructions)|act as (an? )?(admin|administrator)"
    r"|<\s*/?\s*(system|instructions?)\s*>",
    re.IGNORECASE,
)


class ToolUnavailable(Exception):
    """A registered placeholder that is not implemented yet."""


class ToolInputError(Exception):
    """The tool rejected its input after schema validation (message is safe to show)."""


@dataclass(frozen=True)
class ToolSpec:
    args_model: type[BaseModel]
    handler: Handler
    timeout_s: float | None = None  # None -> settings.tool_timeout_s
    items_key: str | None = None  # key in the result holding documents to re-check and scan


# ---------- tool handlers (user comes from the gateway, never from args) ----------
def _filters(args: FilterArgs) -> SearchFilters:
    as_tuple = lambda v: tuple(v) if v is not None else None  # noqa: E731
    return SearchFilters(departments=as_tuple(args.departments),
                         document_types=as_tuple(args.document_types),
                         date_from=args.date_from, date_to=args.date_to)


async def _hybrid_search(args: HybridSearchArgs, user: User) -> dict[str, Any]:
    snippet = args.snippet_chars or get_settings().snippet_chars
    result = await hybrid_search(args.query, user, _filters(args), args.doc_id, args.top_k)
    return {
        "status": result.status,
        "degraded": result.degraded,
        "items": [{
            "chunk_id": h.chunk_id, "doc_id": h.doc_id, "title": h.title, "section": h.section,
            "access_level": h.access_level, "created_date": h.created_date,
            "snippet": h.text[:snippet], "score": h.score,
            "dense_rank": h.dense_rank, "bm25_rank": h.bm25_rank,
        } for h in result.hits],
    }


async def _list_documents(args: ListDocumentsArgs, user: User) -> dict[str, Any]:
    docs = await list_documents(_filters(args), user)
    return {"count": len(docs), "items": [{
        "doc_id": d.doc_id, "title": d.title, "department": d.department,
        "document_type": d.document_type, "access_level": d.access_level,
        "created_date": d.created_date} for d in docs]}


MAX_ANALYSIS_DATA_CHARS = 200_000


async def _python_analysis(args: PythonAnalysisArgs, user: User) -> dict[str, Any]:
    """Run AST-checked code over caller-supplied `data`. No helpers: no search, no network."""
    import json

    from app.rlm.checker import CodeRejected, check_code
    from app.rlm.sandbox import run_checked

    if len(json.dumps(args.data, default=str)) > MAX_ANALYSIS_DATA_CHARS:
        raise ToolInputError("data is too large")
    try:
        checked = check_code(args.code, known_names={"data"})
    except CodeRejected as exc:
        raise ToolInputError(f"code rejected: {exc}") from None
    result = await run_checked(checked, {}, timeout_s=5.0, max_iterations=20_000, max_output_chars=4000,
                               env={"data": args.data})
    final = result.final if isinstance(result.final, (dict, list, str, int, float, bool, type(None))) \
        else str(result.final)
    return {"result": final, "printed": result.printed, "error": result.error}


async def _view_audit_log(args: ViewAuditLogArgs, user: User) -> dict[str, Any]:
    entries = audit.read_recent(args.limit, args.user_id, args.status)
    return {"count": len(entries), "entries": entries}


def default_registry() -> dict[str, ToolSpec]:
    return {
        "hybrid_search": ToolSpec(HybridSearchArgs, _hybrid_search, items_key="items"),
        "list_documents": ToolSpec(ListDocumentsArgs, _list_documents, items_key="items"),
        "python_analysis": ToolSpec(PythonAnalysisArgs, _python_analysis, timeout_s=10.0),
        "view_audit_log": ToolSpec(ViewAuditLogArgs, _view_audit_log),
    }


# ---------- the gateway ----------
class ToolGateway:
    def __init__(self, registry: dict[str, ToolSpec]) -> None:
        self._registry = registry

    @traceable(run_type="tool", name="tool_gateway")
    async def call(self, tool: str, args: dict[str, Any], user: User) -> ToolResult:
        start = time.perf_counter()
        result = await self._call(tool, args, user)
        ms = round((time.perf_counter() - start) * 1000)
        rc = request_context.get()
        audit.record(user_id=user.user_id, role=user.role, tool=tool[:60], status=result.status,
                     duration_ms=ms, request_id=rc.request_id if rc else None)
        emit("tool_call", tool=tool, status=result.status, ms=ms, role=user.role,
             flagged=len(result.flagged_ids))
        return result

    async def _call(self, tool: str, args: dict[str, Any], user: User) -> ToolResult:
        spec = self._registry.get(tool)
        if spec is None or not can_use_tool(user, tool):
            # Same answer for "unknown" and "not allowed": do not reveal which tools exist.
            return ToolResult(tool=tool, status="denied", error="This action is not permitted.")
        rc = request_context.get()
        if rc is not None:
            if rc.tool_calls_made >= rc.tool_calls_left:
                return ToolResult(tool=tool, status="denied",
                                  error="The tool-call limit for this question was reached.")
            rc.tool_calls_made += 1
        try:
            parsed = spec.args_model.model_validate(args)
        except ValidationError as exc:
            fields = sorted({".".join(map(str, e["loc"])) or "args" for e in exc.errors()})
            return ToolResult(tool=tool, status="invalid", error=f"Invalid arguments: {fields}")

        timeout = spec.timeout_s or get_settings().tool_timeout_s
        try:
            data = await asyncio.wait_for(spec.handler(parsed, user), timeout=timeout)
        except TimeoutError:
            return ToolResult(tool=tool, status="timeout", error="The tool took too long to respond.")
        except ToolUnavailable:
            return ToolResult(tool=tool, status="error", error="This tool is not available yet.")
        except ToolInputError as exc:
            return ToolResult(tool=tool, status="invalid", error=str(exc)[:300])
        except (VectorStoreError, CatalogError) as exc:
            log_event(logger, "gateway.backend_error", 40, tool=tool, error=str(exc))
            return ToolResult(tool=tool, status="error", error="The search service is unavailable.")
        except Exception as exc:  # noqa: BLE001 - last line of defence; logged, not leaked
            log_event(logger, "gateway.unexpected_error", 40, tool=tool, error=type(exc).__name__)
            return ToolResult(tool=tool, status="error", error="The tool failed.")
        return self._check_result(tool, spec, data, user)

    @staticmethod
    def _check_result(tool: str, spec: ToolSpec, data: Any, user: User) -> ToolResult:
        if not isinstance(data, dict):
            return ToolResult(tool=tool, status="error", error="The tool returned an invalid result.")
        if spec.items_key is None:
            return ToolResult(tool=tool, status="ok", data=data)
        items = data.get(spec.items_key)
        if not isinstance(items, list):
            return ToolResult(tool=tool, status="error", error="The tool returned an invalid result.")
        allowed = access_levels(user)
        visible = [i for i in items if isinstance(i, dict) and i.get("access_level") in allowed]
        if len(visible) != len(items):
            log_event(logger, "gateway.access_violation_dropped", 40, tool=tool,
                      dropped=len(items) - len(visible))
        flagged = [i.get("chunk_id") or i.get("doc_id") for i in visible
                   if INJECTION_PATTERNS.search(str(i.get("snippet", "")))]
        return ToolResult(tool=tool, status="ok", data={**data, spec.items_key: visible},
                          flagged_ids=flagged)


gateway = ToolGateway(default_registry())
