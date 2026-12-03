"""Argument and result models for gateway tools.

`extra="forbid"` matters: arguments such as `role`, `user` or `access_level` that a model
might invent are rejected, so the caller's identity can never come from tool arguments.
"""
from __future__ import annotations

from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field

Name = Annotated[str, Field(pattern=r"^[a-z_]{1,40}$")]
IsoDate = Annotated[str, Field(pattern=r"^\d{4}-\d{2}-\d{2}$")]
DocId = Annotated[str, Field(pattern=r"^[A-Z]{2,5}-\d{3}$")]


class _Args(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class FilterArgs(_Args):
    departments: list[Name] | None = Field(default=None, max_length=10)
    document_types: list[Name] | None = Field(default=None, max_length=10)
    date_from: IsoDate | None = None
    date_to: IsoDate | None = None


class HybridSearchArgs(FilterArgs):
    query: str = Field(min_length=1, max_length=1000)
    top_k: int = Field(default=8, ge=1, le=20)
    doc_id: DocId | None = None
    snippet_chars: int | None = Field(default=None, ge=200, le=3000)  # None -> settings.snippet_chars


class ListDocumentsArgs(FilterArgs):
    pass


class PythonAnalysisArgs(_Args):
    """Sandboxed analysis over data the caller passes in (step-4 AST checker + restricted runner).

    The code sees the data as the variable `data` and returns its result with final(...).
    It has no helpers: it cannot search, list documents or reach the network.
    """

    code: str = Field(min_length=1, max_length=4000)
    data: list[Any] | dict[str, Any] = Field(default_factory=list)


class ViewAuditLogArgs(_Args):
    """Admin only: recent audit entries, optionally filtered."""

    limit: int = Field(default=50, ge=1, le=200)
    user_id: str | None = Field(default=None, pattern=r"^[a-z0-9-]{1,40}$")
    status: ToolStatusFilter | None = None


ToolStatus = Literal["ok", "denied", "invalid", "timeout", "error"]
ToolStatusFilter = ToolStatus


PythonAnalysisArgs.model_rebuild()
ViewAuditLogArgs.model_rebuild()


class ToolResult(BaseModel):
    """What every gateway call returns. Errors carry a safe message, never internals."""

    tool: str
    status: ToolStatus
    data: dict[str, Any] | None = None
    error: str | None = None
    flagged_ids: list[str] = Field(default_factory=list)  # possible injection text in these items

    @property
    def ok(self) -> bool:
        return self.status == "ok"
