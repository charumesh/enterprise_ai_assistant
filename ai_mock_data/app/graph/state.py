"""Graph state, run context and the agent output contract.

The user is in `GraphContext` (LangGraph runtime context), never in state: state is
checkpointed and partly LLM-influenced, context is set by the backend for one run.
"""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Annotated, Any, Literal, TypedDict

from langchain_core.messages import AnyMessage
from langgraph.graph.message import add_messages
from pydantic import BaseModel, Field, model_validator

from app.core.llm import LLMClient
from app.security.access import User
from app.tools.gateway import ToolGateway


@dataclass(frozen=True)
class GraphContext:
    """Read-only per-run context. Set by the backend; nodes can read it, the LLM cannot."""

    user: User
    gateway: ToolGateway
    llm: LLMClient | None  # None when the LLM could not be created: nodes fall back
    # Rate limiter hook: charge extra cost (e.g. an RLM run). Returns False when over the limit.
    charge_extra: Callable[[float], bool] | None = None


Route = Literal["retrieval", "research", "respond"]
Outcome = Literal["answer", "clarify", "restricted", "blocked", "rate_limited"]


class State(TypedDict, total=False):
    # ---- session (kept across turns by the checkpointer) ----
    messages: Annotated[list[AnyMessage], add_messages]
    summary: str
    saved_findings: list[dict[str, Any]]
    # ---- per question (reset by guard_input at the start of every turn) ----
    question: str
    plan: dict[str, Any] | None  # supervisor output: intent, search_query, filters, clarification
    tasks: list[str]
    current_task: str | None
    route: Route | None
    outcome: Outcome | None
    evidence: list[dict[str, Any]]  # chunk ids + short snippets, never whole documents
    findings: list[dict[str, Any]]  # validated agent outputs, in order
    coverage: Literal["success", "partial", "failed"] | None
    unresolved: list[str]
    errors: list[str]
    step_count: int
    retry_count: int
    draft_answer: str
    validation_result: dict[str, Any] | None  # step 6
    research_result: dict[str, Any] | None  # RLM output: per-document findings, counts, coverage
    validation_attempts: int
    validation_feedback: str | None  # problems from the last validation, for the one retry


def reset_question_state(question: str) -> dict[str, Any]:
    return {
        "question": question, "plan": None, "tasks": [], "current_task": None, "route": None,
        "outcome": None, "evidence": [], "findings": [], "coverage": None, "unresolved": [],
        "errors": [], "step_count": 0, "retry_count": 0, "draft_answer": "",
        "validation_result": None, "research_result": None, "validation_attempts": 0,
        "validation_feedback": None,
    }


class AgentOutput(BaseModel):
    """What every agent returns. Validated in code, so a malformed result cannot slip through.

    `failed` means the agent could not do its job (e.g. the search service was down).
    It never means "nothing found": that is `success` with empty results.
    """

    agent: str
    status: Literal["success", "partial", "failed"]
    results: list[dict[str, Any]] = Field(default_factory=list)
    evidence_ids: list[str] = Field(default_factory=list)
    errors: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def _consistent(self) -> AgentOutput:
        if self.status == "failed" and not self.errors:
            raise ValueError("a failed agent must say why")
        if self.status == "failed" and self.evidence_ids:
            raise ValueError("a failed agent cannot carry evidence")
        return self
