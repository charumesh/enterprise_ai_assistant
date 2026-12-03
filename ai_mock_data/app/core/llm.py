"""One small LLM interface. The provider and model come from config; Groq is the default.

Groq's free tier allows ~8k tokens per minute per model, so the client is rate-aware:
  - on 429 it waits for the server's `retry-after` (capped) and tries again, instead of failing;
  - connection errors and timeouts get a few retries with exponential backoff;
  - with a Budget, each call is checked against the run's token budget before it is sent
    and charged with the real usage afterwards.
Anything else, or running out of retries, raises LLMError.
"""
from __future__ import annotations

import asyncio
import json
import random
from typing import Any, Protocol

from langsmith import traceable

from app.core.budget import Budget, LimitReached
from app.core.config import Settings, get_settings
from app.core.errors import AppError
from app.core.logging import get_logger, log_event

logger = get_logger(__name__)

Message = dict[str, str]  # {"role": "system"|"user"|"assistant", "content": "..."}


class LLMError(AppError):
    """The LLM could not produce a usable reply."""


class LLMClient(Protocol):
    async def complete(self, messages: list[Message], *, max_tokens: int = 800, **opts: Any) -> str: ...

    async def complete_json(
        self, messages: list[Message], schema: dict[str, Any], name: str, *, max_tokens: int = 400,
        **opts: Any,
    ) -> dict[str, Any]: ...


def estimate_tokens(messages: list[Message], max_tokens: int) -> int:
    """Rough pre-call estimate (4 chars per token) used only for budget checks."""
    return sum(len(m["content"]) for m in messages) // 4 + max_tokens


def _retry_after_s(exc: Exception) -> float | None:
    headers = getattr(getattr(exc, "response", None), "headers", None) or {}
    for key, scale in (("retry-after-ms", 0.001), ("retry-after", 1.0)):
        try:
            if headers.get(key) is not None:
                return float(headers[key]) * scale
        except ValueError:
            continue
    return None


class GroqClient:
    def __init__(self, settings: Settings | None = None) -> None:
        from groq import AsyncGroq  # imported lazily so tests need no key

        self.s = settings or get_settings()
        if not self.s.llm_api_key:
            raise LLMError("GROQ_API_KEY is not set")
        # SDK retries off: we retry ourselves so the policy is visible and logged.
        self._client = AsyncGroq(api_key=self.s.llm_api_key, timeout=self.s.llm_timeout_s, max_retries=0)

    @traceable(run_type="llm", name="groq.complete")
    async def complete(self, messages: list[Message], *, max_tokens: int = 800, model: str | None = None,
                       budget: Budget | None = None, reasoning_effort: str | None = None) -> str:
        return await self._create(messages, max_tokens=max_tokens, model=model, budget=budget,
                                  reasoning_effort=reasoning_effort)

    @traceable(run_type="llm", name="groq.complete_json")
    async def complete_json(
        self, messages: list[Message], schema: dict[str, Any], name: str, *, max_tokens: int = 400,
        model: str | None = None, budget: Budget | None = None, reasoning_effort: str | None = None,
    ) -> dict[str, Any]:
        fmt = {"type": "json_schema", "json_schema": {"name": name, "schema": schema}}
        text = await self._create(messages, max_tokens=max_tokens, model=model, budget=budget,
                                  reasoning_effort=reasoning_effort, response_format=fmt)
        try:
            return json.loads(text)
        except json.JSONDecodeError as exc:
            raise LLMError("LLM returned invalid JSON") from exc

    async def _create(self, messages: list[Message], *, max_tokens: int, model: str | None,
                      budget: Budget | None, reasoning_effort: str | None, **kwargs: Any) -> str:
        from groq import APIConnectionError, APIStatusError, RateLimitError

        model = model or self.s.llm_model
        if reasoning_effort:
            kwargs["reasoning_effort"] = reasoning_effort
        if budget:
            budget.check_tokens(estimate_tokens(messages, max_tokens))
        conn_failures = rate_waits = 0
        while True:  # bounded by the two retry counters below
            try:
                resp = await self._client.chat.completions.create(
                    model=model, messages=messages, temperature=0, max_tokens=max_tokens, **kwargs)
                return self._content(resp, model, budget)
            except RateLimitError as exc:
                rate_waits += 1
                if rate_waits > self.s.llm_rate_limit_retries:
                    raise LLMError("LLM rate limit: retries exhausted") from exc
                await self._wait(_retry_after_s(exc) or 2.0 ** min(rate_waits, 5), "rate_limited", budget)
            except APIConnectionError as exc:  # includes timeouts
                conn_failures += 1
                if conn_failures > self.s.llm_max_retries:
                    raise LLMError(f"LLM unavailable: {type(exc).__name__}") from exc
                await self._wait(2.0 ** conn_failures + random.random(), type(exc).__name__, budget)
            except APIStatusError as exc:
                raise LLMError(f"LLM error status {exc.status_code}") from exc

    def _content(self, resp: Any, model: str, budget: Budget | None) -> str:
        used = getattr(resp.usage, "total_tokens", 0) or 0
        if budget:
            budget.charge_tokens(used)
        content = resp.choices[0].message.content
        log_event(logger, "llm.call", model=model, tokens=used)
        if not content:
            raise LLMError("LLM returned an empty reply")
        return content

    async def _wait(self, seconds: float, reason: str, budget: Budget | None) -> None:
        delay = min(self.s.llm_max_wait_s, max(0.5, seconds))
        if budget and delay >= budget.remaining_s():
            raise LimitReached("time", "would exceed the run's time limit while waiting for the LLM")
        log_event(logger, "llm.wait", 30, reason=reason, delay_s=round(delay, 1))
        await asyncio.sleep(delay)


def get_llm(settings: Settings | None = None) -> LLMClient:
    s = settings or get_settings()
    if s.llm_provider == "groq":
        return GroqClient(s)
    raise LLMError(f"unsupported LLM provider {s.llm_provider!r}")
