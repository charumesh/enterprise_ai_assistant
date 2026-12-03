"""A per-run budget shared by an RLM run and all its recursive sub-runs.

Every LLM call, helper call and sub-agent call is charged here. When a limit is reached,
LimitReached is raised; the RLM catches it and returns `partial` with what it did analyse.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

from app.core.config import Settings
from app.core.errors import AppError


class LimitReached(AppError):
    def __init__(self, limit: str, detail: str = "") -> None:
        super().__init__(f"{limit} limit reached{': ' + detail if detail else ''}")
        self.limit = limit


@dataclass
class Budget:
    max_tokens: int
    max_sub_calls: int
    max_helper_calls: int
    max_depth: int
    timeout_s: float
    started: float = field(default_factory=time.monotonic)
    tokens_used: int = 0
    sub_calls: int = 0
    helper_calls: int = 0
    limits_hit: list[str] = field(default_factory=list)

    @classmethod
    def from_settings(cls, s: Settings) -> Budget:
        return cls(max_tokens=s.rlm_max_tokens, max_sub_calls=s.rlm_max_sub_calls,
                   max_helper_calls=s.rlm_max_helper_calls, max_depth=s.rlm_max_depth,
                   timeout_s=s.rlm_timeout_s)

    def remaining_s(self) -> float:
        return self.timeout_s - (time.monotonic() - self.started)

    def elapsed_s(self) -> float:
        return round(time.monotonic() - self.started, 1)

    def _hit(self, limit: str, detail: str) -> LimitReached:
        if limit not in self.limits_hit:
            self.limits_hit.append(limit)
        return LimitReached(limit, detail)

    def check_time(self) -> None:
        if self.remaining_s() <= 0:
            raise self._hit("time", f"{self.timeout_s:.0f}s")

    def check_tokens(self, estimate: int) -> None:
        """Refuse a call that would likely push the run over its token budget."""
        self.check_time()
        if self.tokens_used + estimate > self.max_tokens:
            raise self._hit("tokens", f"{self.tokens_used} used of {self.max_tokens}")

    def charge_tokens(self, used: int) -> None:
        self.tokens_used += used

    def count_sub_call(self) -> None:
        self.check_time()
        if self.sub_calls >= self.max_sub_calls:
            raise self._hit("sub_calls", f"{self.max_sub_calls}")
        self.sub_calls += 1

    def count_helper_call(self) -> None:
        self.check_time()
        if self.helper_calls >= self.max_helper_calls:
            raise self._hit("helper_calls", f"{self.max_helper_calls}")
        self.helper_calls += 1

    def snapshot(self) -> dict:
        return {"tokens_used": self.tokens_used, "sub_calls": self.sub_calls,
                "helper_calls": self.helper_calls, "elapsed_s": self.elapsed_s(),
                "limits_hit": list(self.limits_hit)}
