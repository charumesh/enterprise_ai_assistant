"""Token bucket rate limiter, one bucket per user.

LIMITATION: in-memory and per process. With several API workers each has its own buckets, and a
restart resets them. A shared store (e.g. Redis) would be needed for a real deployment.

Every chat request costs 1. A request the supervisor routes to the RLM costs `rlm_extra` more,
charged at that moment through GraphContext.charge_extra.
"""
from __future__ import annotations

import threading
import time
from dataclasses import dataclass


@dataclass
class _Bucket:
    tokens: float
    updated: float


class TokenBucketLimiter:
    def __init__(self, capacity: float, refill_per_s: float) -> None:
        self.capacity, self.refill = capacity, refill_per_s
        self._buckets: dict[str, _Bucket] = {}
        self._lock = threading.Lock()

    def _bucket(self, key: str, now: float) -> _Bucket:
        b = self._buckets.setdefault(key, _Bucket(self.capacity, now))
        b.tokens = min(self.capacity, b.tokens + (now - b.updated) * self.refill)
        b.updated = now
        return b

    def try_consume(self, key: str, cost: float = 1.0) -> tuple[bool, float]:
        """Returns (allowed, retry_after_seconds)."""
        with self._lock:
            now = time.monotonic()
            b = self._bucket(key, now)
            if b.tokens >= cost:
                b.tokens -= cost
                return True, 0.0
            return False, (cost - b.tokens) / self.refill if self.refill > 0 else 3600.0

    def remaining(self, key: str) -> float:
        with self._lock:
            return round(self._bucket(key, time.monotonic()).tokens, 2)
