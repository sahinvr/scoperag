"""Thread-safe IP sliding-window rate limiter and UTC daily LLM quota tracker."""

from __future__ import annotations

import math
import threading
import time
from collections import deque
from collections.abc import Callable
from datetime import UTC, date, datetime


class SlidingWindowRateLimiter:
    """In-memory per-IP sliding-window request limiter."""

    def __init__(
        self,
        limit_per_window: int,
        *,
        window_seconds: float = 60.0,
        max_buckets: int = 4096,
        clock: Callable[[], float] | None = None,
    ) -> None:
        if limit_per_window < 1:
            raise ValueError(f"limit_per_window must be >= 1, got {limit_per_window}.")
        if window_seconds <= 0.0:
            raise ValueError(f"window_seconds must be > 0, got {window_seconds}.")
        if max_buckets < 1:
            raise ValueError(f"max_buckets must be >= 1, got {max_buckets}.")
        self._limit = limit_per_window
        self._window = window_seconds
        self._max_buckets = max_buckets
        self._clock = clock or time.monotonic
        self._lock = threading.Lock()
        self._buckets: dict[str, deque[float]] = {}

    def check(self, key: str) -> tuple[bool, int]:
        """Record a hit for ``key`` if allowed; return ``(allowed, retry_after_seconds)``."""
        now = self._clock()
        cutoff = now - self._window
        with self._lock:
            bucket = self._buckets.get(key)
            if bucket is None:
                if len(self._buckets) >= self._max_buckets:
                    stale_keys = [
                        k for k, dq in self._buckets.items() if not dq or dq[-1] <= cutoff
                    ]
                    for stale in stale_keys:
                        del self._buckets[stale]
                while len(self._buckets) >= self._max_buckets:
                    oldest_key = next(iter(self._buckets))
                    del self._buckets[oldest_key]
                bucket = deque()
                self._buckets[key] = bucket

            while bucket and bucket[0] <= cutoff:
                bucket.popleft()

            if len(bucket) >= self._limit:
                retry_after = max(1, math.ceil((bucket[0] + self._window) - now))
                return (False, retry_after)

            bucket.append(now)

            # Opportunistically prune empty stale buckets when dictionary grows.
            if len(self._buckets) > min(1024, self._max_buckets):
                stale_keys = [k for k, dq in self._buckets.items() if not dq or dq[-1] <= cutoff]
                for stale in stale_keys:
                    del self._buckets[stale]

            return (True, 0)


class DailyQuotaTracker:
    """UTC-day request quota tracker protecting external LLM API budgets."""

    def __init__(
        self,
        daily_limit: int,
        *,
        date_provider: Callable[[], date] | None = None,
    ) -> None:
        if daily_limit < 0:
            raise ValueError(f"daily_limit must be >= 0, got {daily_limit}.")
        self._limit = daily_limit
        self._date_provider = date_provider or (lambda: datetime.now(UTC).date())
        self._lock = threading.Lock()
        self._day: date = self._date_provider()
        self._used: int = 0

    def _rollover_locked(self) -> None:
        today = self._date_provider()
        if today != self._day:
            self._day = today
            self._used = 0

    def try_consume(self) -> bool:
        """Attempt to consume 1 LLM call from today's UTC budget."""
        with self._lock:
            self._rollover_locked()
            if self._used >= self._limit:
                return False
            self._used += 1
            return True

    def remaining(self) -> int:
        """Return remaining LLM calls for the current UTC day."""
        with self._lock:
            self._rollover_locked()
            return max(0, self._limit - self._used)
