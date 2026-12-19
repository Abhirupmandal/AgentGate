"""In-process sliding-window rate limiter, keyed by API key id."""

from __future__ import annotations

import math
import threading
import time
from collections import deque
from collections.abc import Callable


def parse_rate_limit(text: str) -> tuple[int, float]:
    """Parse "60/10" (requests / window seconds). Raises ValueError on bad input."""
    parts = text.split("/")
    if len(parts) != 2:
        raise ValueError(f"rate limit must look like 'requests/window_seconds', got: {text!r}")
    try:
        limit = int(parts[0].strip())
        window = float(parts[1].strip())
    except ValueError as exc:
        raise ValueError(f"rate limit must look like 'requests/window_seconds', got: {text!r}") from exc
    if limit < 1 or window <= 0:
        raise ValueError(f"rate limit values must be positive, got: {text!r}")
    return limit, window


class SlidingWindowLimiter:
    def __init__(
        self, limit: int, window_seconds: float, clock: Callable[[], float] = time.monotonic
    ) -> None:
        if limit < 1 or window_seconds <= 0:
            raise ValueError("limit and window must be positive")
        self._limit = limit
        self._window = window_seconds
        self._clock = clock
        self._hits: dict[str, deque[float]] = {}
        self._lock = threading.Lock()

    def allow(self, key: str) -> tuple[bool, int]:
        """Record a hit for key. Returns (allowed, retry_after_seconds)."""
        now = self._clock()
        with self._lock:
            hits = self._hits.setdefault(key, deque())
            cutoff = now - self._window
            while hits and hits[0] <= cutoff:
                hits.popleft()
            if len(hits) >= self._limit:
                retry_after = max(1, math.ceil(hits[0] + self._window - now))
                return False, retry_after
            hits.append(now)
            return True, 0
