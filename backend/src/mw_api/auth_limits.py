"""Single-instance in-memory rate-limit and lockout trackers."""

from __future__ import annotations

import math
import threading
import time
from collections.abc import Callable

MAX_FAILED_ATTEMPTS = 5
LOCKOUT_WINDOW_SECONDS = 15 * 60


class SlidingWindowTracker:
    """Thread-safe in-memory per-key sliding-window attempt tracker."""

    def __init__(
        self,
        *,
        max_events: int,
        window_seconds: int,
        clock: Callable[[], float] | None = None,
    ) -> None:
        self._max_events = max_events
        self._window_seconds = window_seconds
        self._clock = clock or time.monotonic
        self._lock = threading.Lock()
        self._events: dict[str, list[float]] = {}

    def _prune(self, key: str, now: float) -> list[float]:
        cutoff = now - self._window_seconds
        recent = [ts for ts in self._events.get(key, []) if ts > cutoff]
        if recent:
            self._events[key] = recent
        else:
            self._events.pop(key, None)
        return recent

    def check_limited(self, key: str) -> int | None:
        """Return Retry-After seconds if key reached max_events, else None."""
        with self._lock:
            now = self._clock()
            recent = self._prune(key, now)
            if len(recent) >= self._max_events:
                remaining = recent[0] + self._window_seconds - now
                return max(1, math.ceil(remaining))
            return None

    def record(self, key: str) -> None:
        """Record an event timestamp for key."""
        with self._lock:
            now = self._clock()
            recent = self._prune(key, now)
            recent.append(now)
            self._events[key] = recent

    def clear(self, key: str) -> None:
        """Clear recorded events for key."""
        with self._lock:
            self._events.pop(key, None)


class LoginLockoutTracker(SlidingWindowTracker):
    """Tracks per-username login failures (5 failures per 15 minutes)."""

    def __init__(
        self,
        *,
        max_failures: int = MAX_FAILED_ATTEMPTS,
        window_seconds: int = LOCKOUT_WINDOW_SECONDS,
        clock: Callable[[], float] | None = None,
    ) -> None:
        super().__init__(max_events=max_failures, window_seconds=window_seconds, clock=clock)

    def check_locked(self, username: str) -> int | None:
        """Return Retry-After seconds if locked, or None when allowed."""
        return self.check_limited(username)

    def record_failure(self, username: str) -> None:
        """Record a failed login attempt for username within the active window."""
        self.record(username)
