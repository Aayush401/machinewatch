"""Single-instance in-memory per-username login failure lockout tracker."""

from __future__ import annotations

import math
import threading
import time
from collections.abc import Callable

MAX_FAILED_ATTEMPTS = 5
LOCKOUT_WINDOW_SECONDS = 15 * 60


class LoginLockoutTracker:
    """Thread-safe in-memory tracker locking usernames after 5 failures in 15 minutes."""

    def __init__(
        self,
        *,
        max_failures: int = MAX_FAILED_ATTEMPTS,
        window_seconds: int = LOCKOUT_WINDOW_SECONDS,
        clock: Callable[[], float] | None = None,
    ) -> None:
        self._max_failures = max_failures
        self._window_seconds = window_seconds
        self._clock = clock or time.monotonic
        self._lock = threading.Lock()
        self._failures: dict[str, list[float]] = {}

    def _prune(self, username: str, now: float) -> list[float]:
        cutoff = now - self._window_seconds
        recent = [ts for ts in self._failures.get(username, []) if ts > cutoff]
        if recent:
            self._failures[username] = recent
        else:
            self._failures.pop(username, None)
        return recent

    def check_locked(self, username: str) -> int | None:
        """Return Retry-After seconds if locked, or None when allowed."""
        with self._lock:
            now = self._clock()
            recent = self._prune(username, now)
            if len(recent) >= self._max_failures:
                remaining = recent[0] + self._window_seconds - now
                return max(1, math.ceil(remaining))
            return None

    def record_failure(self, username: str) -> None:
        """Record a failed login attempt for username within the active window."""
        with self._lock:
            now = self._clock()
            recent = self._prune(username, now)
            recent.append(now)
            self._failures[username] = recent

    def clear(self, username: str) -> None:
        """Clear recorded failures for username on successful authentication."""
        with self._lock:
            self._failures.pop(username, None)
