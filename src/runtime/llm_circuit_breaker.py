"""Thread-safe LLM circuit breaker with half-open recovery (Phase 2 — D-024).

Replaces the previous module-global per-role *counter* that, once it hit the
failure threshold, skipped the Claude primary **for the entire process** with no
way back — so a brief transient blip permanently exiled Claude to the (costlier,
lower-quality) fallback. This is a proper Nygard breaker:

    closed ──(N consecutive failures)──▶ open
    open ──(after recovery_timeout)────▶ half_open  (allow one probe)
    half_open ──(probe succeeds)───────▶ closed
    half_open ──(probe fails)──────────▶ open  (reset the timer)

State is per-key (role), guarded by a lock so the concurrent qualify thread-pool
can't corrupt the counter. The clock is injectable for deterministic tests.
"""
from __future__ import annotations

import os
import threading
import time
from typing import Callable


class LLMCircuitBreaker:
    def __init__(
        self,
        *,
        failure_threshold: int = 3,
        recovery_timeout: float = 60.0,
        time_fn: Callable[[], float] = time.monotonic,
    ) -> None:
        self._threshold = max(1, int(failure_threshold))
        self._recovery = max(0.0, float(recovery_timeout))
        self._time = time_fn
        self._lock = threading.Lock()
        self._failures = 0
        self._state = "closed"  # "closed" | "open" | "half_open"
        self._opened_at = 0.0

    @property
    def state(self) -> str:
        with self._lock:
            return self._state

    def is_open(self) -> bool:
        return self.state == "open"

    def allow(self) -> bool:
        """True if a call may proceed. Transitions open→half_open after cooldown."""
        with self._lock:
            if self._state == "closed":
                return True
            if self._state == "open":
                if self._time() - self._opened_at >= self._recovery:
                    self._state = "half_open"
                    return True  # let a single probe through
                return False
            return True  # half_open: probe in flight

    def record_success(self) -> None:
        with self._lock:
            self._failures = 0
            self._state = "closed"

    def record_failure(self) -> bool:
        """Record a failure. Returns True iff this transitioned closed→open."""
        with self._lock:
            self._failures += 1
            if self._state == "half_open":
                # Probe failed → straight back to open, reset the recovery timer.
                self._state = "open"
                self._opened_at = self._time()
                return False
            if self._state == "closed" and self._failures >= self._threshold:
                self._state = "open"
                self._opened_at = self._time()
                return True
            return False


_REGISTRY_LOCK = threading.Lock()
_BREAKERS: dict[str, LLMCircuitBreaker] = {}


def _threshold_from_env() -> int:
    return max(1, int(os.getenv("REOS_CLAUDE_BREAKER_THRESHOLD", "3") or "3"))


def _cooldown_from_env() -> float:
    return max(0.0, float(os.getenv("REOS_CLAUDE_BREAKER_COOLDOWN_SECONDS", "60") or "60"))


def get_llm_breaker(role: str) -> LLMCircuitBreaker:
    """Process-wide breaker for `role` (created on first use)."""
    with _REGISTRY_LOCK:
        breaker = _BREAKERS.get(role)
        if breaker is None:
            breaker = LLMCircuitBreaker(
                failure_threshold=_threshold_from_env(),
                recovery_timeout=_cooldown_from_env(),
            )
            _BREAKERS[role] = breaker
        return breaker


def reset_llm_breakers() -> None:
    """Clear all breakers (used by tests)."""
    with _REGISTRY_LOCK:
        _BREAKERS.clear()
