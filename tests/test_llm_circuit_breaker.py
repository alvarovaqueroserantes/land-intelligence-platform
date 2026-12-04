"""Phase 2 — LLM circuit breaker with half-open recovery (D-024)."""
from __future__ import annotations

from src.runtime.llm_circuit_breaker import (
    LLMCircuitBreaker,
    get_llm_breaker,
    reset_llm_breakers,
)


class _Clock:
    def __init__(self) -> None:
        self.t = 1000.0

    def __call__(self) -> float:
        return self.t

    def advance(self, dt: float) -> None:
        self.t += dt


def _breaker(clock: _Clock, *, threshold: int = 3, recovery: float = 60.0) -> LLMCircuitBreaker:
    return LLMCircuitBreaker(failure_threshold=threshold, recovery_timeout=recovery, time_fn=clock)


def test_closed_until_threshold() -> None:
    clock = _Clock()
    b = _breaker(clock, threshold=3)
    assert b.allow() is True
    assert b.record_failure() is False  # 1
    assert b.record_failure() is False  # 2
    assert b.allow() is True            # still closed at 2 < 3
    assert b.record_failure() is True   # 3 → opens (transition returns True)
    assert b.state == "open"
    assert b.allow() is False           # open → blocked


def test_success_resets_failures() -> None:
    clock = _Clock()
    b = _breaker(clock, threshold=3)
    b.record_failure()
    b.record_failure()
    b.record_success()
    assert b.state == "closed"
    assert b.record_failure() is False  # counter reset → 1, not 3
    assert b.allow() is True


def test_half_open_recovery_then_close() -> None:
    clock = _Clock()
    b = _breaker(clock, threshold=2, recovery=60.0)
    b.record_failure()
    assert b.record_failure() is True   # opens
    assert b.allow() is False           # within cooldown → blocked
    clock.advance(60.0)
    assert b.allow() is True            # cooldown elapsed → half-open probe allowed
    assert b.state == "half_open"
    b.record_success()                  # probe ok → closed
    assert b.state == "closed"
    assert b.allow() is True


def test_half_open_probe_failure_reopens() -> None:
    clock = _Clock()
    b = _breaker(clock, threshold=1, recovery=30.0)
    assert b.record_failure() is True   # opens immediately (threshold 1)
    clock.advance(30.0)
    assert b.allow() is True            # half-open probe
    assert b.record_failure() is False  # probe failed → re-open (not a fresh transition)
    assert b.state == "open"
    assert b.allow() is False           # blocked again
    clock.advance(29.9)
    assert b.allow() is False           # timer reset on re-open
    clock.advance(0.1)
    assert b.allow() is True            # cooldown elapsed again


def test_registry_is_per_role_and_resettable() -> None:
    reset_llm_breakers()
    a = get_llm_breaker("reasoning")
    b = get_llm_breaker("reasoning")
    c = get_llm_breaker("polyglot")
    assert a is b           # same role → same breaker
    assert a is not c       # different role → different breaker
    reset_llm_breakers()
    assert get_llm_breaker("reasoning") is not a  # cleared
