"""Phase 2 — classified retry with jitter (D-025)."""
from __future__ import annotations

import pytest

from src.runtime.llm_retry import is_retryable, retry_with_jitter


class _HttpErr(Exception):
    def __init__(self, status_code: int) -> None:
        super().__init__(f"http {status_code}")
        self.status_code = status_code


# ── classification ────────────────────────────────────────────────────────


def test_status_code_classification() -> None:
    assert is_retryable(_HttpErr(429)) is True
    assert is_retryable(_HttpErr(503)) is True
    assert is_retryable(_HttpErr(400)) is False
    assert is_retryable(_HttpErr(401)) is False


def test_message_marker_classification() -> None:
    assert is_retryable(Exception("Rate limit exceeded, try again")) is True
    assert is_retryable(Exception("server overloaded")) is True
    assert is_retryable(Exception("Invalid API key")) is False
    assert is_retryable(Exception("totally novel error")) is False  # unknown → no retry


def test_exception_type_classification() -> None:
    assert is_retryable(TimeoutError("x")) is True
    assert is_retryable(ConnectionError("x")) is True


# ── retry loop ───────────────────────────────────────────────────────────


def test_retries_transient_then_succeeds() -> None:
    calls = {"n": 0}
    sleeps: list[float] = []

    def fn() -> str:
        calls["n"] += 1
        if calls["n"] < 3:
            raise _HttpErr(503)
        return "ok"

    out = retry_with_jitter(fn, max_attempts=5, sleep_fn=sleeps.append, rand_fn=lambda: 1.0)
    assert out == "ok"
    assert calls["n"] == 3
    assert len(sleeps) == 2  # two backoffs before the third (successful) attempt


def test_non_retryable_fails_fast_without_sleep() -> None:
    calls = {"n": 0}
    sleeps: list[float] = []

    def fn() -> str:
        calls["n"] += 1
        raise _HttpErr(400)

    with pytest.raises(_HttpErr):
        retry_with_jitter(fn, max_attempts=5, sleep_fn=sleeps.append)
    assert calls["n"] == 1      # no retry on a 400
    assert sleeps == []


def test_max_attempts_exhausted_raises_last() -> None:
    calls = {"n": 0}

    def fn() -> str:
        calls["n"] += 1
        raise _HttpErr(429)

    with pytest.raises(_HttpErr):
        retry_with_jitter(fn, max_attempts=3, sleep_fn=lambda _d: None, rand_fn=lambda: 0.0)
    assert calls["n"] == 3


def test_full_jitter_bounds() -> None:
    sleeps: list[float] = []

    def fn() -> str:
        raise _HttpErr(503)

    # rand=1.0 → delay == cap == min(max_delay, base*2**attempt)
    with pytest.raises(_HttpErr):
        retry_with_jitter(
            fn, max_attempts=3, base_delay=1.0, max_delay=10.0,
            sleep_fn=sleeps.append, rand_fn=lambda: 1.0,
        )
    assert sleeps == [1.0, 2.0]  # caps for attempts 0 and 1


def test_deadline_stops_early() -> None:
    t = {"now": 0.0}

    def clock() -> float:
        return t["now"]

    def fn() -> str:
        raise _HttpErr(503)

    # deadline 0.1s; first backoff cap (base 1.0) already exceeds it → raise, no sleep
    with pytest.raises(_HttpErr):
        retry_with_jitter(
            fn, max_attempts=5, base_delay=1.0, deadline=0.1,
            sleep_fn=lambda _d: None, time_fn=clock, rand_fn=lambda: 1.0,
        )
