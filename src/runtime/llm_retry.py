"""Classified retry with exponential backoff + full jitter (Phase 2 — D-025).

Replaces the opaque LangChain ``max_retries`` (applied uniformly to every error,
no jitter) with an explicit policy:

  * retryable  — 408/409/425/429 + 5xx, timeouts, connection errors, "overloaded"
  * non-retryable — 4xx (auth/400/permission/invalid-request) → fail fast
  * unknown    — not retried (the breaker + provider fallback handle it)

Backoff is exponential with **full jitter** (AWS "Exponential Backoff and Jitter",
Brooker 2015): ``delay = uniform(0, min(max_delay, base * 2**attempt))`` — which
avoids the synchronized retry storms a fixed/无-jitter schedule causes under load.
``sleep``/``time``/``rand`` are injectable for deterministic tests.
"""
from __future__ import annotations

import os
import random
import time
from typing import Callable, TypeVar

T = TypeVar("T")

_RETRYABLE_MARKERS = (
    "rate limit", "rate_limit", "429", "overloaded", "503", "502", "504",
    "timeout", "timed out", "temporarily unavailable", "connection reset",
    "connection error", "econnreset", "read timeout", "service unavailable",
)
_NON_RETRYABLE_MARKERS = (
    "invalid api key", "authentication", "unauthorized", "401", "403",
    "permission", "invalid request", "invalid_request", "400",
    "model_not_found", "not found", "unsupported",
)


def _status_code(exc: BaseException) -> int | None:
    value = getattr(exc, "status_code", None)
    if isinstance(value, int):
        return value
    response = getattr(exc, "response", None)
    value = getattr(response, "status_code", None)
    return value if isinstance(value, int) else None


def is_retryable(exc: BaseException) -> bool:
    """Classify an exception. Status code wins; then message markers; then type."""
    status = _status_code(exc)
    if status is not None:
        if status in (408, 409, 425, 429) or 500 <= status < 600:
            return True
        if 400 <= status < 500:
            return False
    msg = str(exc).lower()
    if any(m in msg for m in _NON_RETRYABLE_MARKERS):
        return False
    if any(m in msg for m in _RETRYABLE_MARKERS):
        return True
    type_name = type(exc).__name__.lower()
    if "timeout" in type_name or "connection" in type_name:
        return True
    return False  # unknown → don't retry; let the breaker/fallback handle it


def retry_with_jitter(
    fn: Callable[[], T],
    *,
    max_attempts: int | None = None,
    base_delay: float = 0.5,
    max_delay: float = 8.0,
    deadline: float | None = None,
    sleep_fn: Callable[[float], None] = time.sleep,
    time_fn: Callable[[], float] = time.monotonic,
    rand_fn: Callable[[], float] = random.random,
) -> T:
    """Call ``fn`` with classified retry + full-jitter backoff.

    ``max_attempts`` defaults to ``REOS_LLM_MAX_RETRIES + 1`` (i.e. 1 retry by
    default). Non-retryable errors raise immediately; retryable errors back off
    until attempts or the optional overall ``deadline`` (seconds) is exhausted.
    """
    if max_attempts is None:
        max_attempts = int(os.getenv("REOS_LLM_MAX_RETRIES", "1") or "1") + 1
    max_attempts = max(1, max_attempts)
    start = time_fn()
    for attempt in range(max_attempts):
        try:
            return fn()
        except Exception as exc:
            if not is_retryable(exc) or attempt == max_attempts - 1:
                raise
            cap = min(max_delay, base_delay * (2 ** attempt))
            delay = rand_fn() * cap  # full jitter ∈ [0, cap)
            if deadline is not None and (time_fn() - start) + delay >= deadline:
                raise
            sleep_fn(delay)
    raise RuntimeError("retry_with_jitter: unreachable")  # pragma: no cover
