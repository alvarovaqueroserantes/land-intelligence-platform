"""OpenAI budget guard — Phase 17.9-A.

When the agent's qualification path falls back to OpenAI (because Claude
is unreachable or has a depleted credit balance), the org-wide token-per-
minute ceiling (200k for the default tier) becomes the bottleneck. Run
20260511T162007Z hit ~40 consecutive 429s on `gpt-4.1-mini` because:

  • 956 candidates × ~25k tokens per batch call = 24M tokens needed
  • 8 concurrent workers × ~25k/call = 200k tokens in ~5 seconds → 429 storm
  • The Phase-17.8 probe-then-bulk heuristic missed it because the probe
    routed through Claude successfully (Claude rate limit is independent
    of OpenAI org TPM).

This guard provides a *thread-safe* sliding-window token rate limiter +
an adaptive degradation flag that any downstream caller can flip when it
sees a 429. Once degraded, callers should:

  1. Reduce batch size (10 → 4) — fewer candidates per call
  2. Shorter evidence prompts (1500 → 400 chars per facility)
  3. Lower concurrency (8 → 3 workers)
  4. Skip non-critical LLM work (e.g. GraphRAG triplet extraction)

Usage:

    guard = OpenAIBudgetGuard.instance()
    guard.acquire(estimated_tokens=25_000)  # blocks if budget would be exceeded
    # ... make OpenAI call ...
    if got_429:
        guard.mark_degraded(retry_after_seconds=6.0)
"""
from __future__ import annotations

import logging
import threading
import time

logger = logging.getLogger("OpenAIBudgetGuard")


class OpenAIBudgetGuard:
    """Thread-safe token rate limiter + degraded-state flag.

    The limiter implements a sliding 60-second window: it admits a call
    only if the projected token usage in the next 60 seconds would stay
    under `tokens_per_minute`. When the cap would be breached, the
    `acquire()` call SLEEPS until enough capacity has freed up.

    The degraded flag is a one-way switch: once any caller observes a
    429 or auth/credit failure, every subsequent caller can see
    `is_degraded() == True` and tighten its own batching / prompt size.
    """

    _instance: "OpenAIBudgetGuard | None" = None
    _instance_lock = threading.Lock()

    def __init__(self, *, tokens_per_minute: int = 180_000, window_seconds: int = 60) -> None:
        # Default 180k = 90% of the 200k org cap, leaving headroom for
        # other callers (qualification, GraphRAG, embeddings).
        self._cap = int(tokens_per_minute)
        self._window = int(window_seconds)
        self._lock = threading.Lock()
        # Each entry: (timestamp, tokens_used). Older than `window_seconds` gets pruned.
        self._usage: list[tuple[float, int]] = []
        self._degraded = False
        self._degraded_until: float = 0.0
        self._retry_after_seconds: float = 0.0

    @classmethod
    def instance(cls) -> "OpenAIBudgetGuard":
        """Process-wide singleton. Use this in production code paths."""
        if cls._instance is None:
            with cls._instance_lock:
                if cls._instance is None:
                    import os
                    cap = int(os.getenv("REOS_OPENAI_TOKENS_PER_MINUTE", "180000"))
                    cls._instance = cls(tokens_per_minute=cap)
        return cls._instance

    @classmethod
    def reset_for_tests(cls) -> None:
        """Wipe the singleton so each test starts clean."""
        with cls._instance_lock:
            cls._instance = None

    def _prune_old_usage(self, now: float) -> None:
        cutoff = now - self._window
        # Keep only entries inside the window.
        self._usage = [(ts, n) for ts, n in self._usage if ts >= cutoff]

    def current_usage(self) -> int:
        """Tokens charged in the trailing window."""
        with self._lock:
            self._prune_old_usage(time.monotonic())
            return sum(n for _, n in self._usage)

    def acquire(self, *, estimated_tokens: int, max_wait_seconds: float = 90.0) -> None:
        """Block until `estimated_tokens` will fit under the cap, then charge.

        Returns immediately if the cap would not be breached. Otherwise
        sleeps until enough older entries fall out of the window. If
        `max_wait_seconds` elapses without enough room, charges anyway
        (the caller still makes the call — it may still 429, but the
        run can't stall forever).
        """
        deadline = time.monotonic() + max_wait_seconds
        while True:
            now = time.monotonic()
            with self._lock:
                self._prune_old_usage(now)
                used = sum(n for _, n in self._usage)
                # Honor an explicit Retry-After window first.
                wait_for_degraded = max(0.0, self._degraded_until - now)
                projected = used + estimated_tokens
                if projected <= self._cap and wait_for_degraded == 0.0:
                    self._usage.append((now, estimated_tokens))
                    return
                # Calculate how long until the oldest entry ages out enough.
                if self._usage:
                    oldest_ts, _oldest_n = self._usage[0]
                    sleep_for = max(0.5, (oldest_ts + self._window) - now)
                else:
                    sleep_for = 1.0
                if wait_for_degraded:
                    sleep_for = max(sleep_for, wait_for_degraded)
                if now + sleep_for > deadline:
                    logger.warning(
                        "OpenAIBudgetGuard.acquire: max_wait exhausted "
                        "(used=%d, requested=%d, cap=%d) — charging anyway.",
                        used, estimated_tokens, self._cap,
                    )
                    self._usage.append((now, estimated_tokens))
                    return
            time.sleep(min(sleep_for, 5.0))

    def mark_degraded(self, *, retry_after_seconds: float = 6.0) -> None:
        """Flip the degraded flag. Callers can then shrink their batches."""
        with self._lock:
            self._degraded = True
            self._retry_after_seconds = max(self._retry_after_seconds, float(retry_after_seconds))
            self._degraded_until = max(
                self._degraded_until,
                time.monotonic() + float(retry_after_seconds),
            )
            logger.warning(
                "OpenAI budget guard ENGAGED: degraded mode for %.1fs (next call will pause).",
                retry_after_seconds,
            )

    def is_degraded(self) -> bool:
        """True if any caller has seen a 429 in this process."""
        with self._lock:
            return self._degraded

    def degraded_window_remaining(self) -> float:
        """How long the throttle window has left."""
        with self._lock:
            remaining = self._degraded_until - time.monotonic()
            return max(0.0, remaining)

    def reset(self) -> None:
        """Reset internal state. Tests + run boundaries only.

        WARNING: this wipes the cross-run token bucket. Under parallel
        runs this can mis-account a sibling run's token usage. Use
        `clear_degraded_flag()` from a per-run entrypoint instead.
        """
        with self._lock:
            self._usage.clear()
            self._degraded = False
            self._degraded_until = 0.0
            self._retry_after_seconds = 0.0

    def clear_degraded_flag(self) -> None:
        """Phase 17.12-B — soft-reset for parallel-safe entry.

        Clears the degraded flag and any cooldown timer so a NEW run
        starts with an open OpenAI lane, BUT preserves the sliding
        token-usage window. Other in-flight runs that are charging the
        same org-wide bucket keep their accounting intact.

        Use this from the per-run entrypoint (`build_maps_candidate_registry`)
        instead of `reset()`. The token-bucket entries age out naturally
        on the 60-second window.
        """
        with self._lock:
            self._degraded = False
            self._degraded_until = 0.0
            self._retry_after_seconds = 0.0


def estimate_tokens_for_qualify_batch(num_candidates: int, *, evidence_chars: int) -> int:
    """Rough token estimate for the qualifier system+user prompt.

    ~1 token per 4 chars of English (industry rule of thumb). System
    prompt is fixed ~600 chars, per-facility overhead ~250 chars + the
    evidence snippet. Final JSON output is ~600 chars per candidate.

    Used by callers BEFORE the LLM call so the budget guard can decide
    whether to pause.
    """
    system_chars = 800
    per_candidate_in = 250 + max(0, evidence_chars)
    per_candidate_out = 800
    total_chars = system_chars + num_candidates * (per_candidate_in + per_candidate_out)
    return max(500, total_chars // 4)
