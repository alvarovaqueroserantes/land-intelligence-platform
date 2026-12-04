"""P5 — Per-provider rolling-window health emitter.

A lightweight process-wide counter that providers (Brave, BrightData,
Overpass, Sentinel-2, …) flag every time they succeed or fail. The
:class:`CognitiveCircuitBreaker` reads these counters during its
pre-ALNS evaluation and aborts the run when any single provider's
failure rate over the rolling window exceeds
``REOS_CIRCUIT_BREAKER_MAX_PROVIDER_FAILURE_RATE`` (default 0.5).

**Locked-in P5 contract.**

  • Stateless to the caller — providers just call
    :func:`record_success` / :func:`record_failure`.
  • Process-wide singleton, thread-safe via a single lock.
  • Rolling window = last ``REOS_PROVIDER_HEALTH_WINDOW`` calls
    (default 50). Older calls fall off the deque.
  • Zero-call providers report ``failure_rate=0.0`` so a quiet
    provider never trips the breaker.

Mirrors the env-gating + telemetry pattern from
:mod:`src.agentic_layer.services.health_emitter` so operators only have
one mental model to keep.
"""
from __future__ import annotations

import os
import threading
from collections import deque
from dataclasses import dataclass
from typing import Iterable


_DEFAULT_WINDOW = 50


def _window_size() -> int:
    try:
        raw = int(os.getenv("REOS_PROVIDER_HEALTH_WINDOW", str(_DEFAULT_WINDOW)))
        return max(1, raw)
    except (TypeError, ValueError):
        return _DEFAULT_WINDOW


@dataclass(frozen=True)
class ProviderHealthSnapshot:
    """Read-only view of one provider's rolling state."""

    provider: str
    successes: int
    failures: int
    total: int
    failure_rate: float

    def to_dict(self) -> dict[str, object]:
        return {
            "provider": self.provider,
            "successes": int(self.successes),
            "failures": int(self.failures),
            "total": int(self.total),
            "failure_rate": round(float(self.failure_rate), 4),
        }


class ProviderHealthEmitter:
    """Per-provider rolling outcome buffer.

    Each entry in the per-provider deque is ``True`` for success or
    ``False`` for failure. The deque caps at ``_window_size()`` items;
    inserting at the front pops the oldest result so the buffer never
    grows.
    """

    def __init__(self, *, window: int | None = None) -> None:
        self._window = int(window) if window else _window_size()
        self._lock = threading.RLock()
        self._buckets: dict[str, deque[bool]] = {}

    @property
    def window(self) -> int:
        """The rolling-window size (max calls retained per provider)."""
        return self._window

    # ── Public surface ──────────────────────────────────────────────

    def record_success(self, provider: str) -> None:
        self._record(provider, ok=True)

    def record_failure(self, provider: str) -> None:
        self._record(provider, ok=False)

    def snapshot(self, provider: str) -> ProviderHealthSnapshot:
        with self._lock:
            bucket = self._buckets.get(provider)
            if not bucket:
                return ProviderHealthSnapshot(
                    provider=provider, successes=0, failures=0,
                    total=0, failure_rate=0.0,
                )
            successes = sum(1 for ok in bucket if ok)
            total = len(bucket)
            failures = total - successes
            rate = (failures / total) if total else 0.0
            return ProviderHealthSnapshot(
                provider=provider,
                successes=successes, failures=failures,
                total=total, failure_rate=rate,
            )

    def snapshots(self, providers: Iterable[str]) -> list[ProviderHealthSnapshot]:
        return [self.snapshot(p) for p in providers]

    def reset(self, provider: str | None = None) -> None:
        """Drop history for ``provider`` (or every provider when None)."""
        with self._lock:
            if provider is None:
                self._buckets.clear()
            else:
                self._buckets.pop(provider, None)

    # ── Internals ───────────────────────────────────────────────────

    def _record(self, provider: str, *, ok: bool) -> None:
        if not provider:
            return
        with self._lock:
            bucket = self._buckets.get(provider)
            if bucket is None:
                bucket = deque(maxlen=self._window)
                self._buckets[provider] = bucket
            bucket.append(bool(ok))


# ── Module-level singleton accessor ────────────────────────────────────────

_INSTANCE: ProviderHealthEmitter | None = None
_INSTANCE_LOCK = threading.Lock()


def get_provider_health_emitter() -> ProviderHealthEmitter:
    """Process-wide singleton accessor."""
    global _INSTANCE
    if _INSTANCE is None:
        with _INSTANCE_LOCK:
            if _INSTANCE is None:
                _INSTANCE = ProviderHealthEmitter()
    return _INSTANCE


def reset_provider_health_emitter() -> None:
    """Drop the singleton — used by tests so each test gets a fresh state."""
    global _INSTANCE
    with _INSTANCE_LOCK:
        _INSTANCE = None


# Canonical provider names used by the circuit-breaker checks. Providers
# emitting outcomes MUST use these exact tokens so the breaker can read
# them back.
TRACKED_PROVIDERS: tuple[str, ...] = (
    "brave",
    "brightdata",
    "overpass",
    "sentinel",
)

# Canonical provider tokens for the LandIntel 5-step discovery DAG. The
# live discovery circuit breaker (``DiscoveryCircuitBreaker``) reads these back
# from the same rolling emitter; ``LandStageAgent.call_with_budget`` records
# outcomes under these exact names. A provider that made zero calls reports
# ``failure_rate=0.0`` so a quiet provider never trips the breaker.
LANDINTEL_PROVIDERS: tuple[str, ...] = (
    "brave",
    "tavily",
    "google",
    "sentinel",
    "llm",
)

# Google geo-enrichment providers (post-discovery ``GoogleGeoEnricher`` pass, not
# part of the discovery DAG). They emit success/failure under these tokens and
# carry their own per-provider fast-fail circuit in
# ``src.agentic_layer.services.google_apis`` (a 403/401 hard-disables the provider
# for the process). Tracked here for cockpit/observability; intentionally NOT in
# ``LANDINTEL_PROVIDERS`` so a geo-enrich outage never aborts a discovery run.
GOOGLE_GEO_PROVIDERS: tuple[str, ...] = (
    "google_solar",
    "google_airquality",
    "google_elevation",
    "google_addressvalidation",
)
