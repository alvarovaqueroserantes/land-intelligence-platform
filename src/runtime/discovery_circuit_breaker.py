"""Live discovery circuit breaker — per-run, per-provider failure-rate abort.

The cognitive breaker in :mod:`src.runtime.circuit_breaker` runs *once* (between
Phase 1.3 and 1.4 of the legacy pipeline) over on-disk registry files. The
LandIntel 5-step Discovery DAG (``LandDiscoveryOrchestrator``) needed something
different: a breaker that watches the *live run itself* and aborts cleanly when a
discovery provider (Brave / Tavily / Google / Sentinel / the discovery LLM)
starts failing in a tight loop — before the run burns the rest of its budget on
calls that will keep failing.

The legacy silent-zero-result incident (a provider returning HTTP 200 with no data
for ~1.5h) is the cautionary tale: a per-run breaker that aborts on a sustained
failure-rate spike is the cheap insurance.

Design (mirrors :class:`src.runtime.circuit_breaker.CognitiveCircuitBreaker`):
  * Reads the process-wide rolling :class:`ProviderHealthEmitter` that
    ``LandStageAgent.call_with_budget`` feeds. Zero-call providers report
    ``failure_rate=0.0`` so a quiet provider never trips it.
  * For each tracked provider with at least ``min_observations`` calls in the
    rolling window, if its failure rate exceeds
    ``REOS_DISCOVERY_MAX_PROVIDER_FAILURE_RATE`` (default 0.5) the breaker
    returns ``trip=True`` with the offending providers in ``reasons``.
  * The orchestrator checks it *between stages*; a trip stops the DAG cleanly and
    flags the partial result (``circuit_breaker.tripped=True``) — it never
    raises, so the run still returns a structured, JSON-serialisable result.

Disabled by default OFF on an empty/offline run: with no provider calls the
emitter is empty, so ``evaluate`` always returns ``trip=False``. The check only
ever activates once real calls have happened and started failing — i.e. live
mode with keys. The escape hatch ``REOS_DISCOVERY_CIRCUIT_BREAKER_DISABLE=1``
turns the abort into a flagged warning (development only).
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Any


def _float_env(name: str, default: float) -> float:
    raw = os.getenv(name)
    if raw is None or not str(raw).strip():
        return default
    try:
        return float(raw)
    except ValueError:
        return default


def _int_env(name: str, default: int) -> int:
    raw = os.getenv(name)
    if raw is None or not str(raw).strip():
        return default
    try:
        return int(raw)
    except ValueError:
        return default


def _truthy_env(name: str) -> bool:
    return os.getenv(name, "0").strip().lower() in {"1", "true", "yes", "on", "enabled"}


@dataclass
class DiscoveryBreakerVerdict:
    """Verdict from :meth:`DiscoveryCircuitBreaker.evaluate`."""

    trip: bool
    reasons: list[str] = field(default_factory=list)
    detail: dict[str, Any] = field(default_factory=dict)
    disabled_escape_hatch: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "tripped": bool(self.trip),
            "reasons": list(self.reasons),
            "detail": dict(self.detail),
            "escapeHatch": bool(self.disabled_escape_hatch),
        }


class DiscoveryCircuitBreaker:
    """Per-run provider-failure-rate breaker for the LandIntel discovery DAG.

    Construct once per :class:`LandDiscoveryOrchestrator.run` and call
    :meth:`evaluate` after each stage. ``enabled`` defaults to ``True`` but the
    check is *inert* until providers have actually been called and started
    failing, so it never affects an empty/offline run.
    """

    def __init__(
        self,
        *,
        max_failure_rate: float | None = None,
        min_observations: int | None = None,
        enabled: bool | None = None,
    ) -> None:
        self.max_failure_rate = (
            float(max_failure_rate)
            if max_failure_rate is not None
            else _float_env("REOS_DISCOVERY_MAX_PROVIDER_FAILURE_RATE", 0.5)
        )
        # A short warm-up so a single early error in the first couple of calls of
        # a run can't trip the breaker.
        self.min_observations = (
            int(min_observations)
            if min_observations is not None
            else _int_env("REOS_DISCOVERY_PROVIDER_MIN_OBSERVATIONS", 4)
        )
        # The breaker is enabled by default but only ever activates on real,
        # sustained failures (see module docstring). An operator can hard-disable
        # the check entirely with REOS_DISCOVERY_CIRCUIT_BREAKER=0.
        if enabled is None:
            raw = os.getenv("REOS_DISCOVERY_CIRCUIT_BREAKER")
            enabled = True if raw is None else raw.strip().lower() in {"1", "true", "yes", "on"}
        self.enabled = bool(enabled)
        self.disabled = _truthy_env("REOS_DISCOVERY_CIRCUIT_BREAKER_DISABLE")

    def evaluate(self) -> DiscoveryBreakerVerdict:
        """Read the rolling per-provider health and decide whether to abort.

        Never raises: any failure to read the emitter is treated as "no signal"
        (``trip=False``) so a telemetry problem can't take down a live run."""
        if not self.enabled:
            return DiscoveryBreakerVerdict(trip=False)
        try:
            from src.runtime.provider_health_emitter import (
                LANDINTEL_PROVIDERS,
                get_provider_health_emitter,
            )
        except Exception:  # noqa: BLE001 — telemetry optional
            return DiscoveryBreakerVerdict(trip=False)

        emitter = get_provider_health_emitter()
        reasons: list[str] = []
        offenders: dict[str, dict[str, Any]] = {}
        for provider in LANDINTEL_PROVIDERS:
            snap = emitter.snapshot(provider)
            if snap.total < self.min_observations:
                continue
            if snap.failure_rate > self.max_failure_rate:
                reasons.append(
                    f"provider[{provider}].failure_rate={snap.failure_rate:.0%} "
                    f"({snap.failures}/{snap.total}) over threshold "
                    f"{self.max_failure_rate:.0%}"
                )
                offenders[provider] = snap.to_dict()

        if not reasons:
            return DiscoveryBreakerVerdict(trip=False)

        detail = {
            "maxFailureRate": self.max_failure_rate,
            "minObservations": self.min_observations,
            "offenders": offenders,
        }
        if self.disabled:
            # Escape hatch: do not abort, but flag loudly.
            return DiscoveryBreakerVerdict(
                trip=False, reasons=reasons, detail=detail, disabled_escape_hatch=True
            )
        return DiscoveryBreakerVerdict(trip=True, reasons=reasons, detail=detail)


__all__ = ["DiscoveryCircuitBreaker", "DiscoveryBreakerVerdict"]
