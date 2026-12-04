"""P5 — Per-provider circuit-breaker tests.

Locks three invariants for the per-provider health check:

  1. The breaker is OFF by default — legacy runs (no provider emit
     calls, no env flag) must not trip it.
  2. Once the per-provider check is enabled AND a tracked provider
     exceeds the rolling failure-rate threshold over the minimum
     observation window, the breaker trips with an actionable reason.
  3. The escape hatch ``REOS_CIRCUIT_BREAKER_DISABLE=1`` still keeps the
     pipeline going even with the per-provider check tripping —
     verdicts come back with ``abort=False`` and the escape-hatch note.
"""
from __future__ import annotations

from pathlib import Path

import pytest

from src.runtime.circuit_breaker import (
    CircuitBreakerInput,
    CognitiveCircuitBreaker,
)
from src.runtime.provider_health_emitter import (
    get_provider_health_emitter,
    reset_provider_health_emitter,
)


@pytest.fixture(autouse=True)
def _fresh_emitter():
    """Each test starts with a clean rolling state."""
    reset_provider_health_emitter()
    yield
    reset_provider_health_emitter()


def _inputs(tmp_path: Path) -> CircuitBreakerInput:
    return CircuitBreakerInput(
        approved_registry=tmp_path / "missing_approved.json",
        poi_registry=tmp_path / "missing_poi.json",
        business_context_registry=tmp_path / "missing_business.json",
    )


def test_provider_check_off_by_default(tmp_path, monkeypatch):
    """No env flag + no emits → no provider reasons."""
    monkeypatch.delenv("REOS_CIRCUIT_BREAKER_PROVIDER_CHECK", raising=False)
    breaker = CognitiveCircuitBreaker()
    # Even pretending a provider failed should not trip the breaker
    # because the check is disabled.
    emitter = get_provider_health_emitter()
    for _ in range(50):
        emitter.record_failure("brave")
    verdict = breaker.evaluate(_inputs(tmp_path))
    assert verdict.abort is False
    assert not any("provider_health" in r for r in verdict.reasons)


def test_provider_check_trips_on_high_failure_rate(tmp_path, monkeypatch):
    """Enabled check + 100% failures over the min observation window
    → breaker aborts with a provider_health reason."""
    monkeypatch.setenv("REOS_CIRCUIT_BREAKER_PROVIDER_CHECK", "1")
    monkeypatch.setenv("REOS_CIRCUIT_BREAKER_PROVIDER_MIN_OBSERVATIONS", "5")
    monkeypatch.setenv("REOS_CIRCUIT_BREAKER_MAX_PROVIDER_FAILURE_RATE", "0.5")
    breaker = CognitiveCircuitBreaker()
    emitter = get_provider_health_emitter()
    # 10 failures on Brave, beyond the min-observation gate.
    for _ in range(10):
        emitter.record_failure("brave")
    # And 10 healthy successes on the other tracked providers so they
    # don't also trip and we can be sure Brave is the one that aborts.
    for provider in ("brightdata", "overpass", "sentinel"):
        for _ in range(10):
            emitter.record_success(provider)

    verdict = breaker.evaluate(_inputs(tmp_path))
    assert verdict.abort is True
    assert verdict.severity == "critical"
    brave_reasons = [r for r in verdict.reasons if "brave" in r.lower()]
    assert brave_reasons, f"expected a brave provider reason; got {verdict.reasons}"
    assert "failure_rate=100%" in brave_reasons[0]


def test_disabled_escape_hatch_overrides_provider_check(tmp_path, monkeypatch):
    """`REOS_CIRCUIT_BREAKER_DISABLE=1` lets the pipeline continue even
    when the per-provider check would otherwise abort."""
    monkeypatch.setenv("REOS_CIRCUIT_BREAKER_PROVIDER_CHECK", "1")
    monkeypatch.setenv("REOS_CIRCUIT_BREAKER_DISABLE", "1")
    monkeypatch.setenv("REOS_CIRCUIT_BREAKER_PROVIDER_MIN_OBSERVATIONS", "3")
    breaker = CognitiveCircuitBreaker()
    emitter = get_provider_health_emitter()
    for _ in range(10):
        emitter.record_failure("overpass")

    verdict = breaker.evaluate(_inputs(tmp_path))
    assert verdict.abort is False  # escape hatch overrides
    assert verdict.severity == "critical"
    assert "escape_hatch" in verdict.detail
