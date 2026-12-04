"""Offline tests for Spec-1 Tier-1.1 — the live discovery circuit breaker.

No network, no API keys. Verifies:
  * ``DiscoveryCircuitBreaker`` trips when a provider's rolling failure rate
    exceeds the threshold (and stays inert for a quiet / offline run),
  * the breaker honours its escape hatch + master switch,
  * the orchestrator aborts the 5-stage DAG cleanly with a *flagged partial*
    result when a stubbed high-failure provider drives the rate over the line.
"""
from __future__ import annotations

import asyncio

import pytest

from src.runtime.discovery_circuit_breaker import DiscoveryCircuitBreaker
from src.runtime.provider_health_emitter import (
    get_provider_health_emitter,
    reset_provider_health_emitter,
)


@pytest.fixture(autouse=True)
def _fresh_emitter():
    reset_provider_health_emitter()
    yield
    reset_provider_health_emitter()


def _drive_failures(provider: str, *, failures: int, successes: int = 0) -> None:
    emitter = get_provider_health_emitter()
    for _ in range(successes):
        emitter.record_success(provider)
    for _ in range(failures):
        emitter.record_failure(provider)


def test_breaker_inert_when_no_calls():
    # Offline / empty run: no provider has been called ⇒ never trips.
    verdict = DiscoveryCircuitBreaker(min_observations=4).evaluate()
    assert verdict.trip is False
    assert verdict.reasons == []


def test_breaker_trips_on_high_failure_rate():
    _drive_failures("brave", failures=8, successes=0)  # 100% over 8 calls
    verdict = DiscoveryCircuitBreaker(max_failure_rate=0.5, min_observations=4).evaluate()
    assert verdict.trip is True
    assert any("brave" in r for r in verdict.reasons)
    assert verdict.to_dict()["tripped"] is True


def test_breaker_respects_warmup_min_observations():
    # 2 failures (100%) but below the min-observations warm-up ⇒ no trip.
    _drive_failures("google", failures=2)
    verdict = DiscoveryCircuitBreaker(max_failure_rate=0.5, min_observations=5).evaluate()
    assert verdict.trip is False


def test_breaker_does_not_trip_under_threshold():
    # 3 failures / 7 success = 30% failure rate, under the 50% line.
    _drive_failures("tavily", failures=3, successes=7)
    verdict = DiscoveryCircuitBreaker(max_failure_rate=0.5, min_observations=4).evaluate()
    assert verdict.trip is False


def test_breaker_escape_hatch_flags_without_tripping(monkeypatch):
    monkeypatch.setenv("REOS_DISCOVERY_CIRCUIT_BREAKER_DISABLE", "1")
    _drive_failures("sentinel", failures=8)
    verdict = DiscoveryCircuitBreaker(max_failure_rate=0.5, min_observations=4).evaluate()
    assert verdict.trip is False
    assert verdict.disabled_escape_hatch is True
    assert verdict.reasons  # still reports what it *would* have tripped on


def test_breaker_master_switch_off(monkeypatch):
    monkeypatch.setenv("REOS_DISCOVERY_CIRCUIT_BREAKER", "0")
    _drive_failures("brave", failures=8)
    verdict = DiscoveryCircuitBreaker(max_failure_rate=0.5, min_observations=4).evaluate()
    assert verdict.trip is False


def test_orchestrator_aborts_cleanly_with_flagged_partial(monkeypatch):
    """A stubbed Stage-1 that drives a provider's failure rate over the line
    makes the orchestrator abort the rest of the DAG and return a flagged,
    structured partial result (never raises)."""
    from src.agentic_layer.land_discovery_orchestrator import LandDiscoveryOrchestrator
    from src.runtime.provider_health_emitter import get_provider_health_emitter

    # Tight threshold + low warm-up so a few stubbed failures trip it.
    monkeypatch.setenv("REOS_DISCOVERY_MAX_PROVIDER_FAILURE_RATE", "0.5")
    monkeypatch.setenv("REOS_DISCOVERY_PROVIDER_MIN_OBSERVATIONS", "2")

    orch = LandDiscoveryOrchestrator()

    async def _failing_scout(state):
        emitter = get_provider_health_emitter()
        for _ in range(6):
            emitter.record_failure("brave")  # 100% failure on brave
        return {
            "predictive_anchors": [],
            "agent_reports": {
                "catalyst_scout": {"agent_name": "CatalystScoutAgent", "status": "ok", "summary": "stub"}
            },
        }

    # Replace Stage 1's execute with the failing stub (other stages untouched).
    monkeypatch.setattr(orch._catalyst_scout, "execute", _failing_scout)

    result = asyncio.run(
        orch.run(country_iso2="MY", region_label="Region A", asset_class="industrial_land", run_ref="cb-abort-1")
    )

    assert result["aborted"] is True
    assert result["circuit_breaker"]["tripped"] is True
    # Stage 1 ran, but the breaker tripped before the later stages.
    assert result["stage_status"].get("catalyst_scout") == "ok"
    assert "relational_kg_graft" not in result["stage_status"]
    # Structured + serialisable partial — the run never raised.
    assert "counts" in result and isinstance(result["errors"], list)
    assert any("circuit_breaker" in e for e in result["errors"])
