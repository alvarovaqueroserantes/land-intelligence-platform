"""Phase 5 (G-09) — MapsProviderRouter facade tests.

Exercises the typed boundary against the live `LandIntelAgent`. The router
delegates to the agent's existing private methods, so any drift in those
methods (e.g. a Phase-N+ refactor that renames `_select_maps_provider`)
will surface here as a clean test failure.
"""
from __future__ import annotations

from typing import Any

import pytest

from src.agentic_layer.services.maps_provider_router import (
    MapsProviderRouter,
    ProviderHealth,
    RouteSelection,
)


def _no_keys(monkeypatch: pytest.MonkeyPatch) -> None:
    """Phase-0 lesson: empty-string the keys to defeat .env autoload."""
    for key in (
        "GOOGLE_MAPS_API_KEY",
        "GOOGLE_PLACES_API_KEY",
        "REOS_BRIGHTDATA_API_KEY",
        "BRIGHTDATA_API_KEY",
        "REOS_BRIGHTDATA_DATASET_API_KEY",
        "REOS_BRIGHTDATA_DATASET_ID",
        "BRIGHTDATA_DATASET_ID",
        "REOS_BRIGHTDATA_MAPS_ENDPOINT",
        "BRIGHTDATA_MAPS_ENDPOINT",
        "BRAVE_SEARCH_API_KEY",
    ):
        monkeypatch.setenv(key, "")
    monkeypatch.setenv("REOS_TESTING_MODE", "")
    monkeypatch.setenv("REOS_LANDINTEL_MAPS_PROVIDER", "auto")


def _agent():
    from src.agentic_layer.land_intel_agent import LandIntelAgent

    return LandIntelAgent()


# ---------------------------------------------------------------------------
# Construction + typed boundary
# ---------------------------------------------------------------------------


def test_router_constructs_with_agent_reference(monkeypatch: pytest.MonkeyPatch) -> None:
    _no_keys(monkeypatch)
    router = MapsProviderRouter(agent=_agent())
    assert router is not None
    assert isinstance(router.strategy, str)


def test_select_returns_typed_route_selection(monkeypatch: pytest.MonkeyPatch) -> None:
    _no_keys(monkeypatch)
    router = MapsProviderRouter(agent=_agent())
    selection = router.select()
    assert isinstance(selection, RouteSelection)
    assert selection.provider_name == "overpass_osm"  # only ready provider when no keys
    assert selection.strategy in {"auto", "google_places", "brightdata_google_maps", "brightdata_dataset"}
    assert "overpass_osm" in selection.chain_provider_names


def test_strategy_normalization_via_router(monkeypatch: pytest.MonkeyPatch) -> None:
    _no_keys(monkeypatch)
    router = MapsProviderRouter(agent=_agent())
    assert router.normalize_strategy("brightdata") == "brightdata_google_maps"
    assert router.normalize_strategy("brightdata_dataset") == "brightdata_dataset"
    assert router.normalize_strategy("google") == "google_places"
    assert router.normalize_strategy("unknown_token") == "auto"


# ---------------------------------------------------------------------------
# Cascade
# ---------------------------------------------------------------------------


def test_candidate_chain_returns_overpass_only_when_no_keys(monkeypatch: pytest.MonkeyPatch) -> None:
    _no_keys(monkeypatch)
    router = MapsProviderRouter(agent=_agent())
    chain = router.candidate_chain()
    names = [getattr(p, "provider_name", type(p).__name__) for p in chain]
    assert names == ["overpass_osm"]


def test_candidate_chain_in_testing_mode_is_overpass_only(monkeypatch: pytest.MonkeyPatch) -> None:
    _no_keys(monkeypatch)
    router = MapsProviderRouter(agent=_agent())
    chain = router.candidate_chain(testing_mode=True)
    assert len(chain) == 1
    assert getattr(chain[0], "provider_name", "") == "overpass_osm"


# ---------------------------------------------------------------------------
# Health
# ---------------------------------------------------------------------------


def test_health_snapshot_returns_typed_records(monkeypatch: pytest.MonkeyPatch) -> None:
    _no_keys(monkeypatch)
    router = MapsProviderRouter(agent=_agent())
    health = router.health_snapshot()
    assert health, "health_snapshot must return at least one record"
    for record in health:
        assert isinstance(record, ProviderHealth)
        assert record.provider
        assert record.status in {"ready", "degraded", "unknown"}


def test_health_snapshot_serializes_each_record(monkeypatch: pytest.MonkeyPatch) -> None:
    _no_keys(monkeypatch)
    router = MapsProviderRouter(agent=_agent())
    health = router.health_snapshot()
    assert all(isinstance(r.to_dict(), dict) for r in health)
    assert all({"provider", "configured", "status", "message", "strategy"} <= r.to_dict().keys() for r in health)


def test_health_snapshot_marks_unconfigured_providers_degraded(monkeypatch: pytest.MonkeyPatch) -> None:
    _no_keys(monkeypatch)
    router = MapsProviderRouter(agent=_agent())
    by_name = {r.provider: r for r in router.health_snapshot()}
    # Overpass needs no key → ready. The others are degraded under the no-keys fixture.
    assert by_name["overpass_osm"].status == "ready"
    assert by_name["google_places"].status == "degraded"
    assert by_name["brightdata_dataset"].status == "degraded"


# ---------------------------------------------------------------------------
# Convenience properties
# ---------------------------------------------------------------------------


def test_primary_provider_name_property(monkeypatch: pytest.MonkeyPatch) -> None:
    _no_keys(monkeypatch)
    router = MapsProviderRouter(agent=_agent())
    assert router.primary_provider_name == "overpass_osm"
