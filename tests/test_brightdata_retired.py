"""BrightData retirement (2026-06-04).

Verifies that BrightData is OFF by default — substituted by Google Places
(discovery) + Google Place Details (enrichment) + Overpass (free safety net),
with Brave kept for web evidence — and that it can be opted back in.
"""

from __future__ import annotations

import pytest

from src.agentic_layer.maps_provider import (
    BraveSearchProvider,
    BrightDataDatasetProvider,
    BrightDataMapsProvider,
    BrightDataPlacesEnrichmentProvider,
    OverpassMapsProvider,
    brightdata_retired,
)


def _set_bd_keys(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("REOS_BRIGHTDATA_API_KEY", "fake")
    monkeypatch.setenv("BRIGHTDATA_API_KEY", "fake")
    monkeypatch.setenv("REOS_BRIGHTDATA_ENRICHMENT_ENABLED", "true")


def test_retired_by_default_even_with_key(monkeypatch: pytest.MonkeyPatch):
    _set_bd_keys(monkeypatch)
    monkeypatch.delenv("REOS_BRIGHTDATA_ENABLED", raising=False)
    assert brightdata_retired() is True
    # All three BrightData providers report degraded despite a valid key.
    assert BrightDataMapsProvider().availability().status == "degraded"
    assert BrightDataDatasetProvider().availability().status == "degraded"
    assert BrightDataPlacesEnrichmentProvider().availability().status == "degraded"


def test_opt_in_restores_brightdata(monkeypatch: pytest.MonkeyPatch):
    _set_bd_keys(monkeypatch)
    monkeypatch.setenv("REOS_BRIGHTDATA_ENABLED", "1")
    assert brightdata_retired() is False
    assert BrightDataMapsProvider().availability().status == "ready"
    assert BrightDataDatasetProvider().availability().status == "ready"
    assert BrightDataPlacesEnrichmentProvider().availability().status == "ready"


def test_brave_and_overpass_unaffected_by_retirement(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delenv("REOS_BRIGHTDATA_ENABLED", raising=False)
    # Overpass is free → always ready, regardless of BrightData retirement.
    assert OverpassMapsProvider().availability().status == "ready"
    # Brave depends only on its own key — retirement must not touch it.
    monkeypatch.setenv("BRAVE_SEARCH_API_KEY", "brave-key")
    assert BraveSearchProvider().availability().status == "ready"


def test_discovery_cascade_is_google_then_overpass(monkeypatch: pytest.MonkeyPatch):
    """Default discovery cascade drops BrightData → [google_places, overpass]."""
    monkeypatch.delenv("REOS_BRIGHTDATA_ENABLED", raising=False)
    monkeypatch.setenv("GOOGLE_PLACES_API_KEY", "gk")
    monkeypatch.setenv("REOS_BRIGHTDATA_API_KEY", "bk")  # present but retired
    monkeypatch.setenv("BRIGHTDATA_API_KEY", "bk")
    monkeypatch.setenv("REOS_TESTING_MODE", "")
    monkeypatch.setenv("REOS_LANDINTEL_MAPS_PROVIDER", "auto")

    from src.agentic_layer.land_intel_agent import LandIntelAgent
    from src.agentic_layer.services.maps_provider_router import MapsProviderRouter

    chain = MapsProviderRouter(agent=LandIntelAgent()).candidate_chain()
    names = [getattr(p, "provider_name", type(p).__name__) for p in chain]
    assert names == ["google_places", "overpass_osm"]


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(pytest.main([__file__, "-v"]))
