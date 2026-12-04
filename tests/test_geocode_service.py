"""Phase 1 (G-02) — GeocodeService unit tests.

Locks the BrightData-primary cascade contract (operational decision, project
lead 2026-05-09):

  Tier 0  provider-native
  Tier 1  BrightData Dataset reverse-resolution (primary)
  Tier 2  BrightData Maps SERP (secondary)
  Tier 3  Overpass tag query (zero-cost)
  Tier 4  Google Places `Find Place from Text` (fallback)
  Tier 5  LLM-inferred (skipped in Phase 1)

All tests use deterministic in-memory mocks for the provider protocols — no
network calls. The cache is exercised against `tmp_path`.

Reference: docs-vault:docs/08-knowledge/wtb/improvement-plan/2026-05-09_sitescout-improvement-plan.md §8 G-02,
docs-vault:docs/08-knowledge/wtb/improvement-plan/2026-05-09_sitescout-implementation-phases.md §4 Phase 1.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from src.agentic_layer.services.geocode_service import (
    GeocodeCache,
    GeocodeResult,
    GeocodeService,
    _normalize_company,
    _token_set_ratio,
)


# ---------------------------------------------------------------------------
# Fakes
# ---------------------------------------------------------------------------


class _Availability:
    def __init__(self, status: str) -> None:
        self.status = status


class _FakeBrightDataDataset:
    """In-memory stand-in for BrightDataDatasetProvider."""

    def __init__(self, *, results: list[dict[str, Any]] | None = None, ready: bool = True) -> None:
        self.results = results or []
        self._ready = ready
        self.calls: list[dict[str, Any]] = []

    def availability(self) -> _Availability:
        return _Availability("ready" if self._ready else "degraded")

    def search_places(self, **kwargs: Any) -> dict[str, Any]:
        self.calls.append(kwargs)
        return {"candidates": list(self.results)}


class _FakeBrightDataMaps(_FakeBrightDataDataset):
    """Same protocol — Tier 2."""


class _FakeOverpass:
    def __init__(self, *, results: list[dict[str, Any]] | None = None) -> None:
        self.results = results or []
        self.calls: list[dict[str, Any]] = []

    def search_osm(self, **kwargs: Any) -> dict[str, Any]:
        self.calls.append(kwargs)
        return {"candidates": list(self.results)}


class _FakeGooglePlaces:
    def __init__(self, *, results: list[dict[str, Any]] | None = None, ready: bool = True) -> None:
        self.results = results or []
        self._ready = ready
        self.calls: list[dict[str, Any]] = []

    def availability(self) -> _Availability:
        return _Availability("ready" if self._ready else "degraded")

    def search_text(self, **kwargs: Any) -> dict[str, Any]:
        self.calls.append(kwargs)
        return {"candidates": list(self.results)}


def _bbox_builder(anchor: tuple[float, float], *, radius_km: float) -> dict[str, float]:
    lat, lon = anchor
    return {
        "north": lat + 0.5,
        "south": lat - 0.5,
        "east": lon + 0.5,
        "west": lon - 0.5,
    }


def _service(
    *,
    dataset: _FakeBrightDataDataset | None = None,
    maps: _FakeBrightDataMaps | None = None,
    overpass: _FakeOverpass | None = None,
    google_places: _FakeGooglePlaces | None = None,
    cache: GeocodeCache | None = None,
) -> GeocodeService:
    return GeocodeService(
        brightdata_dataset=dataset,
        brightdata_maps=maps,
        overpass=overpass,
        google_places=google_places,
        cache=cache,
        bbox_builder=_bbox_builder,
    )


def _listing(**overrides: Any) -> dict[str, Any]:
    base = {
        "source_id": "TEST-1",
        "name": "Acme Prime Land Mill",
        "address": "Lot 42, Jalan Example Site-Example Town, Example Site, Region A 81000",
        "district": "Example Site",
        "province": "Region A",
        "lat": None,
        "lon": None,
        "provider": "brave_search",
    }
    base.update(overrides)
    return base


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def test_normalize_company_strips_legal_suffixes() -> None:
    assert _normalize_company("Acme Prime Land Mill Ltd") == "acme prime land mill"
    assert _normalize_company("Beta Foods Pte Ltd") == "beta foods"
    assert _normalize_company("Gamma Berhad Co.") == "gamma"


def test_token_set_ratio_basic() -> None:
    assert _token_set_ratio("Acme Prime Land", "Acme Prime Land Mill") == pytest.approx(0.75)
    assert _token_set_ratio("Acme Prime Land", "Acme Prime Land") == 1.0
    assert _token_set_ratio("X", "Y") == 0.0
    assert _token_set_ratio("", "Y") == 0.0


# ---------------------------------------------------------------------------
# Tier 0 — provider-native
# ---------------------------------------------------------------------------


def test_tier_0_short_circuits_on_native_lat_lon() -> None:
    svc = _service(dataset=_FakeBrightDataDataset())
    listing = _listing(lat=10.16001, lon=20.55711, provider="brightdata_dataset")
    result = svc.geocode(listing=listing, anchor_lat=1.8, anchor_lon=20.65958, radius_km=50)
    assert result.succeeded()
    assert result.geocode_method == "provider_native"
    assert result.geocode_confidence == 1.0
    assert result.geocode_source == "brightdata_dataset"


# ---------------------------------------------------------------------------
# Tier 1 — BrightData Dataset (primary)
# ---------------------------------------------------------------------------


def test_tier_1_brightdata_dataset_resolves_with_high_confidence() -> None:
    dataset = _FakeBrightDataDataset(
        results=[
            {
                "title": "Acme Prime Land Mill Ltd",
                "latitude": 10.16001,
                "longitude": 20.55711,
                "address": "Lot 42, Jalan Example Site-Example Town",
                "place_id": "PLACE-ACME",
            }
        ]
    )
    svc = _service(dataset=dataset)
    result = svc.geocode(listing=_listing(), anchor_lat=1.8, anchor_lon=20.65958, radius_km=50)
    assert result.succeeded()
    assert result.geocode_source == "brightdata_dataset"
    assert result.geocode_method == "brightdata_dataset_lookup"
    assert 0.80 <= result.geocode_confidence <= 0.95
    assert result.place_id == "PLACE-ACME"
    assert dataset.calls, "Tier 1 must have invoked the BrightData Dataset provider"


def test_tier_1_skipped_when_dataset_degraded_falls_to_tier_2() -> None:
    dataset = _FakeBrightDataDataset(ready=False)  # not configured
    maps = _FakeBrightDataMaps(
        results=[
            {
                "title": "Acme Prime Land Mill",
                "latitude": 10.16001,
                "longitude": 20.55711,
                "address": "Example Site, Region A",
            }
        ]
    )
    svc = _service(dataset=dataset, maps=maps)
    result = svc.geocode(listing=_listing(), anchor_lat=1.8, anchor_lon=20.65958, radius_km=50)
    assert result.succeeded()
    assert result.geocode_method == "brightdata_serp_lookup"
    assert result.geocode_source == "brightdata_google_maps"
    assert dataset.calls == []
    assert maps.calls, "Tier 2 must have been reached"


def test_tier_1_low_score_falls_through() -> None:
    """A BrightData Dataset hit whose name does not fuzzy-match the candidate
    must NOT be promoted — we'd rather have an unset coordinate than a wrong one."""
    dataset = _FakeBrightDataDataset(
        results=[
            {
                "title": "Totally Unrelated Cafe",
                "latitude": 1.81,
                "longitude": 20.65958,
                "address": "Somewhere",
            }
        ]
    )
    svc = _service(dataset=dataset)
    result = svc.geocode(listing=_listing(), anchor_lat=1.8, anchor_lon=20.65958, radius_km=50)
    assert not result.succeeded()


# ---------------------------------------------------------------------------
# Tier 3 — Overpass (zero-cost)
# ---------------------------------------------------------------------------


def test_tier_3_overpass_resolves_when_brightdata_unavailable() -> None:
    overpass = _FakeOverpass(
        results=[
            {
                "name": "Acme Prime Land Mill",
                "latitude": 10.16001,
                "longitude": 20.55711,
            }
        ]
    )
    svc = _service(overpass=overpass)
    result = svc.geocode(listing=_listing(), anchor_lat=1.8, anchor_lon=20.65958, radius_km=50)
    assert result.succeeded()
    assert result.geocode_method == "overpass_lookup"
    assert result.geocode_source == "overpass_osm"
    assert 0.55 <= result.geocode_confidence <= 0.75


# ---------------------------------------------------------------------------
# Tier 4 — Google Places (fallback only)
# ---------------------------------------------------------------------------


def test_tier_4_google_places_only_reached_when_others_fail() -> None:
    """Operational invariant (project lead, 2026-05-09): Google Places must NOT
    fire when BrightData has resolved the candidate. This test ensures the
    cascade order is preserved."""
    dataset = _FakeBrightDataDataset(
        results=[
            {
                "title": "Acme Prime Land Mill",
                "latitude": 10.16001,
                "longitude": 20.55711,
                "place_id": "PLACE-ACME",
            }
        ]
    )
    google = _FakeGooglePlaces(results=[{"title": "Should-Not-Match", "latitude": 0.0, "longitude": 0.0}])
    svc = _service(dataset=dataset, google_places=google)
    result = svc.geocode(listing=_listing(), anchor_lat=1.8, anchor_lon=20.65958, radius_km=50)
    assert result.geocode_source == "brightdata_dataset"
    assert google.calls == [], "Google Places must not be called when BrightData succeeds"


def test_tier_4_google_places_fires_when_all_brightdata_paths_fail() -> None:
    google = _FakeGooglePlaces(
        results=[
            {
                "title": "Acme Prime Land Mill",
                "latitude": 10.16001,
                "longitude": 20.55711,
            }
        ]
    )
    svc = _service(google_places=google)
    result = svc.geocode(listing=_listing(), anchor_lat=1.8, anchor_lon=20.65958, radius_km=50)
    assert result.succeeded()
    assert result.geocode_method == "google_places_lookup"
    assert result.geocode_source == "google_places"


# ---------------------------------------------------------------------------
# Cache layer
# ---------------------------------------------------------------------------


def test_snapshot_cache_avoids_duplicate_brightdata_calls(tmp_path: Path) -> None:
    cache = GeocodeCache(cache_path=tmp_path / "geocode_cache.json")
    dataset = _FakeBrightDataDataset(
        results=[
            {
                "title": "Acme Prime Land Mill",
                "latitude": 10.16001,
                "longitude": 20.55711,
                "place_id": "PLACE-ACME",
            }
        ]
    )
    svc = _service(dataset=dataset, cache=cache)

    listing = _listing(source_id="DIFFERENT-1")
    svc.geocode(listing=listing, anchor_lat=1.8, anchor_lon=20.65958, radius_km=50)
    initial_calls = len(dataset.calls)
    assert initial_calls == 1, "First call must hit BrightData"

    # Second geocode against an identical keyword/anchor/radius — must hit cache.
    svc.geocode(
        listing=_listing(source_id="DIFFERENT-2"),
        anchor_lat=1.8,
        anchor_lon=20.65958,
        radius_km=50,
    )
    assert len(dataset.calls) == initial_calls, (
        "Second identical geocode must come from cache, not a fresh BrightData call."
    )


def test_place_id_memo_returns_instantly_on_subsequent_calls(tmp_path: Path) -> None:
    cache = GeocodeCache(cache_path=tmp_path / "geocode_cache.json")
    dataset = _FakeBrightDataDataset(
        results=[
            {
                "title": "Acme Prime Land Mill",
                "latitude": 10.16001,
                "longitude": 20.55711,
                "place_id": "PLACE-ACME",
            }
        ]
    )
    svc = _service(dataset=dataset, cache=cache)

    # First call writes the place_id memo.
    svc.geocode(
        listing=_listing(source_id="PLACE-ACME"),
        anchor_lat=1.8,
        anchor_lon=20.65958,
        radius_km=50,
    )
    cache_data = json.loads((tmp_path / "geocode_cache.json").read_text(encoding="utf-8"))
    assert "PLACE-ACME" in cache_data["place_id_cache"]

    # Subsequent call with the same source_id — must short-circuit on the memo.
    dataset.calls.clear()
    result = svc.geocode(
        listing=_listing(source_id="PLACE-ACME"),
        anchor_lat=1.8,
        anchor_lon=20.65958,
        radius_km=50,
    )
    assert result.succeeded()
    assert dataset.calls == [], "place-id memo must short-circuit before any provider call"


def test_cache_survives_corrupt_file(tmp_path: Path) -> None:
    cache_path = tmp_path / "geocode_cache.json"
    cache_path.write_text("not-json", encoding="utf-8")
    cache = GeocodeCache(cache_path=cache_path)
    # A corrupt cache must not brick the sweep; cache starts empty.
    assert cache.get_snapshot("any") is None
    assert cache.get_place("any") is None


# ---------------------------------------------------------------------------
# Cascade exhaustion — empty result rather than synthesized coordinates
# ---------------------------------------------------------------------------


def test_cascade_exhausted_returns_empty_result_with_attempts() -> None:
    svc = _service()  # no providers at all
    result = svc.geocode(listing=_listing(), anchor_lat=1.8, anchor_lon=20.65958, radius_km=50)
    assert isinstance(result, GeocodeResult)
    assert not result.succeeded()
    assert result.latitude is None and result.longitude is None
    # Every tier must have been tried (or recorded as skipped).
    methods_attempted = {entry.get("method") for entry in result.debug_attempts}
    assert "brightdata_dataset_lookup" in methods_attempted
    assert "brightdata_serp_lookup" in methods_attempted
    assert "overpass_lookup" in methods_attempted
    assert "google_places_lookup" in methods_attempted
    assert "llm_inferred" in methods_attempted


def test_no_keyword_short_circuits_to_empty_result() -> None:
    svc = _service(dataset=_FakeBrightDataDataset())
    result = svc.geocode(
        listing={"name": "", "address": "", "lat": None, "lon": None},
        anchor_lat=1.8,
        anchor_lon=20.65958,
        radius_km=50,
    )
    assert not result.succeeded()


# ---------------------------------------------------------------------------
# Confidence scaling
# ---------------------------------------------------------------------------


def test_confidence_scales_with_match_score() -> None:
    dataset_strong = _FakeBrightDataDataset(
        results=[
            {
                "title": "Acme Prime Land Mill",
                "latitude": 10.16001,
                "longitude": 20.55711,
            }
        ]
    )
    svc_strong = _service(dataset=dataset_strong)
    strong = svc_strong.geocode(listing=_listing(), anchor_lat=1.8, anchor_lon=20.65958, radius_km=50)

    dataset_weaker = _FakeBrightDataDataset(
        results=[
            {
                "title": "Acme Prime Land",  # one fewer matching token
                "latitude": 10.16001,
                "longitude": 20.55711,
            }
        ]
    )
    svc_weaker = _service(dataset=dataset_weaker)
    weaker = svc_weaker.geocode(listing=_listing(), anchor_lat=1.8, anchor_lon=20.65958, radius_km=50)

    assert strong.succeeded() and weaker.succeeded()
    assert strong.geocode_confidence >= weaker.geocode_confidence
