"""Tests for the H3.A Sentinel-2 size proxy enricher."""
from __future__ import annotations

import os

import pytest

from types import SimpleNamespace

from src.agentic_layer.specialists.enrichers.sentinel2_size_enricher import (
    Sentinel2SizeEnricher,
    _footprint_ha_to_size_proxy,
)


def _stub_fetcher(monkeypatch, raw_payload: dict | None) -> None:
    """Replace the cached Sentinel-2 fetcher with one returning a fixed scene (or no scene)."""
    import src.agentic_layer.services.sentinel_fetcher as sentinel_fetcher

    class _Fetcher:
        def fetch(self, **_kwargs):
            if raw_payload is None:
                return None
            return SimpleNamespace(image_id="S2-TEST-001", captured_at=None, raw_payload=raw_payload)

    monkeypatch.setattr(sentinel_fetcher, "CachedSentinel2Fetcher", _Fetcher)


@pytest.fixture
def enricher(monkeypatch) -> Sentinel2SizeEnricher:
    monkeypatch.setenv("REOS_H3_SENTINEL_SIZE_PROXY", "true")
    return Sentinel2SizeEnricher()


# ── Footprint mapping ────────────────────────────────────────────────────────

def test_footprint_mapping_buckets():
    assert _footprint_ha_to_size_proxy(1.5)[0] == 15.0
    assert _footprint_ha_to_size_proxy(2.5)[0] == 30.0
    assert _footprint_ha_to_size_proxy(4.0)[0] == 45.0
    assert _footprint_ha_to_size_proxy(6.0)[0] == 60.0
    assert _footprint_ha_to_size_proxy(8.0)[0] == 75.0


def test_footprint_mapping_class_labels_distinct():
    labels = {_footprint_ha_to_size_proxy(x)[1] for x in (1.5, 2.5, 4.0, 6.0, 8.0)}
    assert len(labels) == 5


# ── No observed footprint → no proxy (a coordinate hash is not evidence) ────────

def test_no_scene_means_no_proxy(enricher, monkeypatch):
    _stub_fetcher(monkeypatch, None)
    assert enricher.lookup({"lat": 1.7393, "lon": 20.5, "category": "industrial_land"}) is None


def test_scene_without_a_footprint_area_means_no_proxy(enricher, monkeypatch):
    _stub_fetcher(monkeypatch, {"cloud_cover": 3.0})
    assert enricher.lookup({"lat": 1.7393, "lon": 20.5, "category": "industrial_land"}) is None


# ── Feature flag ─────────────────────────────────────────────────────────────

def test_disabled_by_default(monkeypatch):
    monkeypatch.delenv("REOS_H3_SENTINEL_SIZE_PROXY", raising=False)
    enr = Sentinel2SizeEnricher()
    proxy = enr.lookup({"lat": 1.7393, "lon": 20.5, "category": "industrial_land"})
    assert proxy is None


def test_explicit_enable_returns_proxy_from_an_observed_footprint(enricher, monkeypatch):
    _stub_fetcher(monkeypatch, {"footprint_ha": 4.0})
    proxy = enricher.lookup({"lat": 1.7393, "lon": 20.5, "category": "industrial_land"})
    assert proxy is not None
    assert proxy["size_proxy"] == 45.0
    assert proxy["footprint_ha"] == 4.0
    assert proxy["match_method"] == "satellite_size_proxy"
    assert proxy["scene_id"] == "S2-TEST-001"
    assert proxy["tier_override"] == "satellite_size_proxy"


# ── Candidate-supplied footprint short-circuits scene fetch ─────────────────

def test_candidate_supplied_footprint_used(enricher):
    candidate = {
        "lat": 1.0, "lon": 100.0, "category": "industrial_land",
        "sentinel2_footprint_ha": 6.5,
    }
    proxy = enricher.lookup(candidate)
    assert proxy is not None
    assert proxy["footprint_ha"] == 6.5
    # 6.5 ha → medium-large class (size proxy 60)
    assert proxy["size_proxy"] == 60.0


# ── Bad coords return None ──────────────────────────────────────────────────

def test_bad_coords_returns_none(enricher):
    assert enricher.lookup({"lat": None, "lon": None, "category": "industrial_land"}) is None
    assert enricher.lookup({"lat": "x", "lon": "y", "category": "industrial_land"}) is None


# ── S1 pack-driven construction ─────────────────────────────────────────────


def test_from_country_pack_picks_up_my_size_bands(monkeypatch):
    """`from_country_pack(MY)` must load the same 5 bands as the legacy
    default, so the pack-driven path produces identical output."""
    from src.agentic_layer.services.country_pack import (
        load_country_pack, reset_cache,
    )
    monkeypatch.setenv("REOS_H3_SENTINEL_SIZE_PROXY", "true")
    reset_cache()
    pack = load_country_pack("MY")
    pack_driven = Sentinel2SizeEnricher.from_country_pack(pack)
    assert len(pack_driven._size_bands) == 5
    assert pack_driven._size_bands[0] == (2.0, 15.0, "small (≤ 2 ha footprint)")
    assert pack_driven._size_bands[-1] == (999.0, 75.0, "large (≥ 7 ha)")
    assert pack_driven._ops_hr_per_month == 352.0
    reset_cache()


def test_from_country_pack_matches_legacy_on_same_candidate(monkeypatch):
    """Verdicts must be byte-equal under both code paths."""
    from src.agentic_layer.services.country_pack import (
        load_country_pack, reset_cache,
    )
    monkeypatch.setenv("REOS_H3_SENTINEL_SIZE_PROXY", "true")
    reset_cache()
    pack = load_country_pack("MY")

    legacy = Sentinel2SizeEnricher()
    pack_driven = Sentinel2SizeEnricher.from_country_pack(pack)
    candidate = {
        "lat": 1.7393, "lon": 20.5, "category": "industrial_land",
        "sentinel2_footprint_ha": 4.2,
    }

    legacy_proxy = legacy.lookup(candidate)
    pack_proxy = pack_driven.lookup(candidate)

    assert legacy_proxy["size_proxy"] == pack_proxy["size_proxy"]
    assert legacy_proxy["footprint_ha"] == pack_proxy["footprint_ha"]
    assert legacy_proxy["size_class"] == pack_proxy["size_class"]
    reset_cache()


def test_custom_size_bands_override():
    """Direct constructor accepts custom bands (for non-MY countries
    where the size mapping differs)."""
    custom_bands = ((3.0, 20.0, "small-custom"), (999.0, 80.0, "big-custom"))
    e = Sentinel2SizeEnricher(size_bands=custom_bands)
    assert _footprint_ha_to_size_proxy(2.5, custom_bands) == (20.0, "small-custom")
    assert _footprint_ha_to_size_proxy(10.0, custom_bands) == (80.0, "big-custom")
