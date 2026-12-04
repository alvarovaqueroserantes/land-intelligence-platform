"""Universal OSM/Overpass cadastre adapter — offline unit tests (no network).

Proves the zero-config universal layer: any Overpass ``way`` with inline geometry
parses into a normalized CadastreParcel (boundary + area + land-use + OSM ref);
the smallest enclosing polygon is chosen over the big land-use block it sits in;
empty/malformed responses degrade to None; provenance is explicit (OpenStreetMap);
and the registry falls back to this adapter for any unconfigured country while a
configured authoritative source still wins. All fixtures are generic — no real
country, endpoint, or localized field name.
"""
from __future__ import annotations

import json

from src.agentic_layer.services.cadastre import adapter_for_country
from src.agentic_layer.services.cadastre.overpass import (
    OverpassCadastreAdapter,
    build_universal_osm_adapter,
)


def _way(osm_id: int, tags: dict, ring_lonlat: list[tuple[float, float]]) -> dict:
    return {
        "type": "way",
        "id": osm_id,
        "tags": tags,
        "geometry": [{"lat": lat, "lon": lon} for lon, lat in ring_lonlat],
    }


# A small (~40 m) residential plot fully inside a larger residential block; the
# query point sits in the small plot.
_SMALL = _way(
    1001,
    {"landuse": "residential", "ref:XX:parcel": "PLOT-A"},
    [(2.3500, 48.8560), (2.3504, 48.8560), (2.3504, 48.8563), (2.3500, 48.8563), (2.3500, 48.8560)],
)
_BIG = _way(
    1002,
    {"landuse": "residential"},
    [(2.3480, 48.8550), (2.3520, 48.8550), (2.3520, 48.8580), (2.3480, 48.8580), (2.3480, 48.8550)],
)


def test_resolve_picks_smallest_enclosing_and_maps_fields(monkeypatch):
    a = OverpassCadastreAdapter(endpoint="https://overpass.example/api")
    monkeypatch.setattr(a, "_fetch_overpass", lambda q: {"elements": [_BIG, _SMALL]})
    p = a.resolve_parcel(latitude=48.85615, longitude=2.3502)
    assert p is not None
    # The tight plot wins, not the enclosing block.
    assert p.cadastral_reference == "PLOT-A"  # cadastral ref tag preferred over osm id
    assert p.land_use == "residential"
    assert p.source_authority == "OpenStreetMap (Overpass)"
    assert p.area_sqm and 5 < p.area_sqm < 5000  # plausible small-plot area
    assert p.boundary_geojson and json.loads(p.boundary_geojson)["type"] == "Polygon"
    assert p.is_specific()  # ref + geometry → passes the strict-location gate
    assert p.owner_name is None  # OSM never asserts ownership


def test_reference_falls_back_to_osm_uri(monkeypatch):
    plain = _way(4242, {"landuse": "farmland"}, [
        (2.35, 48.856), (2.3505, 48.856), (2.3505, 48.8564), (2.35, 48.8564), (2.35, 48.856)
    ])
    a = OverpassCadastreAdapter(endpoint="https://overpass.example/api")
    monkeypatch.setattr(a, "_fetch_overpass", lambda q: {"elements": [plain]})
    p = a.resolve_parcel(latitude=48.8562, longitude=2.3502)
    assert p is not None
    assert p.cadastral_reference == "osm:way/4242"  # no ref tag → stable OSM URI
    assert p.land_use == "farmland"


def test_empty_and_malformed_degrade_to_none(monkeypatch):
    a = OverpassCadastreAdapter(endpoint="https://overpass.example/api")
    monkeypatch.setattr(a, "_fetch_overpass", lambda q: {"elements": []})
    assert a.resolve_parcel(latitude=1.0, longitude=2.0) is None
    monkeypatch.setattr(a, "_fetch_overpass", lambda q: None)  # circuit open / network
    assert a.resolve_parcel(latitude=1.0, longitude=2.0) is None
    # A way with too few vertices is not a polygon.
    bad = {"type": "way", "id": 7, "tags": {}, "geometry": [{"lat": 1, "lon": 2}]}
    monkeypatch.setattr(a, "_fetch_overpass", lambda q: {"elements": [bad]})
    assert a.resolve_parcel(latitude=1.0, longitude=2.0) is None


def test_oversized_district_block_is_not_a_parcel(monkeypatch):
    # A ~52 ha residential *district* — must be skipped, never snapped to.
    district = _way(
        9001,
        {"landuse": "residential"},
        [(4.90, 52.355), (4.92, 52.355), (4.92, 52.365), (4.90, 52.365), (4.90, 52.355)],
    )
    a = OverpassCadastreAdapter(endpoint="https://overpass.example/api")
    monkeypatch.setattr(a, "_fetch_overpass", lambda q: {"elements": [district]})
    assert a.resolve_parcel(latitude=52.360, longitude=4.910) is None  # no plot-sized polygon
    # A tighter ceiling still returns the small plot fixtures.
    a2 = OverpassCadastreAdapter(endpoint="https://x", params={"max_parcel_sqm": 10_000})
    monkeypatch.setattr(a2, "_fetch_overpass", lambda q: {"elements": [_BIG, _SMALL]})
    p = a2.resolve_parcel(latitude=48.85615, longitude=2.3502)
    assert p is not None and p.cadastral_reference == "PLOT-A"


def test_query_is_country_agnostic():
    a = OverpassCadastreAdapter(endpoint="https://overpass.example/api")
    q = a._build_query(12.34, 56.78)
    assert "way(around:" in q and "12.34" in q and "56.78" in q
    assert "landuse" in q  # general OSM land vocabulary, no country tokens


def test_registry_universal_fallback_for_unconfigured_country(monkeypatch):
    # No cadastre config anywhere → the universal OSM adapter serves the country.
    monkeypatch.setenv("REOS_CADASTRE_UNIVERSAL_OSM", "1")
    a = adapter_for_country({"country_iso2": "ZZ"})  # ZZ has no config
    assert isinstance(a, OverpassCadastreAdapter)
    # Opt out → None (authoritative-only mode), discovery still unblocked upstream.
    monkeypatch.setenv("REOS_CADASTRE_UNIVERSAL_OSM", "0")
    assert adapter_for_country({"country_iso2": "ZZ"}) is None


def test_registry_authoritative_config_wins_over_osm(monkeypatch):
    monkeypatch.setenv("REOS_CADASTRE_UNIVERSAL_OSM", "1")
    a = adapter_for_country(
        {"country_iso2": "ZZ", "cadastre": {"protocol": "inspire_wfs", "endpoint": "https://x/wfs"}}
    )
    # Configured authoritative source is preferred over the universal baseline.
    assert not isinstance(a, OverpassCadastreAdapter)
    assert a is not None and a.protocol == "inspire_wfs"


def test_builder_returns_zero_config_adapter():
    a = build_universal_osm_adapter()
    assert isinstance(a, OverpassCadastreAdapter)
    assert a.available()  # has an endpoint with no per-country config
    assert a.capabilities().get("ownership") is False  # OSM never asserts ownership
