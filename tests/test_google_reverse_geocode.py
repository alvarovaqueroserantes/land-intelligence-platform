"""A4 — Google reverse-geocode land/country precision.

Hermetic: HTTP is faked via `httpx.Client` monkeypatch; no key/network/spend.
"""

from __future__ import annotations

from dataclasses import replace

import h3
import pytest

import src.agentic_layer.services.google_geocode as gg
from src.agentic_layer.services.google_geocode import GoogleReverseGeocoder
from src.runtime.swarm.conductor import SwarmConductor
from src.runtime.swarm.config import SwarmConfig
from src.runtime.swarm.region_sampler import RegionSampler, google_land_filter


class _Resp:
    def __init__(self, body):
        self._b = body

    def raise_for_status(self):
        return None

    def json(self):
        return self._b


def _fake_client_factory(counter: dict):
    """A fake httpx.Client: deep-Pacific lon (<= -130) → ocean; else BR (land)."""

    class _Client:
        def __init__(self, *a, **k):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def get(self, url, params=None):
            counter["n"] += 1
            lon = float((params or {}).get("latlng", "0,0").split(",")[1])
            if lon > -130:
                return _Resp(
                    {
                        "status": "OK",
                        "results": [
                            {
                                "address_components": [
                                    {"short_name": "BR", "types": ["country", "political"]}
                                ]
                            }
                        ],
                    }
                )
            return _Resp({"status": "ZERO_RESULTS", "results": []})

    return _Client


# ── geocoder ─────────────────────────────────────────────────────────────────


def test_geocoder_unavailable_without_key(monkeypatch, tmp_path):
    for k in ("GOOGLE_GEOCODING_API_KEY", "GOOGLE_PLACES_API_KEY", "GOOGLE_MAPS_API_KEY"):
        monkeypatch.delenv(k, raising=False)
    geo = GoogleReverseGeocoder(cache_path=tmp_path / "rev.json")
    assert geo.available() is False
    assert geo.country_of(10.0, 10.0) is None  # no key → no call, no crash


def test_geocoder_land_ocean_and_cache(monkeypatch, tmp_path):
    monkeypatch.setenv("GOOGLE_GEOCODING_API_KEY", "k")
    counter = {"n": 0}
    monkeypatch.setattr(gg.httpx, "Client", _fake_client_factory(counter))
    geo = GoogleReverseGeocoder(cache_path=tmp_path / "rev.json")
    assert geo.country_of(-15.6, -47.9) == "BR"  # land
    assert geo.country_of(-0.5, -140.0) is None  # ocean (lat<0 → ZERO_RESULTS)
    geo.country_of(-15.6, -47.9)  # cached → no new HTTP
    assert counter["n"] == 2


def test_geocoder_cache_persists(monkeypatch, tmp_path):
    monkeypatch.setenv("GOOGLE_GEOCODING_API_KEY", "k")
    counter = {"n": 0}
    monkeypatch.setattr(gg.httpx, "Client", _fake_client_factory(counter))
    GoogleReverseGeocoder(cache_path=tmp_path / "rev.json").country_of(20.0, 30.0)
    geo2 = GoogleReverseGeocoder(cache_path=tmp_path / "rev.json")  # reloads cache
    assert geo2.country_of(20.0, 30.0) == "BR"
    assert counter["n"] == 1  # second instance hit the persisted cache


def test_extract_iso2_parsing():
    assert GoogleReverseGeocoder._extract_iso2({"status": "ZERO_RESULTS", "results": []}) is None
    body = {
        "status": "OK",
        "results": [{"address_components": [{"short_name": "FR", "types": ["country"]}]}],
    }
    assert GoogleReverseGeocoder._extract_iso2(body) == "FR"


# ── land filter + sampler ─────────────────────────────────────────────────────


def test_google_land_filter_drops_offshore():
    lf = google_land_filter(lambda lat, lon: "BR" if lat < 0 else None)
    # São Paulo-ish → land → continent bucket
    assert lf(-23.5, -46.6) == "south_america"
    # northern point resolves to no country in this stub → dropped
    assert lf(40.0, -30.0) is None


def test_sampler_fills_country_from_resolver(tmp_path):
    cells = h3.cell_to_children(h3.get_res0_cells()[0], 2)[:3]
    s = RegionSampler(
        state_dir=tmp_path,
        continent_order=("alpha",),
        cells_by_continent={"alpha": cells},
        country_resolver=lambda lat, lon: "BR",
    )
    regions = s.next_regions(3)
    assert all(r.country_iso2 == "BR" for r in regions)


# ── conductor fallback ────────────────────────────────────────────────────────


class _KG:
    def get_hints_for_geography(self, *, country_iso2=None, asset_class=None):
        return []


def test_conductor_google_filter_falls_back_to_bbox_without_key(monkeypatch, tmp_path):
    for k in ("GOOGLE_GEOCODING_API_KEY", "GOOGLE_PLACES_API_KEY", "GOOGLE_MAPS_API_KEY"):
        monkeypatch.delenv(k, raising=False)
    cfg = replace(
        SwarmConfig(enabled=True, asset_classes=("industrial_land",), runtime_dir=tmp_path),
        region_source="global",
        region_batch=2,
        land_filter="google",  # requested, but no key → bbox fallback
    )
    cycle = SwarmConductor(cfg, kg_store=_KG()).run_cycle()
    assert cycle.cells_total == 2  # still produced regions via the bbox fallback


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(pytest.main([__file__, "-v"]))
