"""Step 12 — OSRM adapter + road-network freshness tests (Roadmap 1.2).

Covers:

  1. `resolve_road_network_refresh_days`: env-var resolution, clamping
  2. `RoadNetworkTileCache.check()`: MISSING / FRESH / STALE states +
     sidecar-driven aging (mtime independent)
  3. `mark_refreshed()` writes a usable sidecar
  4. `_cassette_key`: deterministic + sensitive to path/params
  5. `OSRMRouteClient` offline-safe defaults
  6. Cassette-replay of `route()` and `table()` against fixture files
  7. Cassette MISS → None (no live network call)
  8. Live-HTTP simulation via injected `httpx.Client` (no real OSRM)
  9. Defensive parsing: malformed payloads, missing fields, HTTP errors
"""
from __future__ import annotations

import json
import os
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import httpx
import pytest

from src.spatial_metric.osrm_adapter import (
    DEFAULT_REFRESH_DAYS,
    OSRMRoute,
    OSRMRouteClient,
    OSRMTable,
    RoadNetworkTileCache,
    TileFreshness,
    _cassette_key,
    resolve_osrm_cassette_dir,
    resolve_osrm_endpoint,
    resolve_road_network_refresh_days,
)


_FIXTURES = Path(__file__).parent / "fixtures" / "osrm"


# ── resolve_road_network_refresh_days ─────────────────────────────────────


def test_resolve_refresh_days_defaults_when_unset(monkeypatch):
    monkeypatch.delenv("REOS_ROAD_NETWORK_REFRESH_DAYS", raising=False)
    assert resolve_road_network_refresh_days() == DEFAULT_REFRESH_DAYS


def test_resolve_refresh_days_honours_env(monkeypatch):
    monkeypatch.setenv("REOS_ROAD_NETWORK_REFRESH_DAYS", "14")
    assert resolve_road_network_refresh_days() == 14


def test_resolve_refresh_days_clamps_to_at_least_one(monkeypatch):
    monkeypatch.setenv("REOS_ROAD_NETWORK_REFRESH_DAYS", "0")
    assert resolve_road_network_refresh_days() == 1
    monkeypatch.setenv("REOS_ROAD_NETWORK_REFRESH_DAYS", "-5")
    assert resolve_road_network_refresh_days() == 1


def test_resolve_refresh_days_invalid_returns_default(monkeypatch):
    monkeypatch.setenv("REOS_ROAD_NETWORK_REFRESH_DAYS", "garbage")
    assert resolve_road_network_refresh_days() == DEFAULT_REFRESH_DAYS


# ── resolve_osrm_endpoint / cassette_dir ──────────────────────────────────


def test_resolve_osrm_endpoint_returns_none_when_unset(monkeypatch):
    monkeypatch.delenv("REOS_OSRM_ENDPOINT", raising=False)
    assert resolve_osrm_endpoint() is None


def test_resolve_osrm_endpoint_honours_env(monkeypatch):
    monkeypatch.setenv("REOS_OSRM_ENDPOINT", "  http://localhost:5000  ")
    assert resolve_osrm_endpoint() == "http://localhost:5000"


def test_resolve_osrm_cassette_dir_returns_none_when_unset(monkeypatch):
    monkeypatch.delenv("REOS_OSRM_CASSETTE_DIR", raising=False)
    assert resolve_osrm_cassette_dir() is None


def test_resolve_osrm_cassette_dir_returns_none_when_missing(monkeypatch, tmp_path):
    monkeypatch.setenv("REOS_OSRM_CASSETTE_DIR", str(tmp_path / "nope"))
    assert resolve_osrm_cassette_dir() is None


def test_resolve_osrm_cassette_dir_returns_path_when_exists(monkeypatch, tmp_path):
    monkeypatch.setenv("REOS_OSRM_CASSETTE_DIR", str(tmp_path))
    assert resolve_osrm_cassette_dir() == tmp_path


# ── RoadNetworkTileCache ──────────────────────────────────────────────────


def test_tile_cache_missing_when_file_absent(tmp_path):
    cache = RoadNetworkTileCache(tile_path=tmp_path / "absent.osm", ttl_days=7)
    report = cache.check()
    assert report.status == TileFreshness.MISSING
    assert report.age_days is None
    assert "not found" in report.reason


def test_tile_cache_fresh_when_recently_created(tmp_path):
    path = tmp_path / "fresh.osm"
    path.write_text("<osm/>")
    cache = RoadNetworkTileCache(tile_path=path, ttl_days=7)
    report = cache.check()
    assert report.status == TileFreshness.FRESH
    assert report.age_days is not None and report.age_days < 1.0


def test_tile_cache_stale_when_older_than_ttl(tmp_path):
    """Force the mtime backwards and verify STALE verdict."""
    path = tmp_path / "stale.osm"
    path.write_text("<osm/>")
    # Set mtime to 30 days ago
    old_time = time.time() - 30 * 86400
    os.utime(path, (old_time, old_time))
    cache = RoadNetworkTileCache(tile_path=path, ttl_days=7)
    report = cache.check()
    assert report.status == TileFreshness.STALE
    assert report.age_days is not None
    assert report.age_days > 7
    assert "ttl 7" in report.reason


def test_tile_cache_uses_sidecar_when_present(tmp_path):
    """Sidecar timestamp wins over mtime — fresh sidecar → FRESH even on
    an old file."""
    path = tmp_path / "tile.osm"
    path.write_text("<osm/>")
    old_time = time.time() - 100 * 86400
    os.utime(path, (old_time, old_time))
    cache = RoadNetworkTileCache(tile_path=path, ttl_days=7)
    cache.mark_refreshed()  # writes "now" sidecar
    report = cache.check()
    assert report.status == TileFreshness.FRESH
    assert report.refreshed_at_iso is not None


def test_mark_refreshed_writes_sidecar(tmp_path):
    path = tmp_path / "tile.osm"
    path.write_text("<osm/>")
    cache = RoadNetworkTileCache(tile_path=path, ttl_days=7)
    cache.mark_refreshed()
    sidecar = cache.sidecar_path
    assert sidecar.exists()
    blob = json.loads(sidecar.read_text(encoding="utf-8"))
    assert "refreshed_at" in blob
    assert isinstance(blob.get("tile_size_bytes"), int)


def test_mark_refreshed_honours_explicit_iso(tmp_path):
    path = tmp_path / "tile.osm"
    path.write_text("<osm/>")
    cache = RoadNetworkTileCache(tile_path=path, ttl_days=7)
    cache.mark_refreshed(refreshed_at_iso="2020-01-01T00:00:00+00:00")
    blob = json.loads(cache.sidecar_path.read_text(encoding="utf-8"))
    assert blob["refreshed_at"] == "2020-01-01T00:00:00+00:00"


def test_tile_cache_stale_with_old_sidecar(tmp_path):
    """Sidecar from 30 days ago → STALE regardless of fresh mtime."""
    path = tmp_path / "tile.osm"
    path.write_text("<osm/>")
    cache = RoadNetworkTileCache(tile_path=path, ttl_days=7)
    old_iso = (datetime.now(timezone.utc) - timedelta(days=30)).isoformat()
    cache.mark_refreshed(refreshed_at_iso=old_iso)
    report = cache.check()
    assert report.status == TileFreshness.STALE


def test_tile_cache_corrupt_sidecar_falls_back_to_mtime(tmp_path):
    path = tmp_path / "tile.osm"
    path.write_text("<osm/>")
    cache = RoadNetworkTileCache(tile_path=path, ttl_days=7)
    cache.sidecar_path.write_text("not valid json", encoding="utf-8")
    report = cache.check()
    # File was just created → mtime is fresh
    assert report.status == TileFreshness.FRESH


def test_tile_cache_to_dict_serialises_cleanly(tmp_path):
    path = tmp_path / "tile.osm"
    path.write_text("<osm/>")
    cache = RoadNetworkTileCache(tile_path=path, ttl_days=7)
    report = cache.check()
    blob = report.to_dict()
    assert set(blob.keys()) == {"status", "path", "age_days", "ttl_days", "refreshed_at", "reason"}
    assert blob["status"] == "fresh"
    assert blob["ttl_days"] == 7


def test_tile_cache_respects_custom_ttl(tmp_path):
    path = tmp_path / "tile.osm"
    path.write_text("<osm/>")
    old_time = time.time() - 3 * 86400
    os.utime(path, (old_time, old_time))
    # ttl=1 → stale; ttl=7 → fresh
    assert RoadNetworkTileCache(tile_path=path, ttl_days=1).check().status == TileFreshness.STALE
    assert RoadNetworkTileCache(tile_path=path, ttl_days=7).check().status == TileFreshness.FRESH


# ── _cassette_key ─────────────────────────────────────────────────────────


def test_cassette_key_is_deterministic():
    a = _cassette_key(path="/route/v1/driving/0,0;1,1", params={"overview": "false"})
    b = _cassette_key(path="/route/v1/driving/0,0;1,1", params={"overview": "false"})
    assert a == b
    assert len(a) > 0


def test_cassette_key_param_order_is_irrelevant():
    a = _cassette_key(path="/x", params={"a": "1", "b": "2"})
    b = _cassette_key(path="/x", params={"b": "2", "a": "1"})
    assert a == b


def test_cassette_key_sensitive_to_path():
    a = _cassette_key(path="/route/v1/driving/0,0;1,1", params={})
    b = _cassette_key(path="/route/v1/driving/0,0;1,2", params={})
    assert a != b


def test_cassette_key_sensitive_to_params():
    a = _cassette_key(path="/x", params={"overview": "false"})
    b = _cassette_key(path="/x", params={"overview": "full"})
    assert a != b


# ── OSRMRouteClient offline / cassette dispatch ───────────────────────────


def test_client_is_not_ready_without_endpoint_or_cassette(monkeypatch):
    for key in ("REOS_OSRM_ENDPOINT", "REOS_OSRM_CASSETTE_DIR"):
        monkeypatch.delenv(key, raising=False)
    client = OSRMRouteClient()
    assert client.is_ready is False
    assert client.cassette_mode is False
    assert client.route(origin=(0, 0), destination=(1, 1)) is None
    assert client.table(sources=[(0, 0), (1, 1)]) is None


def test_client_is_ready_with_endpoint(monkeypatch):
    monkeypatch.delenv("REOS_OSRM_CASSETTE_DIR", raising=False)
    client = OSRMRouteClient(endpoint="http://localhost:5000")
    assert client.is_ready is True
    assert client.cassette_mode is False


def test_client_is_ready_with_cassette_dir(monkeypatch):
    monkeypatch.delenv("REOS_OSRM_ENDPOINT", raising=False)
    client = OSRMRouteClient(cassette_dir=_FIXTURES)
    assert client.is_ready is True
    assert client.cassette_mode is True


# ── Cassette-replay routes / tables ───────────────────────────────────────


def test_route_replays_from_cassette():
    client = OSRMRouteClient(cassette_dir=_FIXTURES)
    route = client.route(
        origin=(2.0, 21.07366),
        destination=(2.1, 103.1),
        overview="false",
    )
    assert isinstance(route, OSRMRoute)
    assert route.distance_m == pytest.approx(15234.5)
    assert route.duration_s == pytest.approx(1287.3)
    assert route.waypoint_count == 2


def test_table_replays_from_cassette():
    client = OSRMRouteClient(cassette_dir=_FIXTURES)
    table = client.table(
        sources=[(2.0, 21.07366), (2.1, 103.1), (2.2, 103.2)],
    )
    assert isinstance(table, OSRMTable)
    assert table.source_count == 3
    assert table.destination_count == 3
    assert table.distances_m[0][1] == pytest.approx(15234.5)
    assert table.durations_s[0][1] == pytest.approx(1287.3)


def test_cassette_miss_returns_none(tmp_path):
    """An empty cassette directory: the key doesn't exist → None
    (we do NOT silently fall through to the live endpoint)."""
    client = OSRMRouteClient(cassette_dir=tmp_path)
    assert client.route(origin=(99.0, 99.0), destination=(0, 0)) is None


def test_cassette_corrupt_file_returns_none(tmp_path):
    """A non-JSON cassette file → defensive parse → None."""
    key = _cassette_key(
        path="/route/v1/driving/21.073662,2.000000;103.100000,2.100000",
        params={"overview": "false", "alternatives": "false"},
    )
    (tmp_path / f"{key}.json").write_text("garbage {", encoding="utf-8")
    client = OSRMRouteClient(cassette_dir=tmp_path)
    assert client.route(origin=(2.0, 21.07366), destination=(2.1, 103.1)) is None


# ── Live HTTP simulation (injected httpx client) ──────────────────────────


def test_live_route_uses_injected_http_client():
    """When `http_client` is injected, cassettes are bypassed and the
    client makes a 'real' HTTP call — we wire `httpx.MockTransport` so
    the request never hits the network."""
    mock_response = {
        "code": "Ok",
        "routes": [{"distance": 9876.0, "duration": 500.0}],
        "waypoints": [{}, {}],
    }

    def _handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=mock_response)

    mock_client = httpx.Client(transport=httpx.MockTransport(_handler))
    client = OSRMRouteClient(endpoint="http://test", http_client=mock_client)
    route = client.route(origin=(2.0, 21.07366), destination=(2.1, 103.1))
    assert isinstance(route, OSRMRoute)
    assert route.distance_m == pytest.approx(9876.0)
    assert route.duration_s == pytest.approx(500.0)
    mock_client.close()


def test_live_route_returns_none_on_http_error():
    def _handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(500, text="OSRM down")

    mock_client = httpx.Client(transport=httpx.MockTransport(_handler))
    client = OSRMRouteClient(endpoint="http://test", http_client=mock_client)
    assert client.route(origin=(2.0, 21.07366), destination=(2.1, 103.1)) is None
    mock_client.close()


def test_live_table_with_separate_sources_and_destinations():
    captured: dict[str, str] = {}

    def _handler(request: httpx.Request) -> httpx.Response:
        captured["path"] = request.url.path
        captured["query"] = str(request.url.query)
        return httpx.Response(200, json={
            "code": "Ok",
            "distances": [[100.0, 200.0]],
            "durations": [[10.0, 20.0]],
        })

    mock_client = httpx.Client(transport=httpx.MockTransport(_handler))
    client = OSRMRouteClient(endpoint="http://test", http_client=mock_client)
    table = client.table(
        sources=[(2.0, 21.07366)],
        destinations=[(2.1, 103.1), (2.2, 103.2)],
    )
    assert isinstance(table, OSRMTable)
    assert table.source_count == 1
    assert table.destination_count == 2
    # Verify the query carries the documented sources/destinations params
    assert "sources=0" in captured["query"]
    assert "destinations=1%3B2" in captured["query"] or "destinations=1;2" in captured["query"]
    mock_client.close()


# ── Defensive parsing ────────────────────────────────────────────────────


def test_route_returns_none_on_empty_routes_array():
    def _handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"code": "NoRoute", "routes": []})

    mock_client = httpx.Client(transport=httpx.MockTransport(_handler))
    client = OSRMRouteClient(endpoint="http://test", http_client=mock_client)
    assert client.route(origin=(0, 0), destination=(1, 1)) is None
    mock_client.close()


def test_route_returns_none_on_malformed_payload():
    def _handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=["not", "a", "dict"])

    mock_client = httpx.Client(transport=httpx.MockTransport(_handler))
    client = OSRMRouteClient(endpoint="http://test", http_client=mock_client)
    assert client.route(origin=(0, 0), destination=(1, 1)) is None
    mock_client.close()


def test_route_returns_none_when_distance_non_numeric():
    def _handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={
            "code": "Ok",
            "routes": [{"distance": "not-a-number", "duration": 100}],
            "waypoints": [{}, {}],
        })

    mock_client = httpx.Client(transport=httpx.MockTransport(_handler))
    client = OSRMRouteClient(endpoint="http://test", http_client=mock_client)
    assert client.route(origin=(0, 0), destination=(1, 1)) is None
    mock_client.close()


def test_table_returns_none_on_missing_matrices():
    def _handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"code": "Ok"})  # no distances/durations

    mock_client = httpx.Client(transport=httpx.MockTransport(_handler))
    client = OSRMRouteClient(endpoint="http://test", http_client=mock_client)
    assert client.table(sources=[(0, 0), (1, 1)]) is None
    mock_client.close()


def test_table_preserves_null_cells():
    """OSRM emits `null` for unreachable cells — preserve them."""
    def _handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={
            "code": "Ok",
            "distances": [[0.0, None]],
            "durations": [[0.0, None]],
        })

    mock_client = httpx.Client(transport=httpx.MockTransport(_handler))
    client = OSRMRouteClient(endpoint="http://test", http_client=mock_client)
    table = client.table(sources=[(0, 0), (1, 1)])
    assert table is not None
    assert table.distances_m[0][1] is None
    assert table.durations_s[0][1] is None
    mock_client.close()


def test_table_returns_none_on_empty_sources():
    client = OSRMRouteClient(endpoint="http://test")
    assert client.table(sources=[]) is None
