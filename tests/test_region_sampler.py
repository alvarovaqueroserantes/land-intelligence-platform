"""A1 — global region sampler (Flow 1).

Hermetic: continent grouping is deterministic (bbox); walk/persistence tests
inject a tiny `cells_by_continent` of real H3 indexes so `cell_to_latlng`
works without enumerating the whole globe.
"""

from __future__ import annotations

from dataclasses import replace

import h3

from src.runtime.swarm import region_sampler as _rs
from src.runtime.swarm.conductor import SwarmConductor
from src.runtime.swarm.config import SwarmConfig
from src.runtime.swarm.region_sampler import (
    RegionSampler,
    classify_continent,
    nominatim_country_of,
)


def _real_cells(n: int) -> list[str]:
    """A few real res-2 H3 indexes (so cell_to_latlng resolves)."""
    base = h3.get_res0_cells()
    cells: list[str] = []
    for b in base:
        cells.extend(h3.cell_to_children(b, 2))
        if len(cells) >= n:
            break
    return cells[:n]


# ── continent classification ─────────────────────────────────────────────────


def test_classify_continent_known_points():
    assert classify_continent(48.8, 2.3) == "europe"  # Paris
    assert classify_continent(-23.5, -46.6) == "south_america"  # São Paulo
    assert classify_continent(3.1, 101.7) == "asia"  # CityA
    assert classify_continent(-25.0, 135.0) == "oceania"  # central Australia
    assert classify_continent(0.0, -140.0) is None  # mid-Pacific → no continent


# ── walk: no-repeat + visited ────────────────────────────────────────────────


def test_next_regions_no_repeat_and_marks_visited(tmp_path):
    cells = {"alpha": _real_cells(5)}
    s = RegionSampler(
        state_dir=tmp_path, continent_order=("alpha",), cells_by_continent=cells, seed=1
    )
    b1 = s.next_regions(2)
    b2 = s.next_regions(2)
    assert len(b1) == 2 and len(b2) == 2
    assert {r.h3_index for r in b1}.isdisjoint({r.h3_index for r in b2})
    assert all(r.continent == "alpha" for r in b1 + b2)
    assert s.progress()["visited"] == 4


def test_continent_order_drains_first_before_next(tmp_path):
    a = _real_cells(3)
    cells = {"alpha": a[:2], "beta": a[2:3]}
    s = RegionSampler(
        state_dir=tmp_path,
        continent_order=("alpha", "beta"),
        cells_by_continent=cells,
        seed=1,
    )
    first = s.next_regions(2)
    assert {r.continent for r in first} == {"alpha"}  # alpha drained first
    nxt = s.next_regions(2)
    assert [r.continent for r in nxt] == ["beta"]  # only beta remains
    assert s.next_regions(2) == []  # world complete
    assert s.progress()["worldComplete"] is True


def test_batch_spans_into_next_continent_when_active_exhausts(tmp_path):
    a = _real_cells(3)
    cells = {"alpha": a[:1], "beta": a[1:3]}
    s = RegionSampler(
        state_dir=tmp_path,
        continent_order=("alpha", "beta"),
        cells_by_continent=cells,
        seed=1,
    )
    batch = s.next_regions(3)  # 1 alpha + 2 beta, finishing alpha first
    assert [r.continent for r in batch] == ["alpha", "beta", "beta"]


# ── persistence ─────────────────────────────────────────────────────────────


def test_visited_persists_across_instances(tmp_path):
    cells = {"alpha": _real_cells(4)}
    s1 = RegionSampler(
        state_dir=tmp_path, continent_order=("alpha",), cells_by_continent=cells, seed=1
    )
    first = s1.next_regions(2)
    s2 = RegionSampler(
        state_dir=tmp_path, continent_order=("alpha",), cells_by_continent=cells, seed=9
    )
    assert s2.progress()["visited"] == 2
    second = s2.next_regions(2)
    assert {r.h3_index for r in first}.isdisjoint({r.h3_index for r in second})


def test_corrupt_visited_file_is_resilient(tmp_path):
    cells = {"alpha": _real_cells(2)}
    (tmp_path).mkdir(parents=True, exist_ok=True)
    (tmp_path / "regions_visited_res2.json").write_text("NOT JSON", encoding="utf-8")
    s = RegionSampler(state_dir=tmp_path, continent_order=("alpha",), cells_by_continent=cells)
    assert s.progress()["visited"] == 0  # starts fresh, no crash


def test_region_to_dict_and_radius(tmp_path):
    cells = {"alpha": _real_cells(1)}
    s = RegionSampler(
        state_dir=tmp_path, radius_km=100.0, continent_order=("alpha",), cells_by_continent=cells
    )
    region = s.next_regions(1)[0]
    d = region.to_dict()
    assert d["radiusKm"] == 100.0
    assert d["continent"] == "alpha"
    assert d["h3Index"] == region.h3_index
    assert "latitude" in d and "longitude" in d


# ── conductor integration (global watchlist) ─────────────────────────────────


class _StubKG:
    def get_hints_for_geography(self, *, country_iso2=None, asset_class=None):
        return []


# ── nominatim reverse-geocoder circuit breaker ───────────────────────────────


def _reset_nominatim_state():
    for attr in ("_cache", "_last_call", "_consecutive_failures", "_tripped"):
        if hasattr(nominatim_country_of, attr):
            delattr(nominatim_country_of, attr)


def test_nominatim_trips_off_after_consecutive_failures(monkeypatch):
    """A dead Nominatim must stop being called after the failure limit, not stall
    ~11s per cell forever."""
    _reset_nominatim_state()
    monkeypatch.setattr("time.sleep", lambda *_: None)

    calls = {"n": 0}

    def _boom(*_a, **_k):
        calls["n"] += 1
        raise OSError("SSL handshake timed out")

    monkeypatch.setattr("httpx.get", _boom)

    # Walk distinct coords so the per-cell cache never short-circuits.
    for i in range(_rs._NOMINATIM_FAILURE_LIMIT):
        assert nominatim_country_of(10.0 + i, 20.0 + i) is None
    assert getattr(nominatim_country_of, "_tripped", False) is True
    assert calls["n"] == _rs._NOMINATIM_FAILURE_LIMIT

    # Once tripped, further calls short-circuit with no network call.
    assert nominatim_country_of(80.0, 90.0) is None
    assert calls["n"] == _rs._NOMINATIM_FAILURE_LIMIT
    _reset_nominatim_state()


def test_nominatim_success_resets_failure_streak(monkeypatch):
    """An intermittent failure must not trip the breaker if successes intervene."""
    _reset_nominatim_state()
    monkeypatch.setattr("time.sleep", lambda *_: None)

    class _Resp:
        status_code = 200

        @staticmethod
        def json():
            return {"address": {"country_code": "es"}}

    seq = {"i": 0}

    def _flaky(*_a, **_k):
        seq["i"] += 1
        if seq["i"] % 2 == 0:
            raise OSError("transient")
        return _Resp()

    monkeypatch.setattr("httpx.get", _flaky)

    results = [nominatim_country_of(float(i), float(-i)) for i in range(20)]
    assert "ES" in results  # successes come through
    assert getattr(nominatim_country_of, "_tripped", False) is False
    _reset_nominatim_state()


def test_conductor_global_watchlist_uses_regions(tmp_path):
    cfg = replace(
        SwarmConfig(enabled=True, asset_classes=("industrial_land",), runtime_dir=tmp_path),
        region_source="global",
        region_batch=3,
        region_radius_km=100.0,
    )
    conductor = SwarmConductor(cfg, kg_store=_StubKG())
    cycle = conductor.run_cycle()
    assert cycle.cells_total == 3  # 3 regions × 1 asset class
    assert all("/" in r.region_label for r in cycle.reports)  # "<continent>/<h3>"
    # next cycle draws fresh regions (no repeat)
    cycle2 = conductor.run_cycle()
    labels1 = {r.region_label for r in cycle.reports}
    labels2 = {r.region_label for r in cycle2.reports}
    assert labels1.isdisjoint(labels2)
