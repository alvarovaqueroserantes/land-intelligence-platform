"""M3 tests — RegionPlanner + conductor parallel fan-out.

Hermetic: no network/no spend. Desks are stubbed; concurrency is measured with a
shared counter under real threads (desks run via asyncio.to_thread)."""

from __future__ import annotations

import asyncio
import threading
import time
from dataclasses import replace

from src.runtime.swarm.conductor import SwarmConductor
from src.runtime.swarm.config import SwarmConfig, SwarmMode
from src.runtime.swarm.region_planner import RegionPlanner
from src.runtime.swarm.schemas import DeskCycleReport, WatchlistCell


def _cell(asset_class: str, region: str = "r1") -> WatchlistCell:
    return WatchlistCell(
        asset_class=asset_class,
        country_iso2="MY",
        region_label=region,
        latitude=1.49,
        longitude=21.07951,
        radius_km=50.0,
        languages=("en",),
    )


def _report(cell: WatchlistCell, action: str = "planned") -> DeskCycleReport:
    return DeskCycleReport(
        asset_class=cell.asset_class,
        region_label=cell.region_label,
        country_iso2=cell.country_iso2,
        mode="shadow",
        specialist=None,
        action=action,
    )


class _ConcurrencyTracker:
    def __init__(self) -> None:
        self.cur = 0
        self.max = 0
        self.lock = threading.Lock()

    def runner(self, cell: WatchlistCell) -> DeskCycleReport:
        with self.lock:
            self.cur += 1
            self.max = max(self.max, self.cur)
        time.sleep(0.02)
        with self.lock:
            self.cur -= 1
        return _report(cell)


# ── RegionPlanner ──────────────────────────────────────────────────────────
def test_region_planner_runs_all_and_preserves_order():
    cells = [_cell(f"f{i}") for i in range(5)]
    planner = RegionPlanner(region_label="r1", cells=cells, desk_runner=_report, desk_concurrency=3)
    reports = asyncio.run(planner.run())
    assert [r.asset_class for r in reports] == [f"f{i}" for i in range(5)]


def test_region_planner_respects_desk_concurrency_cap():
    tracker = _ConcurrencyTracker()
    cells = [_cell(f"f{i}") for i in range(6)]
    planner = RegionPlanner(
        region_label="r1", cells=cells, desk_runner=tracker.runner, desk_concurrency=2
    )
    reports = asyncio.run(planner.run())
    assert len(reports) == 6
    assert tracker.max <= 2  # never more than 2 desks at once


def test_region_planner_unbounded_runs_all_concurrently():
    tracker = _ConcurrencyTracker()
    cells = [_cell(f"f{i}") for i in range(4)]
    planner = RegionPlanner(
        region_label="r1", cells=cells, desk_runner=tracker.runner, desk_concurrency=10
    )
    asyncio.run(planner.run())
    assert tracker.max == 4  # all four ran at once


def test_region_planner_empty_is_noop():
    planner = RegionPlanner(region_label="r1", cells=[], desk_runner=_report)
    assert asyncio.run(planner.run()) == []


# ── Conductor parallel fan-out ───────────────────────────────────────────────
def _conductor(tmp_path, **cfg_overrides) -> SwarmConductor:
    cfg = SwarmConfig(
        enabled=True,
        mode=SwarmMode.SHADOW,
        asset_classes=("industrial_land",),
        country_iso2="MY",
        languages=("en",),
        daily_budget_units=0.0,
        runtime_dir=tmp_path,
    )
    cfg = replace(cfg, **cfg_overrides)
    # kg_store stub avoids constructing the real KG singleton.
    return SwarmConductor(cfg, kg_store=None)


class _FakeDesk:
    def __init__(self, asset_class: str, *, raises: bool = False) -> None:
        self.asset_class = asset_class
        self._raises = raises

    def run_cycle(self, cell: WatchlistCell) -> DeskCycleReport:
        if self._raises:
            raise RuntimeError("boom")
        return _report(cell, action="planned")


def test_conductor_parallel_runs_all_regions_and_preserves_order(tmp_path, monkeypatch):
    conductor = _conductor(tmp_path, region_concurrency=3, desk_concurrency=2)
    monkeypatch.setattr(conductor, "_desk_for", lambda asset_class: _FakeDesk(asset_class))
    watchlist = [
        _cell("industrial_land", "r1"),
        _cell("commercial_land", "r1"),
        _cell("industrial_land", "r2"),
        _cell("industrial_land", "r3"),
    ]
    cycle = conductor.run_cycle(watchlist=watchlist)
    assert cycle.desks_run == 4
    # region order then cell order preserved
    assert [(r.region_label, r.asset_class) for r in cycle.reports] == [
        ("r1", "industrial_land"),
        ("r1", "commercial_land"),
        ("r2", "industrial_land"),
        ("r3", "industrial_land"),
    ]


def test_conductor_parallel_one_failure_does_not_halt_others(tmp_path, monkeypatch):
    conductor = _conductor(tmp_path, region_concurrency=2, desk_concurrency=2)
    monkeypatch.setattr(
        conductor,
        "_desk_for",
        lambda asset_class: _FakeDesk(asset_class, raises=(asset_class == "bad")),
    )
    watchlist = [_cell("bad", "r1"), _cell("industrial_land", "r2")]
    cycle = conductor.run_cycle(watchlist=watchlist)
    by_ac = {r.asset_class: r for r in cycle.reports}
    assert by_ac["bad"].action == "error"
    assert by_ac["industrial_land"].action == "planned"
    assert cycle.desks_run == 2


def test_conductor_sequential_path_unchanged_by_default(tmp_path, monkeypatch):
    conductor = _conductor(tmp_path)  # region/desk concurrency default 1
    assert conductor._config.region_concurrency == 1
    monkeypatch.setattr(conductor, "_desk_for", lambda asset_class: _FakeDesk(asset_class))
    cycle = conductor.run_cycle(watchlist=[_cell("industrial_land", "r1"), _cell("industrial_land", "r2")])
    assert cycle.desks_run == 2
    assert [r.region_label for r in cycle.reports] == ["r1", "r2"]
