"""A LIVE desk cycle must carry the discovery orchestrator's 24-stage summary onto its report.

`AssetClassDesk._execute` used to assign these fields to a `report` it never received; the
NameError was swallowed by a bare `except Exception`, so every live report shipped zeros.
"""
from __future__ import annotations

from src.runtime.swarm.asset_class_desk import AssetClassDesk
from src.runtime.swarm.budget import BudgetGovernor
from src.runtime.swarm.config import SwarmConfig, SwarmMode
from src.runtime.swarm.schemas import DiscoveryPlan, WatchlistCell


def _cell() -> WatchlistCell:
    return WatchlistCell(
        asset_class="industrial_land",
        country_iso2="MY",
        region_label="r1",
        latitude=1.49,
        longitude=21.07951,
        radius_km=50.0,
        languages=("en",),
    )


def _live_desk(tmp_path, discovery_result: dict) -> AssetClassDesk:
    cfg = SwarmConfig(
        enabled=True,
        mode=SwarmMode.LIVE,
        asset_classes=("industrial_land",),
        country_iso2="MY",
        runtime_dir=tmp_path,
    )
    budget = BudgetGovernor(daily_ceiling_units=10_000.0, state_dir=tmp_path / "budget")

    def discovery_fn(plan: DiscoveryPlan, cell: WatchlistCell) -> dict:
        return discovery_result

    return AssetClassDesk(
        "industrial_land", config=cfg, budget=budget, kg_store=None, discovery_fn=discovery_fn
    )


def test_live_cycle_copies_the_24_stage_summary_onto_the_report(tmp_path):
    result = {
        "runRef": "run-123",
        "candidates": 7,
        "portfolioSites": 3,
        "clustersCount": 2,
        "topArbitrageSpreadEur": 41.5,
        "fastTrackEligibleCount": 1,
        "macroRegimeDemand": "strong",
        "macroFeasible": False,
        "waccAdjBps": 125,
        "topPortfolioSites": [{"id": "p1"}],
        "topArbitrage": [{"id": "a1"}],
    }
    report = _live_desk(tmp_path, result).run_cycle(_cell())

    assert report.action == "enqueued"
    assert report.job_id == "run-123"
    assert report.candidates_discovered == 7
    assert report.portfolio_sites == 3
    assert report.clusters_count == 2
    assert report.top_arbitrage_spread_eur == 41.5
    assert report.fast_track_eligible_count == 1
    assert report.macro_regime_demand == "strong"
    assert report.macro_feasible is False
    assert report.wacc_adj_bps == 125
    assert report.top_portfolio_sites == [{"id": "p1"}]
    assert report.top_arbitrage == [{"id": "a1"}]


def test_malformed_summary_values_do_not_block_the_cycle(tmp_path):
    report = _live_desk(tmp_path, {"runRef": "run-9", "candidates": 1, "portfolioSites": "n/a"}).run_cycle(
        _cell()
    )
    assert report.action == "enqueued"
    assert report.candidates_discovered == 1
