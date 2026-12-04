"""M4 tests — desk sub-agent DAG (Discover → Enrich∥Resolve → Estimate)."""

from __future__ import annotations

import asyncio
import threading
import time
from dataclasses import replace

from src.runtime.swarm.budget import BudgetGovernor
from src.runtime.swarm.config import SwarmConfig, SwarmMode
from src.runtime.swarm.desk_subagents import (
    SUBAGENT_DEPENDENCIES,
    DeskSubAgentDAG,
)
from src.runtime.swarm.asset_class_desk import AssetClassDesk
from src.runtime.swarm.schemas import DiscoveryPlan, WatchlistCell


def _plan(cost: float = 12.0) -> DiscoveryPlan:
    return DiscoveryPlan(
        asset_class="industrial_land",
        region_label="r1",
        queries=["q1", "q2"],
        languages=("en",),
        radius_km=50.0,
        estimated_cost_units=cost,
    )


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


# ── plan() decomposition ─────────────────────────────────────────────────────
def test_plan_has_four_stages_with_dependencies():
    subs = DeskSubAgentDAG().plan(plan=_plan(), cell=_cell())
    roles = [s.role for s in subs]
    assert roles == ["discover", "enrich", "resolve", "estimate"]
    by_role = {s.role: s for s in subs}
    assert by_role["discover"].depends_on == ()
    assert by_role["enrich"].depends_on == ("discover",)
    assert by_role["resolve"].depends_on == ("discover",)
    assert set(by_role["estimate"].depends_on) == {"enrich", "resolve"}
    # dependency table is the single source of truth
    for role, deps in SUBAGENT_DEPENDENCIES.items():
        assert by_role[role].depends_on == deps


def test_plan_assigns_discover_cost_only():
    subs = DeskSubAgentDAG().plan(plan=_plan(cost=20.0), cell=_cell())
    by_role = {s.role: s for s in subs}
    assert by_role["discover"].estimated_cost_units == 20.0
    assert by_role["enrich"].estimated_cost_units == 0.0
    assert by_role["resolve"].estimated_cost_units == 0.0
    assert by_role["estimate"].estimated_cost_units == 0.0


def test_plan_assigns_models_from_router():
    # Uses the real config/model_router.yaml: extraction → deepseek, t2 → deepseek.
    subs = DeskSubAgentDAG().plan(plan=_plan(), cell=_cell())
    by_role = {s.role: s for s in subs}
    assert by_role["discover"].tier == "t1_extract"
    assert by_role["discover"].provider == "deepseek"
    assert by_role["resolve"].tier == "t2_reason"
    assert by_role["estimate"].tier == "t2_reason"
    assert all(s.model_id and s.model_id != "unknown" for s in subs)


def test_plan_to_dict_shape():
    sub = DeskSubAgentDAG().plan(plan=_plan(), cell=_cell())[0]
    d = sub.to_dict()
    assert set(d) == {
        "role",
        "provider",
        "model",
        "tier",
        "estimatedCostUnits",
        "dependsOn",
        "notes",
    }


# ── run() execution skeleton ─────────────────────────────────────────────────
def test_run_executes_dag_order_and_parallel_branches():
    order: list[str] = []
    order_lock = threading.Lock()
    enrich_resolve_concurrency = {"cur": 0, "max": 0, "lock": threading.Lock()}

    def make_runner(role: str, *, parallel_tracked: bool = False):
        def _run():
            with order_lock:
                order.append(f"{role}:start")
            if parallel_tracked:
                with enrich_resolve_concurrency["lock"]:
                    enrich_resolve_concurrency["cur"] += 1
                    enrich_resolve_concurrency["max"] = max(
                        enrich_resolve_concurrency["max"], enrich_resolve_concurrency["cur"]
                    )
                time.sleep(0.02)
                with enrich_resolve_concurrency["lock"]:
                    enrich_resolve_concurrency["cur"] -= 1
            with order_lock:
                order.append(f"{role}:end")
            return role

        return _run

    runners = {
        "discover": make_runner("discover"),
        "enrich": make_runner("enrich", parallel_tracked=True),
        "resolve": make_runner("resolve", parallel_tracked=True),
        "estimate": make_runner("estimate"),
    }
    results = asyncio.run(DeskSubAgentDAG().run(stage_runners=runners))
    assert results == {
        "discover": "discover",
        "enrich": "enrich",
        "resolve": "resolve",
        "estimate": "estimate",
    }
    # discover finishes before enrich/resolve start; estimate starts after both end
    assert order.index("discover:end") < order.index("enrich:start")
    assert order.index("discover:end") < order.index("resolve:start")
    assert order.index("enrich:end") < order.index("estimate:start")
    assert order.index("resolve:end") < order.index("estimate:start")
    # enrich + resolve actually overlapped
    assert enrich_resolve_concurrency["max"] == 2


def test_run_skips_missing_stage_runners():
    results = asyncio.run(DeskSubAgentDAG().run(stage_runners={"discover": lambda: "ok"}))
    assert results["discover"] == "ok"
    assert results["enrich"] is None and results["estimate"] is None


# ── desk integration (parity preserved) ─────────────────────────────────────
def _desk(tmp_path, *, subagent_dag: bool) -> AssetClassDesk:
    cfg = SwarmConfig(
        enabled=True,
        mode=SwarmMode.SHADOW,
        asset_classes=("industrial_land",),
        country_iso2="MY",
        languages=("en",),
        daily_budget_units=0.0,
        runtime_dir=tmp_path,
    )
    cfg = replace(cfg, subagent_dag=subagent_dag)
    budget = BudgetGovernor(daily_ceiling_units=0.0, state_dir=tmp_path / "b")
    return AssetClassDesk("industrial_land", config=cfg, budget=budget, kg_store=None)


def test_desk_attaches_subagents_when_enabled(tmp_path):
    report = _desk(tmp_path, subagent_dag=True).run_cycle(_cell())
    assert len(report.subagents) == 4
    assert [s["role"] for s in report.subagents] == ["discover", "enrich", "resolve", "estimate"]
    assert "subAgents" in report.to_dict()


def test_desk_parity_when_dag_disabled(tmp_path):
    cell = _cell()
    off = _desk(tmp_path / "off", subagent_dag=False).run_cycle(cell)
    on = _desk(tmp_path / "on", subagent_dag=True).run_cycle(cell)
    # The discovery decision is unchanged by the annotation.
    assert off.subagents == []
    assert on.action == off.action
    assert on.estimated_cost_units == off.estimated_cost_units
    assert on.planned_query_count == off.planned_query_count
