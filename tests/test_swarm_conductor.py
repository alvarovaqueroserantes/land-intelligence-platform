"""Tests for the Autonomous Asset-Class Swarm (Phase 1, shadow mode).

Every test is hermetic: no network, no external providers, no spend. KG reads
go through an in-memory stub, and all on-disk state is written under a
``tmp_path`` runtime dir so the repo's ``data/`` and ``cache/`` are untouched.
"""

from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace

import pytest

from src.runtime.swarm.budget import BudgetGovernor
from src.runtime.swarm.conductor import SwarmConductor
from src.runtime.swarm.config import SwarmConfig, SwarmMode
from src.runtime.swarm.asset_class_desk import GOOGLE_PLACES_UNIT_COST, AssetClassDesk
from src.runtime.swarm.schemas import WatchlistCell

# ── stubs / helpers ───────────────────────────────────────────────────────────


class _StubKG:
    """Minimal KGHintSource: returns canned hints and records its calls."""

    def __init__(self, names: list[str] | None = None, *, raises: bool = False) -> None:
        self._names = names or []
        self._raises = raises
        self.calls: list[tuple] = []

    def get_hints_for_geography(self, *, country_iso2=None, asset_class=None):
        self.calls.append((country_iso2, asset_class))
        if self._raises:
            raise RuntimeError("boom")
        return [SimpleNamespace(canonical_name=n) for n in self._names]


def _cfg(tmp_path, **overrides) -> SwarmConfig:
    base = SwarmConfig(
        enabled=True,
        mode=SwarmMode.SHADOW,
        asset_classes=("industrial_land",),
        country_iso2="MY",
        languages=("en",),
        daily_budget_units=0.0,
        runtime_dir=tmp_path,
    )
    return replace(base, **overrides)


def _cell(asset_class="industrial_land", languages=("en",)) -> WatchlistCell:
    return WatchlistCell(
        asset_class=asset_class,
        country_iso2="MY",
        region_label="Region A",
        latitude=1.49,
        longitude=21.07951,
        radius_km=50.0,
        languages=languages,
    )


def _budget(tmp_path, ceiling: float) -> BudgetGovernor:
    return BudgetGovernor(daily_ceiling_units=ceiling, state_dir=tmp_path / "budget")


# ── config ────────────────────────────────────────────────────────────────────


def test_config_defaults_are_off_and_shadow(monkeypatch):
    for var in (
        "REOS_SWARM_ENABLED",
        "REOS_SWARM_MODE",
        "REOS_SWARM_ASSET_CLASSES",
        "REOS_SWARM_DAILY_BUDGET_UNITS",
    ):
        monkeypatch.delenv(var, raising=False)
    cfg = SwarmConfig.from_env()
    assert cfg.enabled is False
    assert cfg.mode is SwarmMode.SHADOW
    assert cfg.asset_classes == ("industrial_land",)
    assert cfg.daily_budget_units == 0.0


def test_config_drops_unknown_asset_classes(monkeypatch):
    monkeypatch.setenv(
        "REOS_SWARM_ASSET_CLASSES", "industrial_land,unicorn_dung,commercial_land"
    )
    cfg = SwarmConfig.from_env()
    assert cfg.asset_classes == ("industrial_land", "commercial_land")


def test_swarm_mode_coerce():
    assert SwarmMode.coerce("live") is SwarmMode.LIVE
    assert SwarmMode.coerce("LIVE") is SwarmMode.LIVE
    assert SwarmMode.coerce("shadow") is SwarmMode.SHADOW
    assert SwarmMode.coerce(None) is SwarmMode.SHADOW
    assert SwarmMode.coerce("nonsense") is SwarmMode.SHADOW


# ── budget governor ─────────────────────────────────────────────────────────────


def test_budget_shadow_ceiling_blocks_all_spend(tmp_path):
    gov = _budget(tmp_path, 0.0)
    assert gov.remaining() == 0.0
    assert gov.can_spend(1.0) is False
    assert gov.can_spend(0.0) is False


def test_budget_records_and_caps(tmp_path):
    gov = _budget(tmp_path, 10.0)
    assert gov.can_spend(4.0) is True
    assert gov.record(4.0) == 4.0
    assert gov.remaining() == 6.0
    # over-ceiling request is refused and never recorded
    assert gov.can_spend(7.0) is False
    assert gov.record(7.0) == 4.0
    assert gov.remaining() == 6.0


def test_budget_corrupt_ledger_is_conservative(tmp_path):
    gov = _budget(tmp_path, 10.0)
    (tmp_path / "budget").mkdir(parents=True, exist_ok=True)
    # write a corrupt ledger for today
    from src.runtime.swarm.budget import _utc_day

    (tmp_path / "budget" / f"budget_{_utc_day()}.json").write_text("not json", encoding="utf-8")
    assert gov.spent_today() == 10.0  # treated as fully spent
    assert gov.can_spend(1.0) is False


# ── asset-class desk ──────────────────────────────────────────────────────────


def test_desk_binds_correct_specialist(tmp_path):
    desk = AssetClassDesk("industrial_land", config=_cfg(tmp_path), budget=_budget(tmp_path, 0.0))
    assert desk.specialist_name == "LandValuationSpecialist"


def test_desk_shadow_plans_without_spend(tmp_path):
    kg = _StubKG(["Acme Industrial Park", "Best Logistics Ltd"])
    desk = AssetClassDesk(
        "industrial_land", config=_cfg(tmp_path), budget=_budget(tmp_path, 0.0), kg_store=kg
    )
    report = desk.run_cycle(_cell())
    assert report.action == "planned"
    assert report.spend_allowed is False
    assert report.kg_prior_count == 2
    assert report.kg_prior_names == ["Acme Industrial Park", "Best Logistics Ltd"]
    assert report.planned_query_count > 0
    assert report.estimated_cost_units == report.planned_query_count * GOOGLE_PLACES_UNIT_COST
    # seed-back actually queried the KG for THIS asset class + country
    assert kg.calls == [("MY", "industrial_land")]


def test_desk_skipped_when_disabled(tmp_path):
    cfg = _cfg(tmp_path, enabled=False)
    desk = AssetClassDesk("industrial_land", config=cfg, budget=_budget(tmp_path, 0.0))
    report = desk.run_cycle(_cell())
    assert report.action == "skipped_disabled"


def test_desk_kg_failure_is_resilient(tmp_path):
    kg = _StubKG(raises=True)
    desk = AssetClassDesk(
        "industrial_land", config=_cfg(tmp_path), budget=_budget(tmp_path, 0.0), kg_store=kg
    )
    report = desk.run_cycle(_cell())
    assert report.kg_prior_count == 0
    assert report.action == "planned"  # KG read failure must not halt the desk


def test_desk_live_skips_when_budget_exhausted(tmp_path):
    called = []

    def discovery_fn(plan, cell):
        called.append(plan)
        return {"jobId": "should-not-run"}

    cfg = _cfg(tmp_path, mode=SwarmMode.LIVE)
    desk = AssetClassDesk(
        "industrial_land", config=cfg, budget=_budget(tmp_path, 0.0), discovery_fn=discovery_fn
    )
    report = desk.run_cycle(_cell())
    assert report.action == "skipped_budget"
    assert called == []  # never spent, never ran discovery


def test_desk_live_executes_within_budget_and_records_spend(tmp_path):
    calls = []

    def discovery_fn(plan, cell):
        calls.append((plan.asset_class, cell.region_label))
        return {"jobId": "job-123"}

    budget = _budget(tmp_path, 100.0)
    cfg = _cfg(tmp_path, mode=SwarmMode.LIVE)
    desk = AssetClassDesk("industrial_land", config=cfg, budget=budget, discovery_fn=discovery_fn)
    report = desk.run_cycle(_cell())
    assert report.action == "enqueued"
    assert report.job_id == "job-123"
    assert calls == [("industrial_land", "Region A")]
    # spend recorded == the plan's estimate
    assert budget.spent_today() == report.estimated_cost_units


def test_desk_live_isolates_discovery_failure(tmp_path):
    def discovery_fn(plan, cell):
        raise ValueError("provider exploded")

    cfg = _cfg(tmp_path, mode=SwarmMode.LIVE)
    desk = AssetClassDesk(
        "industrial_land", config=cfg, budget=_budget(tmp_path, 100.0), discovery_fn=discovery_fn
    )
    report = desk.run_cycle(_cell())
    assert report.action == "error"
    assert any("provider exploded" in n for n in report.notes)


# ── conductor ─────────────────────────────────────────────────────────────────


def test_conductor_runs_all_asset_classes_and_writes_telemetry(tmp_path):
    kg = _StubKG(["Known Entity"])
    cfg = _cfg(tmp_path, asset_classes=("industrial_land", "commercial_land"))
    conductor = SwarmConductor(cfg, kg_store=kg)
    cycle = conductor.run_cycle()

    assert cycle.cells_total == 2
    assert cycle.desks_run == 2
    assert {r.asset_class for r in cycle.reports} == {"industrial_land", "commercial_land"}
    assert all(r.action == "planned" for r in cycle.reports)
    assert cycle.total_kg_priors == 2  # one prior per desk
    # telemetry: exactly one JSON line written
    lines = cfg.telemetry_path.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 1
    import json

    payload = json.loads(lines[0])
    assert payload["cycleId"] == cycle.cycle_id
    assert payload["mode"] == "shadow"


def test_conductor_default_watchlist_orders_by_priority(tmp_path):
    cfg = _cfg(tmp_path, asset_classes=("commercial_land", "industrial_land"))
    conductor = SwarmConductor(cfg, kg_store=_StubKG())
    cells = conductor.default_watchlist()
    assert {c.asset_class for c in cells} == {"commercial_land", "industrial_land"}
    # industrial_land has priority_weight 0.9 (MY) — should sort ahead of commercial_land
    assert cells[0].asset_class == "industrial_land"


def test_conductor_shadow_never_spends(tmp_path):
    cfg = _cfg(tmp_path, asset_classes=("industrial_land",), daily_budget_units=100.0)
    conductor = SwarmConductor(cfg, kg_store=_StubKG())
    cycle = conductor.run_cycle()
    # even with budget available, shadow mode plans only
    assert all(r.action == "planned" for r in cycle.reports)
    assert cycle.budget_remaining_units == 100.0


# ── P2: live discovery via the Academy bus ──────────────────────────────────────


class _StubBus:
    """Captures submitted RunJobs; honours idempotency like the real bus."""

    def __init__(self) -> None:
        self.jobs: list = []

    def submit(self, job):
        for existing in self.jobs:
            if job.idempotency_key and existing.idempotency_key == job.idempotency_key:
                return existing
        self.jobs.append(job)
        return job


def _plan(asset_class="industrial_land"):
    from src.runtime.swarm.schemas import DiscoveryPlan

    return DiscoveryPlan(
        asset_class=asset_class,
        region_label="Region A",
        queries=["industrial land", "logistics park", "tanah perindustrian"],
        languages=("en", "ms"),
        radius_km=50.0,
        estimated_cost_units=6.0,
    )


def test_quota_env_from_overrides_scopes_one_asset_class():
    from src.api.service import _quota_env_from_overrides

    assert _quota_env_from_overrides(None) == {}
    assert _quota_env_from_overrides({"discoveryPlan": {}}) == {}  # normal runs unchanged
    env = _quota_env_from_overrides({"perCategoryQuotas": {"industrial_land": 40}})
    assert env["REOS_PER_CATEGORY_QUOTAS_JSON"] == '{"industrial_land": 40}'
    assert env["REOS_QUOTA_STRATEGY"] == "strict"  # default for swarm
    env2 = _quota_env_from_overrides(
        {"perCategoryQuotas": {"industrial_land": 5}, "quotaStrategy": "fill_down"}
    )
    assert env2["REOS_QUOTA_STRATEGY"] == "fill_down"
    # non-int values are dropped, not crashed
    assert _quota_env_from_overrides({"perCategoryQuotas": {"industrial_land": "nope"}}) == {}


def test_jobbusdiscovery_builds_scoped_pipeline_job():
    from src.runtime.swarm.discovery import JobBusDiscovery

    bus = _StubBus()
    disc = JobBusDiscovery(bus, per_desk_quota=40)
    res = disc(_plan(), _cell(languages=("en", "ms")))

    assert len(bus.jobs) == 1
    job = bus.jobs[0]
    assert job.job_type == "pipeline"
    assert job.payload["mode"] == "macro_discovery"
    assert job.payload["anchorSite"] == {"lat": 1.49, "lon": 21.07951}
    assert job.payload["searchRadiusKm"] == 50.0
    ov = job.payload["providerOverrides"]
    assert ov["perCategoryQuotas"] == {"industrial_land": 40}
    assert ov["quotaStrategy"] == "strict"
    assert [t["optimizer_category"] for t in ov["discoveryPlan"]["targets"]] == ["industrial_land"]
    assert res["jobId"] == job.job_id
    assert "swarm:industrial_land:MY:Region A" in job.idempotency_key


def test_jobbusdiscovery_omits_city_and_scenario_when_unset():
    from src.runtime.swarm.discovery import JobBusDiscovery

    bus = _StubBus()
    JobBusDiscovery(bus)(_plan(), _cell())
    payload = bus.jobs[0].payload
    assert "citySlug" not in payload  # executor fills the canonical default
    assert "scenarioId" not in payload


def test_conductor_live_enqueues_real_job_within_budget(tmp_path):
    from src.runtime.swarm.discovery import JobBusDiscovery

    bus = _StubBus()
    cfg = _cfg(tmp_path, mode=SwarmMode.LIVE, daily_budget_units=100.0)
    conductor = SwarmConductor(
        cfg, kg_store=_StubKG(), discovery_fn=JobBusDiscovery(bus, per_desk_quota=30)
    )
    cycle = conductor.run_cycle()
    assert len(bus.jobs) == 1
    report = cycle.reports[0]
    assert report.action == "enqueued"
    assert report.job_id == bus.jobs[0].job_id
    # budget consumed by the plan's estimate
    assert conductor._budget.spent_today() == report.estimated_cost_units


def test_conductor_shadow_never_enqueues_even_with_discovery_fn(tmp_path):
    """Safety invariant: shadow mode must never submit a job, even when a real
    discovery_fn is injected and budget is available."""
    from src.runtime.swarm.discovery import JobBusDiscovery

    bus = _StubBus()
    cfg = _cfg(tmp_path, mode=SwarmMode.SHADOW, daily_budget_units=100.0)
    conductor = SwarmConductor(cfg, kg_store=_StubKG(), discovery_fn=JobBusDiscovery(bus))
    cycle = conductor.run_cycle()
    assert bus.jobs == []  # nothing submitted
    assert all(r.action == "planned" for r in cycle.reports)


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(pytest.main([__file__, "-v"]))
