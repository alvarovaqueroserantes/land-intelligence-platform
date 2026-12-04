"""USD kill-switch wiring — pre-cycle pause + post-cycle spend sync (point A)."""

from __future__ import annotations

from dataclasses import replace

import pytest

from src.runtime.llm_telemetry import record_llm_call, reset_llm_metrics
from src.runtime.swarm.conductor import SwarmConductor
from src.runtime.swarm.config import SwarmConfig, SwarmMode
from src.runtime.swarm.schemas import WatchlistCell


@pytest.fixture(autouse=True)
def _clean_metrics():
    reset_llm_metrics()
    yield
    reset_llm_metrics()


class _StubKG:
    def get_hints_for_geography(self, *, country_iso2=None, asset_class=None):
        return []


def _conductor(tmp_path, **overrides) -> SwarmConductor:
    cfg = SwarmConfig(
        enabled=True,
        mode=SwarmMode.SHADOW,
        asset_classes=("industrial_land",),
        country_iso2="MY",
        languages=("en",),
        daily_budget_units=1000.0,
        runtime_dir=tmp_path,
    )
    return SwarmConductor(replace(cfg, **overrides), kg_store=_StubKG())


def test_kill_switch_pauses_cycle_without_spending(tmp_path):
    conductor = _conductor(tmp_path, daily_budget_usd=1.0)
    conductor._budget.record_usd(1.5, provider="llm")  # over the $1 ceiling
    cycle = conductor.run_cycle()
    assert cycle.paused is True
    assert cycle.desks_run == 0
    assert cycle.reports == []
    assert cycle.to_dict()["paused"] is True


def test_cycle_below_ceiling_runs_and_is_not_paused(tmp_path):
    conductor = _conductor(tmp_path, daily_budget_usd=100.0)
    cycle = conductor.run_cycle()
    assert cycle.paused is False
    assert cycle.desks_run >= 1


def test_cycle_feeds_llm_usd_into_ledger(tmp_path):
    conductor = _conductor(tmp_path, daily_budget_usd=0.0)  # inert ceiling → never pauses
    # Simulate LLM spend during the cycle (after the conductor baselined at 0).
    record_llm_call(
        provider="claude",
        model="claude-opus-4-8",
        role="debate",
        input_tokens=1_000_000,
        output_tokens=1_000_000,
        latency_ms=1.0,
        ok=True,
    )
    cycle = conductor.run_cycle()
    assert cycle.spent_usd_today > 0  # the LLM $ delta was recorded
    assert conductor._budget.spent_usd_by_provider().get("llm", 0.0) > 0


def test_provider_units_converted_to_usd(tmp_path):
    conductor = _conductor(tmp_path, daily_budget_units=1000.0, usd_per_cost_unit=0.05)
    conductor._budget.record(10.0)  # 10 cost-units of provider spend (after the 0-baseline)
    conductor._sync_spend_to_budget()
    assert conductor._budget.spent_usd_by_provider().get("google") == pytest.approx(0.5)


def test_sync_is_idempotent_no_double_count(tmp_path):
    """Regression: two syncs of the same spend must not double-charge the USD
    ledger. The cycle previously synced twice with the same units_before (once at
    cycle end, once after geo-enrich), inflating Google $ ~1.5x and tripping the
    kill-switch on phantom dollars."""
    conductor = _conductor(tmp_path, daily_budget_units=10000.0, usd_per_cost_unit=0.05)
    conductor._budget.record(100.0)  # 100 units after the construction 0-baseline
    conductor._sync_spend_to_budget()
    conductor._sync_spend_to_budget()  # idempotent — the 2nd call adds nothing
    # 100 * 0.05 = 5.0, NOT 10.0 (which the old double-sync produced).
    assert conductor._budget.spent_usd_by_provider().get("google") == pytest.approx(5.0)


def test_run_one_desk_skips_at_usd_cap(tmp_path):
    """Per-cell real-$ gate: once the daily USD cap is reached, a desk is skipped
    BEFORE it spends (bounds a cap crossing to in-flight cells, not a whole
    cycle). Discovery must not run."""
    def _boom(plan, cell):  # pragma: no cover — must never be called
        raise AssertionError("discovery ran despite the USD cap being reached")

    cfg = SwarmConfig(
        enabled=True,
        mode=SwarmMode.LIVE,
        asset_classes=("industrial_land",),
        country_iso2="MY",
        languages=("en",),
        daily_budget_units=1000.0,
        daily_budget_usd=1.0,
        runtime_dir=tmp_path,
    )
    conductor = SwarmConductor(cfg, kg_store=_StubKG(), discovery_fn=_boom)
    conductor._budget.record_usd(1.5, provider="google")  # over the $1 cap
    cell = WatchlistCell(
        asset_class="industrial_land",
        country_iso2="MY",
        region_label="Test",
        latitude=1.5,
        longitude=103.7,
        radius_km=25.0,
    )
    report = conductor._run_one_desk(cell)
    assert report.action == "skipped_usd_cap"


def test_llm_delta_only_records_new_spend(tmp_path, monkeypatch):
    # Hermetic: clear LLM keys so the cycle's own LLM calls (TIM tip extraction,
    # etc.) make no *recorded* telemetry — otherwise, with an autoloaded .env, each
    # cycle records real spend and the "no new LLM $" invariant can't hold. This
    # matches CI (no keys) and isolates the assertion to _sync_spend_to_budget's
    # delta logic, which is what this test is about.
    for key in ("DEEPSEEK_API_KEY", "CLAUDE_API_KEY", "ANTHROPIC_API_KEY", "OPENAI_API_KEY"):
        monkeypatch.setenv(key, "")
    conductor = _conductor(tmp_path, daily_budget_usd=0.0)
    record_llm_call(
        provider="deepseek",
        model="deepseek-chat",
        role="qualify",
        input_tokens=1_000_000,
        output_tokens=0,
        latency_ms=1.0,
        ok=True,
    )
    conductor.run_cycle()
    first = conductor._budget.spent_usd_today()
    # No new LLM calls → the next cycle records no additional LLM $.
    conductor.run_cycle()
    assert conductor._budget.spent_usd_today() == pytest.approx(first)
