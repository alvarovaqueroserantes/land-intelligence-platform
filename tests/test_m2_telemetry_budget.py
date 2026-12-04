"""M2 tests — LLM telemetry context (role/region/trace) + USD budget kill-switch."""

from __future__ import annotations

from pathlib import Path

import pytest

from src.runtime.llm_telemetry import (
    estimate_cost_usd,
    get_llm_metrics_snapshot,
    llm_context,
    record_llm_call,
    reset_llm_metrics,
)
from src.runtime.swarm.budget import BudgetGovernor


@pytest.fixture(autouse=True)
def _clean_metrics():
    reset_llm_metrics()
    yield
    reset_llm_metrics()


# ── Telemetry context ──────────────────────────────────────────────────────
def test_record_picks_up_ambient_role_and_region():
    with llm_context(role="qualify", region="MY-r2-cell123"):
        record_llm_call(
            provider="deepseek",
            model="deepseek-chat",
            role="",
            input_tokens=1000,
            output_tokens=500,
            latency_ms=12.0,
            ok=True,
        )
    snap = get_llm_metrics_snapshot()
    assert "qualify" in snap["by_role"]
    assert snap["by_role"]["qualify"]["calls"] == 1
    assert "MY-r2-cell123" in snap["by_region"]
    assert snap["by_region"]["MY-r2-cell123"]["input_tokens"] == 1000
    assert "deepseek" in snap["by_provider"]
    assert snap["by_provider"]["deepseek"]["calls"] == 1


def test_explicit_args_override_context():
    with llm_context(role="qualify", region="region-a"):
        record_llm_call(
            provider="claude",
            model="claude-opus-4-8",
            role="debate",
            input_tokens=10,
            output_tokens=10,
            latency_ms=1.0,
            ok=True,
            region="region-b",
        )
    snap = get_llm_metrics_snapshot()
    assert "debate" in snap["by_role"] and "qualify" not in snap["by_role"]
    assert "region-b" in snap["by_region"] and "region-a" not in snap["by_region"]


def test_role_falls_back_to_model_when_no_context_or_arg():
    record_llm_call(
        provider="claude",
        model="claude-sonnet-4-6",
        role="",
        input_tokens=5,
        output_tokens=5,
        latency_ms=1.0,
        ok=True,
    )
    snap = get_llm_metrics_snapshot()
    assert "claude-sonnet-4-6" in snap["by_role"]


def test_deepseek_price_registered():
    cost = estimate_cost_usd("deepseek-v4-flash", 1_000_000, 1_000_000)
    assert cost == pytest.approx(0.14 + 0.28, rel=1e-3)


# ── Budget: units (regression — original gate preserved) ────────────────────
def test_units_ledger_behaviour_preserved(tmp_path: Path):
    gov = BudgetGovernor(daily_ceiling_units=10.0, state_dir=tmp_path)
    assert gov.spent_today() == 0.0
    assert gov.can_spend(4.0) is True
    assert gov.record(4.0) == 4.0
    assert gov.spent_today() == 4.0
    assert gov.remaining() == 6.0
    assert gov.can_spend(7.0) is False  # would breach
    assert gov.record(7.0) == 4.0  # refused, unchanged


def test_units_shadow_ceiling_zero_blocks_all(tmp_path: Path):
    gov = BudgetGovernor(daily_ceiling_units=0.0, state_dir=tmp_path)
    assert gov.can_spend(1.0) is False


# ── Budget: USD + kill-switch (M2) ──────────────────────────────────────────
def test_usd_ledger_and_kill_switch(tmp_path: Path):
    gov = BudgetGovernor(daily_ceiling_units=0.0, state_dir=tmp_path, daily_usd_ceiling=1.0)
    assert gov.kill_switch_tripped() is False
    assert gov.record_usd(0.5, provider="llm") == pytest.approx(0.5)
    assert gov.kill_switch_tripped() is False
    gov.record_usd(0.6, provider="google")
    assert gov.spent_usd_today() == pytest.approx(1.1)
    assert gov.kill_switch_tripped() is True
    by_provider = gov.spent_usd_by_provider()
    assert by_provider["llm"] == pytest.approx(0.5)
    assert by_provider["google"] == pytest.approx(0.6)


def test_usd_kill_switch_inert_without_ceiling(tmp_path: Path):
    gov = BudgetGovernor(daily_ceiling_units=0.0, state_dir=tmp_path)  # no usd ceiling
    gov.record_usd(100.0)
    assert gov.kill_switch_tripped() is False


def test_usd_cap_derives_hard_unit_ceiling(tmp_path: Path):
    """A USD daily cap becomes a HARD per-call unit gate (so a cycle can't
    overshoot the dollar cap before the cycle-end kill-switch sees it). $25 @
    $0.02/unit → a 1250-unit ceiling enforced by `try_spend`."""
    gov = BudgetGovernor(
        daily_ceiling_units=1_000_000.0,  # effectively "unlimited" units
        state_dir=tmp_path,
        daily_usd_ceiling=25.0,
        usd_per_cost_unit=0.02,
    )
    assert gov.ceiling_units == pytest.approx(1250.0)  # min(1e6, 25/0.02)
    assert gov.try_spend(1000.0) is True   # under the derived cap
    assert gov.try_spend(300.0) is False   # 1000+300 > 1250 → hard pre-gate stop
    assert gov.try_spend(250.0) is True    # exactly reaches the cap


def test_usd_cap_derivation_inert_without_rate(tmp_path: Path):
    """No `usd_per_cost_unit` → the derivation is skipped (backward-compatible:
    the unit ceiling is left exactly as configured)."""
    gov = BudgetGovernor(
        daily_ceiling_units=1000.0, state_dir=tmp_path, daily_usd_ceiling=25.0
    )
    assert gov.ceiling_units == pytest.approx(1000.0)


def test_per_provider_envelope_trips(tmp_path: Path):
    gov = BudgetGovernor(
        daily_ceiling_units=0.0,
        state_dir=tmp_path,
        daily_usd_ceiling=0.0,  # daily ceiling inert
        provider_usd_ceilings={"google": 0.5},
    )
    gov.record_usd(0.4, provider="google")
    assert gov.kill_switch_tripped() is False
    gov.record_usd(0.2, provider="google")  # 0.6 >= 0.5
    assert gov.kill_switch_tripped() is True


def test_units_and_usd_share_one_ledger(tmp_path: Path):
    gov = BudgetGovernor(daily_ceiling_units=10.0, state_dir=tmp_path, daily_usd_ceiling=5.0)
    gov.record(3.0)
    gov.record_usd(2.0, provider="llm")
    # both survive a round-trip through the shared per-day file
    assert gov.spent_today() == 3.0
    assert gov.spent_usd_today() == pytest.approx(2.0)


# ── Telemetry bus ────────────────────────────────────────────────────────────
def test_emit_event_appends_jsonl(tmp_path: Path):
    bus = tmp_path / "swarm_telemetry.jsonl"
    gov = BudgetGovernor(daily_ceiling_units=0.0, state_dir=tmp_path, telemetry_path=bus)
    gov.emit_event({"kind": "cycle_start", "region": "r1"})
    gov.emit_event({"kind": "cycle_end", "region": "r1", "candidates": 7})
    lines = bus.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 2
    import json

    first = json.loads(lines[0])
    assert first["kind"] == "cycle_start" and "ts" in first


def test_emit_event_noop_without_path(tmp_path: Path):
    gov = BudgetGovernor(daily_ceiling_units=0.0, state_dir=tmp_path)
    gov.emit_event({"kind": "x"})  # must not raise
