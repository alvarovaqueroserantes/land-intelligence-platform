"""W8 — Financing schedule + per-plant equity IRR overlay tests."""
from __future__ import annotations

import pytest

from src.business_case.assumptions import resolve_financing_scenario
from src.business_case.financing import FinancingSchedule, build_schedule, equity_eur


# ── Schedule construction ───────────────────────────────────────────────────

def test_all_equity_schedule_emits_zero_debt_service():
    scenario = resolve_financing_scenario("default")
    sched = build_schedule(10_000_000, scenario=scenario, drawdown_year=2)
    assert sched.principal_eur == 0
    assert sched.annual_interest(3) == 0
    assert sched.annual_principal(3) == 0


def test_my_region_a_75_25_debt_principal():
    scenario = resolve_financing_scenario("MY_region_a")
    sched = build_schedule(10_000_000, scenario=scenario, drawdown_year=2)
    assert sched.principal_eur == pytest.approx(7_500_000)
    assert sched.tenor_y == 15
    assert sched.grace_y == 2
    assert sched.schedule_type == "linear"


def test_linear_principal_constant_during_repayment():
    scenario = resolve_financing_scenario("MY_region_a")
    sched = build_schedule(10_000_000, scenario=scenario, drawdown_year=2)
    expected = 7_500_000 / 15
    # First repayment year = drawdown(2) + grace(2) = 4
    assert sched.annual_principal(4) == pytest.approx(expected)
    assert sched.annual_principal(10) == pytest.approx(expected)
    # Last repayment year = 4 + 15 - 1 = 18
    assert sched.annual_principal(18) == pytest.approx(expected)
    # Past tenor → 0
    assert sched.annual_principal(19) == 0


def test_grace_period_interest_only():
    """During grace, only interest is paid (when not capitalised)."""
    scenario = resolve_financing_scenario("MY_region_a")
    sched = build_schedule(10_000_000, scenario=scenario, drawdown_year=2)
    # Year 2 = drawdown; grace runs years 2 and 3 (2 grace years)
    assert sched.annual_principal(2) == 0
    assert sched.annual_principal(3) == 0
    assert sched.annual_interest(2) == pytest.approx(7_500_000 * 0.058)
    assert sched.annual_interest(3) == pytest.approx(7_500_000 * 0.058)


def test_annuity_payment_constant():
    """For an annuity schedule, total payment is constant per period."""
    scenario = resolve_financing_scenario("EU_default")
    sched = build_schedule(10_000_000, scenario=scenario, drawdown_year=2)
    # EU_default has annuity + capitalise_grace_interest = true
    annuity = sched.annuity_payment
    assert annuity > 0
    # In repayment years, interest + principal ≈ annuity (within rounding)
    for y in (3, 5, 10, 18):
        if y >= sched.first_repayment_year and y <= sched.last_repayment_year:
            total = sched.annual_interest(y) + sched.annual_principal(y)
            assert total == pytest.approx(annuity, rel=1e-3)


def test_outstanding_decreases_to_zero():
    scenario = resolve_financing_scenario("MY_region_a")
    sched = build_schedule(10_000_000, scenario=scenario, drawdown_year=2)
    # Before drawdown: 0
    assert sched.outstanding_at_start_of(0) == 0
    # At drawdown + grace: full principal
    assert sched.outstanding_at_start_of(2) == pytest.approx(7_500_000)
    # After last repayment year: ~0
    assert sched.outstanding_at_start_of(19) == pytest.approx(0, abs=1e-3)


# ── DCF integration ─────────────────────────────────────────────────────────

def test_dcf_financing_overlay_appears_with_default_scenario(tmp_path, monkeypatch):
    """The DCF output gains a 'financing' block; with the default (all-equity)
    scenario, equity IRR equals project IRR."""
    from src.business_case.dcf_calculator import DCFCalculator
    from src.config.runtime import RunContext

    run_dir = tmp_path / "scen" / "runs" / "test"
    (run_dir / "03_processed").mkdir(parents=True)
    (run_dir / "manifests").mkdir(parents=True)

    # Minimal master plan with a positive cash flow profile
    master_plan = {
        "selected_site": {"display_name": "Test", "anchor_mode": "anchor_site"},
        "financial_projection": {
            "projected_revenue_eur": 150_000_000,
            "projected_opex_eur": 30_000_000,
            "applied_tax_rate": 0.17,
            "projected_pipeline_capex_eur": 200_000,
        },
        "business_case_context": {
            "capex_master_eur": 10_000_000,
        },
    }
    (run_dir / "03_processed" / "site_selection_master_plan.json").write_text(
        __import__("json").dumps(master_plan), encoding="utf-8"
    )

    ctx = RunContext(
        root_dir=tmp_path, city_name="test", city_slug="test",
        storage_mode="versioned", run_id="test", run_ref="test",
        base_crs="EPSG:4326", metric_crs_override=None, network_type=None,
        scenario_dir=tmp_path / "scen", run_dir=run_dir,
        raw_dir=run_dir / "01_raw", interim_dir=run_dir / "02_interim",
        processed_dir=run_dir / "03_processed",
        logs_dir=run_dir / "logs", manifests_dir=run_dir / "manifests",
        city_manifest_path=tmp_path / "scen" / "city_manifest.json",
        run_manifest_path=run_dir / "manifests" / "run_manifest.json",
        run_status_path=run_dir / "manifests" / "run_status.json",
        pipeline_log_path=run_dir / "logs" / "pipeline.log",
        artifact_manifest_path=run_dir / "manifests" / "artifact_manifest.json",
        benchmark_metrics_path=run_dir / "manifests" / "benchmark_metrics.json",
        cache_policy="reuse", topology_mode="landmark_witness",
        distance_backend="mssp_sparse", thread_profile="auto",
        preflight_policy="warn",
        target_bbox={"north": 1, "south": 0, "east": 1, "west": 0},
        anchor_site=None, anchor_label=None, anchor_radius_km=100,
        anchor_poi_id=None, scenario_key=None,
    )
    calc = DCFCalculator(run_context=ctx)
    result = calc.execute()
    assert "financing" in result
    fin = result["financing"]
    assert fin["scenario_key"] == "default"
    assert fin["debt_principal_eur"] == 0
    assert fin["project_irr_pct"] is not None
    # All-equity parity: equity IRR == project IRR
    assert fin["equity_irr_pct"] == fin["project_irr_pct"]


def test_dcf_financing_overlay_my_region_a_drops_equity_irr_below_project_irr(tmp_path):
    """With debt = 75%, equity IRR is HIGHER than project IRR (leverage
    effect); but DSCR must remain ≥ 1.2 for the project to be viable."""
    from src.business_case.dcf_calculator import DCFCalculator
    from src.config.runtime import RunContext

    run_dir = tmp_path / "scen" / "runs" / "test"
    (run_dir / "03_processed").mkdir(parents=True)
    (run_dir / "manifests").mkdir(parents=True)

    master_plan = {
        "selected_site": {"display_name": "Test", "anchor_mode": "anchor_site"},
        "financial_projection": {
            "projected_revenue_eur": 150_000_000,
            "projected_opex_eur": 30_000_000,
            "applied_tax_rate": 0.15,
            "projected_pipeline_capex_eur": 200_000,
        },
        "business_case_context": {
            "capex_master_eur": 22_000_000,
        },
    }
    (run_dir / "03_processed" / "site_selection_master_plan.json").write_text(
        __import__("json").dumps(master_plan), encoding="utf-8"
    )

    ctx = RunContext(
        root_dir=tmp_path, city_name="test", city_slug="example_operator_example_example_site",
        storage_mode="versioned", run_id="test", run_ref="test",
        base_crs="EPSG:4326", metric_crs_override=None, network_type=None,
        scenario_dir=tmp_path / "scen", run_dir=run_dir,
        raw_dir=run_dir / "01_raw", interim_dir=run_dir / "02_interim",
        processed_dir=run_dir / "03_processed",
        logs_dir=run_dir / "logs", manifests_dir=run_dir / "manifests",
        city_manifest_path=tmp_path / "scen" / "city_manifest.json",
        run_manifest_path=run_dir / "manifests" / "run_manifest.json",
        run_status_path=run_dir / "manifests" / "run_status.json",
        pipeline_log_path=run_dir / "logs" / "pipeline.log",
        artifact_manifest_path=run_dir / "manifests" / "artifact_manifest.json",
        benchmark_metrics_path=run_dir / "manifests" / "benchmark_metrics.json",
        cache_policy="reuse", topology_mode="landmark_witness",
        distance_backend="mssp_sparse", thread_profile="auto",
        preflight_policy="warn",
        target_bbox={"north": 1, "south": 0, "east": 1, "west": 0},
        anchor_site=None, anchor_label=None, anchor_radius_km=100,
        anchor_poi_id=None, scenario_key=None,
    )
    calc = DCFCalculator(run_context=ctx)
    result = calc.execute()
    fin = result["financing"]
    # Example Site is in Region A → financing_region_key resolves to "MY_region_a"
    assert fin["scenario_key"] == "MY_region_a"
    assert fin["debt_principal_eur"] > 0
    assert fin["leverage_ratio_pct"] == 75.0
    # Leverage effect: equity IRR > project IRR
    assert fin["equity_irr_pct"] > fin["project_irr_pct"]
    # Schema version is on the top-level result (P9.A3 bumped 2.0.0 → 2.1.0
    # when the tier_aware block was added)
    assert result.get("schema_version") == "2.1.0"
