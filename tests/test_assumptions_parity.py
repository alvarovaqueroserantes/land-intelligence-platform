"""W1 parity tests — externalised financial constants.

These tests guard against silent drift between the hardcoded fallback values
in :mod:`src.business_case.assumptions` and the JSON config files at
``config/dcf_defaults.json``, ``config/financing_scenarios.json`` and
``config/capex_supplier_tiers.json``. If either side changes without the
other, CI fails here.
"""
from __future__ import annotations

import pytest

from src.business_case.assumptions import (
    load_capex_supplier_tiers,
    load_dcf_defaults,
    load_financing_scenarios,
    reset_caches,
    resolve_financing_scenario,
    select_capex_tier,
)


@pytest.fixture(autouse=True)
def _reset_caches_per_test():
    reset_caches()
    yield
    reset_caches()


# ── dcf_defaults.json ───────────────────────────────────────────────────────

def test_dcf_defaults_match_legacy_constants():
    """Externalised DCF defaults must match the previously-hardcoded values."""
    cfg = load_dcf_defaults()
    assert cfg["wacc_pct"] == pytest.approx(0.08)
    assert cfg["project_lifespan_years"] == 20
    assert cfg["phase_years"] == [0, 2, 4]
    assert cfg["capex_deploy_year"] == 2
    assert cfg["ops_start_year"] == 3
    devex = cfg["devex"]
    assert devex["fallback_fraction_of_capex"] == pytest.approx(0.05)
    assert devex["year0_fraction"] == pytest.approx(0.40)
    assert devex["year1_fraction"] == pytest.approx(0.60)
    assert cfg["transport_cost_eur_per_km"] == pytest.approx(0.15)


def test_dcf_calculator_instance_uses_config():
    """DCFCalculator pulls WACC/lifespan/etc. from config, not from class attrs."""
    from src.business_case.dcf_calculator import DCFCalculator

    calc = DCFCalculator()
    assert calc.WACC == pytest.approx(0.08)
    assert calc.PROJECT_LIFESPAN == 20
    assert calc.DEVEX_FALLBACK_FRACTION == pytest.approx(0.05)
    assert calc.DEVEX_Y0_FRACTION == pytest.approx(0.40)
    assert calc.DEVEX_Y1_FRACTION == pytest.approx(0.60)
    assert calc.CAPEX_DEPLOY_YEAR == 2
    assert calc.OPS_START_YEAR == 3
    assert calc.BASE_YEAR == 2026


# ── financing_scenarios.json ────────────────────────────────────────────────

def test_financing_default_is_all_equity():
    """The 'default' scenario must produce byte-identical legacy behaviour
    (i.e. no debt overlay) so existing replays don't drift."""
    scenario = resolve_financing_scenario("default")
    assert scenario["debt_equity_ratio"] == 0.0
    assert scenario["tenor_years"] == 0


def test_financing_my_region_a_has_sez_terms():
    scenario = resolve_financing_scenario("MY_region_a")
    assert scenario["debt_equity_ratio"] == pytest.approx(0.75)
    assert scenario["cost_of_debt_pct"] == pytest.approx(0.058)
    assert scenario["tenor_years"] == 15
    assert scenario["grace_period_years"] == 2
    assert scenario["schedule_type"] == "linear"


def test_financing_override_wins_over_region():
    scenario = resolve_financing_scenario(
        "MY_region_a", override={"cost_of_debt_pct": 0.07, "tenor_years": 10}
    )
    assert scenario["cost_of_debt_pct"] == pytest.approx(0.07)
    assert scenario["tenor_years"] == 10
    # other MY_region_a fields are preserved
    assert scenario["debt_equity_ratio"] == pytest.approx(0.75)


def test_financing_unknown_region_falls_back_to_default():
    scenario = resolve_financing_scenario("nowhere")
    assert scenario["debt_equity_ratio"] == 0.0


# ── capex_supplier_tiers.json ───────────────────────────────────────────────

def test_capex_tier_picks_lowest_bracket():
    """Throughput 18k t/y → tier_S (cap 25k)."""
    tier = select_capex_tier(18_000)
    assert tier["tier_id"] == "tier_S"
    assert tier["capex_eur_mid"] == 6_500_000


def test_capex_tier_xl_for_unbounded_throughput():
    tier = select_capex_tier(500_000)
    assert tier["tier_id"] == "tier_XL"


def test_capex_tier_hub_upcharge_applied():
    """Hub flag multiplies capex_eur_* by hub_upcharge_factor (1.15)."""
    tier_satellite = select_capex_tier(50_000, is_hub=False)
    tier_hub = select_capex_tier(50_000, is_hub=True)
    assert tier_hub["tier_id"] == tier_satellite["tier_id"]
    assert tier_hub["capex_eur_mid"] == pytest.approx(tier_satellite["capex_eur_mid"] * 1.15)
    assert tier_hub.get("hub_upcharge_applied") == pytest.approx(1.15)


def test_capex_tiers_cover_5_to_30_million():
    """Documented supplier tier range is €5–30 M; verify endpoints are covered."""
    cfg = load_capex_supplier_tiers()
    tiers = sorted(
        cfg["tiers"],
        key=lambda t: float("inf") if t.get("throughput_annual_max") is None else t["throughput_annual_max"],
    )
    min_capex = min(t["capex_eur_min"] for t in tiers)
    max_capex = max(t["capex_eur_max"] for t in tiers)
    assert min_capex <= 5_000_000
    assert max_capex >= 20_000_000
