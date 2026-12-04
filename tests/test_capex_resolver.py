"""W7 — Per-plant CAPEX tier resolver tests."""
from __future__ import annotations

import pytest

from src.business_case.assumptions import reset_caches
from src.business_case.capex_resolver import (
    resolve_facility_capex,
    use_variable_capex_enabled,
)


@pytest.fixture(autouse=True)
def _reset():
    reset_caches()
    yield
    reset_caches()


def test_satellite_tier_picked_for_small_throughput():
    detail = resolve_facility_capex({}, 18_000, is_hub=False)
    assert detail["tier_id"] == "tier_S"
    # tier_S mid = 6.5M
    assert detail["capex_eur"] == pytest.approx(6_500_000)
    assert detail["hub_upcharge_applied"] == pytest.approx(1.0)


def test_hub_upcharge_15_percent():
    sat = resolve_facility_capex({}, 50_000, is_hub=False)
    hub = resolve_facility_capex({}, 50_000, is_hub=True)
    assert hub["tier_id"] == sat["tier_id"]
    assert hub["capex_eur"] == pytest.approx(sat["capex_eur"] * 1.15)
    assert hub["hub_upcharge_applied"] == pytest.approx(1.15)


def test_pipeline_capex_adds_to_hub_capex():
    detail = resolve_facility_capex({}, 50_000, is_hub=True, pipeline_capex_eur=320_000)
    sat = resolve_facility_capex({}, 50_000, is_hub=False)
    expected = sat["capex_eur"] * 1.15 + 320_000
    assert detail["capex_eur"] == pytest.approx(expected)
    assert detail["pipeline_capex_eur"] == pytest.approx(320_000)


def test_xl_tier_for_unbounded_throughput():
    detail = resolve_facility_capex({}, 1_000_000, is_hub=True)
    assert detail["tier_id"] == "tier_XL"


def test_rationale_contains_throughput_and_tier():
    detail = resolve_facility_capex({}, 50_000, is_hub=True)
    assert "50000" in detail["rationale"] or "50,000" in detail["rationale"]
    assert "tier_" in detail["rationale"]
    assert "hub upcharge" in detail["rationale"]


def test_feature_flag_currently_on():
    """Variable CAPEX was flipped ON in the 25 May post-W19 deployment
    (config/business_case_assumptions.json → objective_toggles.use_variable_capex).
    Flipping it back to False is supported and restores the legacy flat
    €12M / €1.5M ALNS behaviour."""
    assert use_variable_capex_enabled() is True
