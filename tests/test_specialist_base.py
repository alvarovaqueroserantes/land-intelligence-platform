"""Tests for the SpecialistAgent ABC + LandValuationVerdict + shared helpers."""
from __future__ import annotations

import pytest

from src.agentic_layer.specialists._base import (
    SpecialistAgent,
    ValuationTier,
    LandValuationVerdict,
    _UNIT_TO_MULTIPLIER,
)


# ── LandValuationVerdict dataclass ────────────────────────────────────────────────

def test_gdv_verdict_to_audit_dict_roundtrip():
    v = LandValuationVerdict(
        estimated_gdv=10296.0,
        tier=ValuationTier.PUBLIC_REGISTRY_LOOKUP,
        confidence=0.65,
        citation="Cadastre Annual Report 2024 §3.2",
        method_detail="45 units/hr × 352 hr/mo × 0.65 t industrial land/unit",
        inputs={"throughput_t_per_hour": 45.0},
        factor_block={"source": "Cadastre"},
        warnings=("specialist_clamp_ceiling: 35000 → 30000",),
    )
    d = v.to_audit_dict()
    assert d["tier"] == "public_registry_lookup"
    assert d["estimated_gdv"] == 10296.0
    assert d["confidence"] == 0.65
    assert "Cadastre" in d["citation"]
    assert d["inputs"]["throughput_t_per_hour"] == 45.0
    assert d["warnings"] == ["specialist_clamp_ceiling: 35000 → 30000"]


def test_gdv_verdict_handles_null_gdv():
    v = LandValuationVerdict(
        estimated_gdv=None,
        tier=ValuationTier.NO_INFO_EXTRACTED,
        confidence=0.20,
        citation=None,
        method_detail="no signal",
    )
    d = v.to_audit_dict()
    assert d["estimated_gdv"] is None
    assert d["tier"] == "no_info_extracted"


# ── Tier enum ───────────────────────────────────────────────────────────────

def test_all_expected_tiers_defined():
    expected = {
        "web_evidence_cited", "inventory_gdv", "public_registry_lookup",
        # H3.A — Sentinel-2 derived size proxy (sits between
        # public_registry_lookup and industry_code_inferred).
        "satellite_size_proxy",
        "industry_code_inferred", "scaled_estimate", "density_model",
        "no_info_extracted",
    }
    assert {t.value for t in ValuationTier} == expected


# ── Unit-multiplier table ───────────────────────────────────────────────────

def test_unit_multipliers_normalised_to_per_month():
    assert _UNIT_TO_MULTIPLIER["day"] == 30.0
    assert _UNIT_TO_MULTIPLIER["month"] == 1.0
    assert _UNIT_TO_MULTIPLIER["year"] == pytest.approx(1.0 / 12.0)
    assert _UNIT_TO_MULTIPLIER["tpd"] == 30.0
    assert _UNIT_TO_MULTIPLIER["tpm"] == 1.0
    assert _UNIT_TO_MULTIPLIER["tpy"] == pytest.approx(1.0 / 12.0)


# ── ABC enforcement ─────────────────────────────────────────────────────────

def test_specialist_agent_is_abstract():
    """Calling estimate_land_value on the base class raises NotImplementedError."""
    base = SpecialistAgent()
    with pytest.raises(NotImplementedError):
        base.estimate_land_value({})


# ── Evidence-regex helper ───────────────────────────────────────────────────

class _TestSpecialist(SpecialistAgent):
    """Concrete subclass for testing the shared helpers."""
    optimizer_category = "residential_land"


def test_evidence_regex_extracts_tonnes_per_day():
    spec = _TestSpecialist()
    ev = [{"source": "brave", "snippet": "the mill produces 800 tonnes per day of industrial land"}]
    gdv, citation = spec._scan_evidence_for_explicit_volume(ev)
    assert gdv == 800 * 30.0
    assert citation is not None


def test_evidence_regex_extracts_tonnes_per_year():
    spec = _TestSpecialist()
    ev = [{"source": "brave", "snippet": "Annual capacity is 60000 tonnes per year"}]
    gdv, _ = spec._scan_evidence_for_explicit_volume(ev)
    assert gdv == pytest.approx(60000 / 12.0)


def test_evidence_regex_tpd_shorthand():
    spec = _TestSpecialist()
    ev = [{"source": "brave", "snippet": "Plant operates at 500 tpd"}]
    gdv, _ = spec._scan_evidence_for_explicit_volume(ev)
    assert gdv == 500 * 30.0


def test_evidence_regex_returns_none_when_no_match():
    spec = _TestSpecialist()
    ev = [{"source": "brave", "snippet": "This says nothing about gdv"}]
    assert spec._scan_evidence_for_explicit_volume(ev) == (None, None)


def test_evidence_regex_handles_empty_list():
    spec = _TestSpecialist()
    assert spec._scan_evidence_for_explicit_volume([]) == (None, None)
    assert spec._scan_evidence_for_explicit_volume(None) == (None, None)


def test_evidence_regex_handles_comma_separated_numbers():
    spec = _TestSpecialist()
    ev = [{"source": "brave", "snippet": "Mill yields 1,500 tonnes per month"}]
    gdv, _ = spec._scan_evidence_for_explicit_volume(ev)
    assert gdv == 1500.0


# ── Constitutional clamping ─────────────────────────────────────────────────

def test_clamp_within_band_unchanged():
    spec = _TestSpecialist()  # uses residential_land GDV price_bounds: 500_000–300_000_000
    clamped, warnings = spec._constitutional_clamp(10_000_000.0)
    assert clamped == 10_000_000.0
    assert warnings == []


def test_clamp_above_ceiling():
    spec = _TestSpecialist()
    clamped, warnings = spec._constitutional_clamp(500_000_000.0)
    assert clamped == 300_000_000.0
    assert any("ceiling" in w for w in warnings)


def test_clamp_below_floor():
    spec = _TestSpecialist()
    clamped, warnings = spec._constitutional_clamp(100_000.0)
    assert clamped == 500_000.0
    assert any("floor" in w for w in warnings)
