"""Modular-home suitability scorer — deterministic, offline."""
from __future__ import annotations

from types import SimpleNamespace

from src.agentic_layer.services.modular_suitability import (
    load_modular_profile,
)
from src.agentic_layer.services.modular_suitability import (
    score_modular_suitability as score,
)


def test_ideal_residential_parcel_scores_high_and_suitable():
    s = score(
        {"land_use_official": "residential", "registered_area_sqm": 1200, "terrain_slope_pct": 4, "flood_risk_rating": "low"}
    )
    assert s.suitable is True
    assert s.score >= 0.9
    assert any("ideal modular range" in r for r in s.reasons)


def test_non_residential_zoning_is_unsuitable():
    s = score({"land_use_official": "industrial", "area_sqm": 1200})
    assert s.suitable is False
    assert s.score < 0.5


def test_plot_size_gates():
    assert score({"current_zoning_type": "residential", "area_sqm": 120}).suitable is False  # too small
    assert score({"current_zoning_type": "residential", "area_sqm": 999999}).suitable is False  # too large


def test_buildability_gates():
    assert score({"land_use_official": "residential", "area_sqm": 1200, "terrain_slope_pct": 25}).suitable is False
    assert score({"land_use_official": "residential", "area_sqm": 1200, "flood_risk_rating": "extreme"}).suitable is False
    assert score({"land_use_official": "residential", "area_sqm": 1200, "high_voltage_intersect": True}).suitable is False


def test_unknown_data_is_soft_neutral_not_rejected():
    s = score({})
    assert s.suitable is True  # nothing disqualifying, but not confident
    assert 0.3 < s.score < 0.8


def test_custom_zoning_token_via_profile_override():
    # No localized term is hardcoded: a registry that returns a custom land-use
    # code is supported purely by supplying tokens via a profile override — general
    # and country-agnostic. Without the override, the custom code is not residential.
    profile = {**load_modular_profile(), "residential_zoning_tokens": ["customres"]}
    assert score({"land_use_official": "customres-a1", "area_sqm": 800}, profile).suitable is True
    assert score({"land_use_official": "customres-a1", "area_sqm": 800}).suitable is False


def test_orchestrator_modular_pass_flag_gated(monkeypatch):
    from src.agentic_layer.land_discovery_orchestrator import LandDiscoveryOrchestrator

    orch = LandDiscoveryOrchestrator()
    ctx = SimpleNamespace(country_iso2="XX")
    state = {"land_candidates": [{"land_use_official": "residential", "registered_area_sqm": 1000}]}

    monkeypatch.delenv("REOS_MODULAR_FOCUS", raising=False)
    orch._score_modular(ctx, state)
    assert "modular_suitability_score" not in state["land_candidates"][0]  # flag off

    monkeypatch.setenv("REOS_MODULAR_FOCUS", "1")
    orch._score_modular(ctx, state)
    c = state["land_candidates"][0]
    assert c["modular_suitability_score"] >= 0.9
    assert c["modular_suitable"] is True
    assert c["modular_suitability_reasons"]
