"""Tests for the H2.C Self-RAG IsSup demotion rule."""
from __future__ import annotations

from src.agentic_layer.land_intel_agent import (
    LandIntelAgent,
    QualifiedDiscoveryCandidate,
)


def _make(**overrides):
    defaults = dict(
        company_name="X", category="industrial_land",
        estimated_gdv=10000.0,
        valuation_tier="web_evidence_cited",
        valuation_citation="https://x.com",
        land_relevance_score=0.9, treatability="high",
        handling_difficulty="medium", contact_priority="high",
        confidence_score=0.85,
        reasoning="LLM verdict",
        gdv_support="strong",
    )
    defaults.update(overrides)
    return QualifiedDiscoveryCandidate(**defaults)


def _agent() -> LandIntelAgent:
    return LandIntelAgent.__new__(LandIntelAgent)


def test_strong_support_is_preserved():
    result = _make(gdv_support="strong")
    out = _agent()._apply_h2c_support_demotion(result)
    assert out.valuation_tier == "web_evidence_cited"
    assert out.estimated_gdv == 10000.0


def test_weak_support_demotes_to_scaled_estimate():
    result = _make(gdv_support="weak")
    out = _agent()._apply_h2c_support_demotion(result)
    assert out.valuation_tier == "scaled_estimate"
    # GDV value is preserved — the specialist hook will run
    # afterwards if needed to overwrite.
    assert out.estimated_gdv == 10000.0
    assert "H2.C demotion" in out.reasoning


def test_uncited_support_demotes_to_no_info_and_nulls_value():
    result = _make(gdv_support="uncited")
    out = _agent()._apply_h2c_support_demotion(result)
    assert out.valuation_tier == "no_info_extracted"
    assert out.estimated_gdv is None
    assert out.valuation_citation is None


def test_demotion_only_fires_on_web_evidence_cited():
    """A 'weak' self-grade on an already-scaled_estimate row stays put."""
    result = _make(
        valuation_tier="scaled_estimate",
        gdv_support="weak",
    )
    out = _agent()._apply_h2c_support_demotion(result)
    assert out.valuation_tier == "scaled_estimate"
    assert out.estimated_gdv == 10000.0


def test_default_support_value_is_strong():
    """Schema default keeps legacy behaviour for runs without the field."""
    result = QualifiedDiscoveryCandidate(
        company_name="X", category="industrial_land",
        estimated_gdv=8000.0,
        valuation_tier="web_evidence_cited",
        valuation_citation="https://x.com",
        land_relevance_score=0.9, treatability="high",
        handling_difficulty="medium", contact_priority="high",
        confidence_score=0.85,
        reasoning="(legacy)",
    )
    assert result.gdv_support == "strong"
    out = _agent()._apply_h2c_support_demotion(result)
    assert out.valuation_tier == "web_evidence_cited"
