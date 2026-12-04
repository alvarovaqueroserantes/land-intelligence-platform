"""Integration test for the G3 post-LLM specialist hook in _qualify_candidate."""
from __future__ import annotations

import pytest

from src.agentic_layer.land_intel_agent import (
    LandIntelAgent,
    QualifiedDiscoveryCandidate,
)
from src.agentic_layer.services.entity_capacity_kg import (
    reset_entity_capacity_kg_singleton,
)


@pytest.fixture(autouse=True)
def _isolated_kg(tmp_path, monkeypatch):
    """H2.B persistence is on by default and would otherwise leak prior
    test runs into the seed-on-load path of these G3 tests."""
    monkeypatch.setenv("REOS_ENTITY_CAPACITY_KG_PATH", str(tmp_path / "kg.sqlite3"))
    reset_entity_capacity_kg_singleton()
    yield
    reset_entity_capacity_kg_singleton()


def _make_result(**overrides):
    """Build a baseline LLM verdict for testing."""
    defaults = dict(
        company_name="Test Mill",
        category="industrial_land",
        estimated_gdv=None,
        valuation_tier="no_info_extracted",
        valuation_citation=None,
        land_relevance_score=0.9,
        treatability="high",
        handling_difficulty="medium",
        contact_priority="high",
        confidence_score=0.5,
        reasoning="Initial LLM verdict",
    )
    defaults.update(overrides)
    return QualifiedDiscoveryCandidate(**defaults)


def _agent() -> LandIntelAgent:
    return LandIntelAgent.__new__(LandIntelAgent)


# ── Override path ───────────────────────────────────────────────────────────

def test_specialist_overrides_no_info_extracted():
    # No evidence → the LandValuationSpecialist falls back to its corpus
    # scaled estimate (a representative-parcel GDV), overriding the LLM's
    # `no_info_extracted` verdict. (The legacy public-registry/Cadastre tier has no
    # land analog — the land specialist tops out at scaled_estimate here.)
    result = _make_result()
    listing = {
        "company_name": "Example Operator Ltd Example Site",
        "lat": 10.5,
        "lon": 20.5,
        "category": "industrial_land",
    }
    updated = _agent()._apply_specialist_override(
        result=result, listing=listing, web_evidence=None,
    )
    assert updated.valuation_tier == "scaled_estimate"
    assert updated.estimated_gdv is not None
    assert updated.estimated_gdv > 0
    assert updated.confidence_score >= 0.45  # lifted by the specialist confidence floor
    assert updated.specialist_audit is not None


def test_specialist_overrides_scaled_estimate():
    """A weak LLM scaled_estimate also gets the specialist's sourced GDV scale."""
    result = _make_result(
        valuation_tier="scaled_estimate",
        estimated_gdv=5000.0,
        confidence_score=0.30,
    )
    listing = {
        "company_name": "Example Operator Ltd Example Site",
        "lat": 10.5, "lon": 20.5,
        "category": "industrial_land",
    }
    updated = _agent()._apply_specialist_override(
        result=result, listing=listing, web_evidence=None,
    )
    assert updated.valuation_tier == "scaled_estimate"
    assert updated.confidence_score > 0.30  # lifted by specialist floor


# ── Preserved-tier path ─────────────────────────────────────────────────────

def test_specialist_does_not_override_inventory_gdv():
    """operator-curated data wins — specialist must not touch it."""
    result = _make_result(
        valuation_tier="inventory_gdv",
        estimated_gdv=4500.0,
        confidence_score=0.55,
    )
    listing = {
        "company_name": "Example Operator Ltd Example Site",
        "lat": 10.5, "lon": 20.5,
        "category": "industrial_land",
    }
    updated = _agent()._apply_specialist_override(
        result=result, listing=listing, web_evidence=None,
    )
    assert updated.valuation_tier == "inventory_gdv"
    assert updated.estimated_gdv == 4500.0
    assert updated.specialist_audit is None


def test_specialist_does_not_override_llm_web_evidence_cited():
    """An LLM-cited number wins over specialist regex (LLM has more context)."""
    result = _make_result(
        valuation_tier="web_evidence_cited",
        estimated_gdv=7500.0,
        confidence_score=0.80,
        valuation_citation="Brave snippet: '250 tonnes per day' from operator's annual report",
    )
    listing = {
        "company_name": "Example Operator Ltd Example Site",
        "lat": 10.5, "lon": 20.5,
        "category": "industrial_land",
    }
    updated = _agent()._apply_specialist_override(
        result=result, listing=listing, web_evidence=None,
    )
    assert updated.valuation_tier == "web_evidence_cited"
    assert updated.estimated_gdv == 7500.0


# ── No-specialist path ──────────────────────────────────────────────────────

def test_unknown_category_leaves_result_unchanged():
    result = _make_result(category="textile_recycling")  # not a known specialist
    listing = {"company_name": "Textile Co", "lat": 1.0, "lon": 1.0}
    updated = _agent()._apply_specialist_override(
        result=result, listing=listing, web_evidence=None,
    )
    assert updated is result  # exact same object


# ── Web-evidence blob is parsed ─────────────────────────────────────────────

def test_specialist_picks_up_inline_web_evidence_blob():
    """When the qualify path passes a flat web_evidence string, the
    LandValuationSpecialist's land-signal regex pulls the area + price out and
    lifts the candidate to a cited GDV (web_evidence_cited)."""
    result = _make_result(
        valuation_tier="no_info_extracted",
        estimated_gdv=None,
    )
    listing = {"company_name": "Random Parcel", "lat": 5.0, "lon": 100.0, "category": "industrial_land"}
    blob = "Listing cites a 5,000 sqm industrial plot at RM 1,200 per sqm."
    updated = _agent()._apply_specialist_override(
        result=result, listing=listing, web_evidence=blob,
    )
    assert updated.valuation_tier == "web_evidence_cited"
    # 5,000 m² × FAR 1.5 × RM 1,200/m² = GDV 9,000,000 (within the band).
    assert updated.estimated_gdv == pytest.approx(9_000_000.0)
