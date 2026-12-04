"""H1 integration tests — the qualify path lifts candidates to Tier-1
when the H1 evidence enrichment encodes a verdict into the blob."""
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
    """H2.B persistence is on by default and would otherwise leak state
    across tests. Point each test at its own tmp KG file."""
    monkeypatch.setenv("REOS_ENTITY_CAPACITY_KG_PATH", str(tmp_path / "kg.sqlite3"))
    reset_entity_capacity_kg_singleton()
    yield
    reset_entity_capacity_kg_singleton()


def _make_result(**overrides):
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


# ── Path 1: explicit gdv from H1 header → Tier-1 ────────────────────────

def test_h1_explicit_gdv_promotes_to_web_evidence_cited():
    # `contains_explicit_gdv` / `gdv` are the stable evidence-grading
    # slots; on land the scalar carries a gross development value (GDV).
    blob = (
        "[H1_VERDICT grade=contains_explicit_gdv gdv=8500000.0 "
        "confidence=0.90 source=retrieval_evaluator "
        "citation_url=https://op.example.com/report.pdf]\n"
        "- Listing (https://op.example.com/report.pdf): buildable GDV ~8.5M."
    )
    listing = {"company_name": "Test Mill", "lat": 1.0, "lon": 100.0, "category": "industrial_land"}
    updated = _agent()._apply_specialist_override(
        result=_make_result(), listing=listing, web_evidence=blob,
    )
    assert updated.valuation_tier == "web_evidence_cited"
    # 8.5M is within the industrial_land GDV band (1M–500M) → unclamped.
    assert 8_000_000 < updated.estimated_gdv < 9_000_000
    assert "example.com" in (updated.valuation_citation or "")
    assert updated.confidence_score >= 0.85
    assert updated.specialist_audit is not None
    assert updated.specialist_audit["tier"] == "web_evidence_cited"


# ── Path 2: capacity proxy → factor scaled → Tier-1 ─────────────────────────

def test_h1_capacity_proxy_falls_through_to_specialist_scaled_estimate():
    # On land there is no physical-capacity proxy → factor mapping (GDV is
    # computed directly from cited area × price × FAR inside the specialist),
    # so a `contains_capacity_proxy` verdict short-circuits the H1 path and the
    # specialist's normal scaled-estimate valuation runs instead.
    blob = (
        "[H1_VERDICT grade=contains_capacity_proxy parcel_size_proxy=60.0 "
        "confidence=0.75 source=retrieval_evaluator "
        "citation_url=https://op.example.com/2023-AR.html]"
    )
    listing = {"company_name": "Test Mill", "lat": 1.0, "lon": 100.0, "category": "industrial_land"}
    updated = _agent()._apply_specialist_override(
        result=_make_result(), listing=listing, web_evidence=blob,
    )
    assert updated.valuation_tier == "scaled_estimate"
    # Representative-parcel GDV from the industrial_land corpus valuation_factors.
    assert updated.estimated_gdv is not None
    assert updated.estimated_gdv > 0


# ── Path 3: PDF extraction t/month wins over blob value ─────────────────────

def test_h1_pdf_gdv_takes_precedence():
    blob = (
        "[H1_VERDICT grade=contains_explicit_gdv gdv=5000000.0 "
        "confidence=0.90 source=retrieval_evaluator "
        "citation_url=https://snippet.example.com]\n"
        "[H1_PDF url=https://op.example.com/AR.pdf gdv=11000000.0 page=42 method=regex_explicit]"
    )
    listing = {"company_name": "Test Mill", "lat": 1.0, "lon": 100.0, "category": "industrial_land"}
    updated = _agent()._apply_specialist_override(
        result=_make_result(), listing=listing, web_evidence=blob,
    )
    # Specialist clamps to the industrial_land GDV band (1M–500M); 11M is in band → stays.
    assert updated.valuation_tier == "web_evidence_cited"
    assert 10_000_000 < updated.estimated_gdv < 12_000_000
    assert updated.specialist_audit.get("inputs", {}).get("pdf_method") == "regex_explicit"
    assert updated.valuation_citation == "https://op.example.com/AR.pdf"


# ── Path 4: H1 verdict does NOT override Tier-1 LLM verdict ─────────────────

def test_h1_does_not_override_existing_llm_web_evidence_cited():
    """LLM-cited Tier-1 wins over the regex pipeline."""
    blob = (
        "[H1_VERDICT grade=contains_explicit_gdv gdv=8500.0 "
        "confidence=0.90 source=retrieval_evaluator citation_url=https://x.com]"
    )
    listing = {"company_name": "Test Mill", "lat": 1.0, "lon": 100.0, "category": "industrial_land"}
    result = _make_result(
        valuation_tier="web_evidence_cited",
        estimated_gdv=12345.0,
        valuation_citation="LLM extracted from Bloomberg article",
        confidence_score=0.82,
    )
    updated = _agent()._apply_specialist_override(
        result=result, listing=listing, web_evidence=blob,
    )
    # Preserved — same object, not the H1 number.
    assert updated.valuation_tier == "web_evidence_cited"
    assert updated.estimated_gdv == 12345.0
    assert "Bloomberg" in updated.valuation_citation


# ── Path 5: H1 verdict does NOT override inventory_gdv ───────────────

def test_h1_does_not_override_reference_inventory_data():
    blob = (
        "[H1_VERDICT grade=contains_explicit_gdv gdv=8500.0 "
        "confidence=0.90 source=retrieval_evaluator citation_url=https://x.com]"
    )
    listing = {"company_name": "Test Mill", "lat": 1.0, "lon": 100.0, "category": "industrial_land"}
    result = _make_result(
        valuation_tier="inventory_gdv",
        estimated_gdv=4500.0,
        confidence_score=0.55,
    )
    updated = _agent()._apply_specialist_override(
        result=result, listing=listing, web_evidence=blob,
    )
    assert updated.valuation_tier == "inventory_gdv"
    assert updated.estimated_gdv == 4500.0


# ── Path 6: NO H1 header → legacy specialist factor scaling ─────────────────

def test_no_h1_header_falls_through_to_specialist():
    blob = "Some Mill Google Maps card; no structured headers here."
    listing = {"company_name": "Test Mill", "lat": 1.0, "lon": 100.0, "category": "industrial_land"}
    updated = _agent()._apply_specialist_override(
        result=_make_result(), listing=listing, web_evidence=blob,
    )
    # Should land on scaled_estimate (default operator proxy) or
    # public_registry_lookup if the Cadastre CSV has a near match.
    assert updated.valuation_tier in {"scaled_estimate", "public_registry_lookup"}
    # The H1 audit dict should NOT be present.
    if updated.specialist_audit:
        assert updated.specialist_audit.get("inputs", {}).get("h1_grade") is None


# ── Path 7: GENERIC_LISTING grade → no upgrade, falls to legacy path ────────

def test_h1_generic_listing_does_not_upgrade():
    blob = (
        "[H1_VERDICT grade=generic_listing confidence=0.40 source=retrieval_evaluator "
        "citation_url=https://maps.google.com/x]\n"
        "- Mill (https://maps.google.com/x): Address: 123 Main."
    )
    listing = {"company_name": "Test Mill", "lat": 1.0, "lon": 100.0, "category": "industrial_land"}
    updated = _agent()._apply_specialist_override(
        result=_make_result(), listing=listing, web_evidence=blob,
    )
    # Generic listing → no upgrade → falls through to legacy specialist path.
    assert updated.valuation_tier in {"scaled_estimate", "public_registry_lookup"}


# ── Constitutional clamping ─────────────────────────────────────────────────

def test_h1_clamps_out_of_band_explicit_gdv():
    """A regex hit yielding an 800M GDV must be clamped to the industrial_land
    price-bounds ceiling (500M)."""
    blob = (
        "[H1_VERDICT grade=contains_explicit_gdv gdv=800000000.0 "
        "confidence=0.90 source=retrieval_evaluator citation_url=https://x.com]"
    )
    listing = {"company_name": "Mega Parcel", "lat": 1.0, "lon": 100.0, "category": "industrial_land"}
    updated = _agent()._apply_specialist_override(
        result=_make_result(), listing=listing, web_evidence=blob,
    )
    assert updated.valuation_tier == "web_evidence_cited"
    # industrial_land GDV ceiling is 500M.
    assert updated.estimated_gdv <= 500_000_000.0
    warns = updated.specialist_audit.get("warnings") or []
    assert any("ceiling" in w for w in warns)


# ── Unknown category → no H1 upgrade ────────────────────────────────────────

def test_h1_unknown_category_returns_unchanged():
    blob = (
        "[H1_VERDICT grade=contains_explicit_gdv gdv=8500.0 "
        "confidence=0.90 source=retrieval_evaluator citation_url=https://x.com]"
    )
    listing = {"company_name": "Whatever", "lat": 1.0, "lon": 100.0}
    result = _make_result(category="textile_recycling")
    updated = _agent()._apply_specialist_override(
        result=result, listing=listing, web_evidence=blob,
    )
    # Specialist lookup fails → returns result object unchanged.
    assert updated is result
