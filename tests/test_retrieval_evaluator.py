"""Tests for the H1.A CRAG-style retrieval evaluator."""
from __future__ import annotations

import pytest

from src.agentic_layer.services.retrieval_evaluator import (
    EvidenceGrade,
    RetrievalEvaluator,
    get_retrieval_evaluator,
)


@pytest.fixture
def evaluator() -> RetrievalEvaluator:
    return RetrievalEvaluator()


# ── Explicit gdv ─────────────────────────────────────────────────────────

def test_explicit_tpd_extracts_correct_gdv(evaluator):
    blob = "Listing records 250 tonnes per day"
    v = evaluator.evaluate(blob, category="industrial_land")
    assert v.grade == EvidenceGrade.CONTAINS_EXPLICIT_GDV
    assert v.extracted_gdv == 7500.0  # 250 × 30


def test_explicit_tpm_passthrough(evaluator):
    blob = "Operator generates 4,200 tonnes per month."
    v = evaluator.evaluate(blob, category="industrial_land")
    assert v.grade == EvidenceGrade.CONTAINS_EXPLICIT_GDV
    assert v.extracted_gdv == 4200.0


def test_explicit_tpy_divides_by_12(evaluator):
    blob = "Annual output: 36000 tonnes per year"
    v = evaluator.evaluate(blob, category="industrial_land")
    assert v.grade == EvidenceGrade.CONTAINS_EXPLICIT_GDV
    assert v.extracted_gdv == pytest.approx(3000.0, abs=1)


def test_implausible_value_is_rejected(evaluator):
    """A regex-matched 5,000,000 t/day would round to 150M t/month — refuse."""
    blob = "Listing records 5,000,000 tonnes per day"  # absurd
    v = evaluator.evaluate(blob, category="industrial_land")
    # Should NOT be CONTAINS_EXPLICIT_GDV (filtered by sanity cap)
    assert v.grade != EvidenceGrade.CONTAINS_EXPLICIT_GDV


# ── Land-scale proxy (parcel area / price per sqm → GDV) ─────────────────────

def test_land_area_and_price_proxy(evaluator):
    blob = "Industrial plot of 5,000 sqm listed at RM 1,200 per sqm."
    v = evaluator.evaluate(blob, category="industrial_land")
    assert v.grade == EvidenceGrade.CONTAINS_CAPACITY_PROXY
    assert v.extracted_proxy["area_sqm"] == 5000.0
    assert v.extracted_proxy["price_per_sqm"] == 1200.0
    # area × price per sqm → gross development value
    assert v.extracted_proxy["gdv"] == pytest.approx(6_000_000.0, abs=1)


def test_land_area_only_proxy_acres(evaluator):
    blob = "Development land of 2.5 acres available for sale."
    v = evaluator.evaluate(blob, category="industrial_land")
    assert v.grade == EvidenceGrade.CONTAINS_CAPACITY_PROXY
    # 2.5 acres × 4046.86 m²/acre
    assert v.extracted_proxy["area_sqm"] == pytest.approx(10117.15, abs=0.1)
    # price not cited → area-only proxy, no gdv
    assert "gdv" not in v.extracted_proxy
    assert "price_per_sqm" not in v.extracted_proxy


def test_land_area_only_proxy_hectares(evaluator):
    blob = "Agricultural land parcel spanning 3 hectares near the highway."
    v = evaluator.evaluate(blob, category="agricultural_land")
    assert v.grade == EvidenceGrade.CONTAINS_CAPACITY_PROXY
    # 3 hectares × 10,000 m²/ha
    assert v.extracted_proxy["area_sqm"] == pytest.approx(30000.0, abs=0.1)


def test_land_price_only_proxy(evaluator):
    blob = "Commercial land priced at RM 1,500 per sqm."
    v = evaluator.evaluate(blob, category="commercial_land")
    assert v.grade == EvidenceGrade.CONTAINS_CAPACITY_PROXY
    assert v.extracted_proxy["price_per_sqm"] == 1500.0
    # parcel area not cited → price-only proxy, no gdv
    assert "gdv" not in v.extracted_proxy
    assert "area_sqm" not in v.extracted_proxy


def test_non_land_signal_is_not_a_proxy(evaluator):
    blob = "Site has a 50 kW backup generator."  # no area / price-per-sqm signal
    v = evaluator.evaluate(blob, category="industrial_land")
    # No parcel area and no price-per-sqm → cannot grade as a land proxy.
    assert v.grade != EvidenceGrade.CONTAINS_CAPACITY_PROXY


# ── Noise / generic listing ──────────────────────────────────────────────────

def test_noise_with_cookie_404_lorem(evaluator):
    blob = "Cookie policy. 404 page not found. Privacy policy notice."
    v = evaluator.evaluate(blob, category="industrial_land")
    assert v.grade == EvidenceGrade.NOISE


def test_generic_listing_directory_card(evaluator):
    blob = "Google Maps — Maple Property Agency. Rating: 4.5 stars. Address: 123 Main St."
    v = evaluator.evaluate(blob, category="industrial_land")
    assert v.grade == EvidenceGrade.GENERIC_LISTING


def test_empty_blob_returns_noise(evaluator):
    v = evaluator.evaluate("", category="industrial_land")
    assert v.grade == EvidenceGrade.NOISE


def test_none_blob_returns_noise(evaluator):
    v = evaluator.evaluate(None, category="industrial_land")
    assert v.grade == EvidenceGrade.NOISE


# ── URL extraction ───────────────────────────────────────────────────────────

def test_citation_url_is_cleaned(evaluator):
    blob = "Listing records 300 tonnes per day (https://op.example.com/x.pdf)."
    v = evaluator.evaluate(blob, category="industrial_land")
    assert v.citation_url is not None
    # No trailing punctuation
    assert not v.citation_url.endswith(")")
    assert not v.citation_url.endswith(".")
    assert v.citation_url.startswith("https://")


# ── Singleton ────────────────────────────────────────────────────────────────

def test_singleton_returns_same_instance():
    a = get_retrieval_evaluator()
    b = get_retrieval_evaluator()
    assert a is b


# ── Long-blob safety ─────────────────────────────────────────────────────────

def test_long_blob_truncated_to_8k(evaluator):
    """An 80KB blob with the gdv at position 50K should still
    classify, but evaluator only scans the first 8K — so it should
    NOT find the late-positioned number."""
    big = "Lorem ipsum dolor sit amet. " * 2000  # ~50KB
    blob = big + "Listing records 250 tonnes per day. " + big
    v = evaluator.evaluate(blob, category="industrial_land")
    # The gdv was at ~50KB; we only scan first 8KB so we shouldn't see it.
    assert v.grade != EvidenceGrade.CONTAINS_EXPLICIT_GDV


# ── Confidence band ──────────────────────────────────────────────────────────

def test_explicit_gdv_high_confidence(evaluator):
    v = evaluator.evaluate("Listing records 250 tonnes per day", category="industrial_land")
    assert v.confidence >= 0.85


def test_proxy_lower_confidence_than_explicit(evaluator):
    v_explicit = evaluator.evaluate("Listing records 250 tonnes per day", category="industrial_land")
    v_proxy = evaluator.evaluate("Industrial plot of 5,000 sqm at RM 1,200 per sqm", category="industrial_land")
    assert v_proxy.confidence < v_explicit.confidence
