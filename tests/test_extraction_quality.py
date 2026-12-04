"""PR-B — extraction quality: aggregator rejection + differentiated valuations.

Hermetic (no network). Guards the two fixes for the observed "uniform 33M GDV /
index-title parcels" problem:

  1. Aggregator/index/search pages are classified `synthetic_void` (the KG graft
     filters those), while genuine per-parcel listings are `real_listing`.
  2. The valuation specialist now reads the candidate's OWN extracted
     `area_sqm`/`price_per_sqm` (not just evidence snippets), so GDVs differentiate
     per parcel instead of collapsing to the Tier-3 country-prior default.
"""
from __future__ import annotations

from src.agentic_layer.land_discovery_orchestrator import (
    _classify_provenance,
    _is_aggregator_page,
)
from src.agentic_layer.specialists._factory import get_specialist_for
from src.agentic_layer.specialists.land_valuation_specialist import _coerce_positive


# ── aggregator detection / provenance ─────────────────────────────────────────
def test_aggregator_index_page_is_synthetic_void() -> None:
    for cand in (
        {"title": "4695 Industrial Lands for Sale in CountryA", "listing_url": "https://p/property-for-sale/industrial-land", "source_platform": "propertyguru"},
        {"title": "Industrial Properties for sale in CityA", "listing_url": "https://p/search?q=industrial", "source_platform": "iproperty"},
        {"title": "Homes for Sale", "listing_url": "https://p/listings"},
    ):
        assert _is_aggregator_page(cand) is True
        assert _classify_provenance(cand) == "synthetic_void"


def test_individual_listing_is_real() -> None:
    # detail page with a listing id, no economics yet → still an individual listing
    detail = {"title": "Warehouse plot, Example Site", "listing_url": "https://p/listing/8842213"}
    assert _is_aggregator_page(detail) is False
    assert _classify_provenance(detail) == "real_listing"


def test_candidate_with_economics_is_always_real() -> None:
    # even an index-looking title is a real parcel if it carries per-parcel economics
    cand = {"title": "999 lands for sale", "area_sqm": 4800, "price_per_sqm": 60,
            "listing_url": "https://p/search"}
    assert _is_aggregator_page(cand) is False
    assert _classify_provenance(cand) == "real_listing"


def test_dataless_no_url_is_synthetic_void() -> None:
    assert _classify_provenance({"title": "somewhere"}) == "synthetic_void"


# ── valuation reads candidate economics + differentiates ──────────────────────
def test_valuation_reads_candidate_area_price_and_differentiates() -> None:
    s = get_specialist_for("industrial_land")
    small = s.estimate_land_value({"area_sqm": 5_000, "price_per_sqm": 40})
    large = s.estimate_land_value({"area_sqm": 30_000, "price_per_sqm": 90})
    # Both resolve at the cited-signal tier (not the uniform Tier-3 default)...
    assert small.tier.value == "web_evidence_cited"
    assert large.tier.value == "web_evidence_cited"
    # ...and GDV reflects the real per-parcel economics → they DIFFER (no longer
    # the uniform Tier-3 default). Exact value blends FAR + price provenance, so
    # assert the meaningful property: a bigger, pricier parcel is worth more.
    assert small.estimated_gdv and large.estimated_gdv
    assert large.estimated_gdv > small.estimated_gdv
    # and the specialist actually consumed the candidate's area (surfaced in inputs)
    assert small.inputs.get("area_sqm") == 5_000


def test_valuation_without_economics_falls_back_gracefully() -> None:
    s = get_specialist_for("industrial_land")
    v = s.estimate_land_value({"country_iso2": "MY"})  # no area/price
    # No candidate economics → country-prior ladder (a scaled estimate), still valid.
    assert v.tier.value in ("scaled_estimate", "no_info_extracted")


def test_coerce_positive() -> None:
    assert _coerce_positive(50) == 50.0
    assert _coerce_positive("40.5") == 40.5
    assert _coerce_positive(0) is None
    assert _coerce_positive(-3) is None
    assert _coerce_positive(None) is None
    assert _coerce_positive("n/a") is None
