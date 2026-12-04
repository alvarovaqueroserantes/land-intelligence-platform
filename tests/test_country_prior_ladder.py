"""Spec 2, Tier-1 item 1 — country-prior ladder for land valuation factors.

Verifies the four-rung ladder
``country_pack(ISO2) → region default → SE-Asia default → global default``
resolves a known country at the country-pack tier and an UNSEEN country via
the ladder (NOT a single hard default), with the provenance tier exposed.

Hermetic: reads the repo's real country packs + corpus; no network, no spend.
"""
from __future__ import annotations

import pytest

from src.agentic_layer.specialists._factory import get_specialist_for, reset_factory_cache
from src.business_case.country_prior_resolver import (
    PriorTier,
    resolve_land_factors,
)


@pytest.fixture(autouse=True)
def _reset():
    reset_factory_cache()
    yield
    reset_factory_cache()


# ── resolver-level ladder ─────────────────────────────────────────────────────


def test_known_country_resolves_at_country_pack_tier():
    """MY has an approved pack → country-tier factors, strongest confidence."""
    r = resolve_land_factors(country_iso2="MY", zoning_key="industrial")
    assert r.tier is PriorTier.COUNTRY_PACK
    assert r.confidence_weight == pytest.approx(0.90)
    # MY pack land_economics industrial = 2200 MYR/m²
    assert r.sale_price_per_sqm == pytest.approx(2200.0)
    assert r.currency == "MYR"
    assert "country pack MY" in r.provenance


def test_all_six_seasia_packs_resolve_at_country_tier():
    for iso in ("MY", "SG", "TH", "VN", "ID", "PH"):
        r = resolve_land_factors(country_iso2=iso, zoning_key="residential")
        assert r.tier is PriorTier.COUNTRY_PACK, f"{iso} should resolve at country tier"
        assert r.sale_price_per_sqm and r.sale_price_per_sqm > 0
        assert r.country_iso2 == iso


def test_seasia_country_without_pack_resolves_at_region_tier(monkeypatch):
    """CountryG (KH) is SE-Asia but has no pack → REGION default when auto-bootstrap
    is off. (With bootstrap on — the cockpit default — KH auto-bootstraps a
    provisional COUNTRY_PACK; this exercises the underlying ladder rung directly.)"""
    monkeypatch.setenv("REOS_COUNTRY_BOOTSTRAP_ENABLED", "0")
    from src.agentic_layer.services import country_pack as pack_module

    pack_module.reset_cache()
    r = resolve_land_factors(country_iso2="KH", zoning_key="industrial")
    assert r.tier is PriorTier.REGION_DEFAULT
    assert r.confidence_weight < 0.90  # weaker than a country pack
    assert r.sale_price_per_sqm and r.sale_price_per_sqm > 0
    assert "country_pack[KH]" in r.ladder  # walked the country rung first
    assert "region_default[se_asia]" in r.ladder


def test_seasia_country_without_pack_autobootstraps_by_default(monkeypatch):
    """The cockpit default: KH (SE-Asia, no pack) still gets usable economics and
    a provisional pack for discovery — but the prior LADDER resolves it honestly
    at REGION_DEFAULT (not COUNTRY_PACK), because a provisional pack's economics
    ARE the region-rung values. (Reading them back as rung-1 was the mutual
    recursion that filled the whole stack budget; rung-1 now reads approved
    packs only.)"""
    monkeypatch.delenv("REOS_COUNTRY_BOOTSTRAP_ENABLED", raising=False)
    from src.agentic_layer.services import country_pack as pack_module

    pack_module.reset_cache()
    # The ladder resolves at region tier with valid economics — no recursion.
    r = resolve_land_factors(country_iso2="KH", zoning_key="industrial")
    assert r.tier is PriorTier.REGION_DEFAULT
    assert r.sale_price_per_sqm and r.sale_price_per_sqm > 0
    # Discovery still gets a provisional pack carrying the correct local currency.
    pack_module.reset_cache()
    pack = pack_module.load_country_pack("KH")
    assert pack.raw.get("provisional") is True
    cur = (pack.raw.get("currency") or {}).get("iso")
    assert cur == "KHR"


def test_unseen_country_resolves_via_global_default_not_region_anchor():
    """A never-seen ISO2 outside every modelled region resolves at the NEUTRAL
    global rung — never off another region's (e.g. SE-Asia) anchor."""
    r = resolve_land_factors(country_iso2="ZZ", zoning_key="commercial")
    assert r.tier is PriorTier.GLOBAL_DEFAULT
    assert r.confidence_weight == pytest.approx(0.35)
    assert r.sale_price_per_sqm and r.sale_price_per_sqm > 0
    # provenance is surfaced, and it is NOT a region label
    assert r.tier.value == "global_default"
    assert r.ladder[-1] == "global_default"
    assert "asia" not in r.provenance.lower()  # no region bleed into an unseen country


def test_no_country_still_resolves_totally():
    """No country at all → the ladder is total, never raises."""
    r = resolve_land_factors(country_iso2=None, zoning_key="agricultural")
    assert r.tier is PriorTier.GLOBAL_DEFAULT
    assert r.sale_price_per_sqm is not None


def test_ladder_confidence_is_monotonic_by_tier():
    """Country-pack > region > global confidence ordering holds."""
    my = resolve_land_factors(country_iso2="MY", zoning_key="industrial")
    kh = resolve_land_factors(country_iso2="KH", zoning_key="industrial")
    zz = resolve_land_factors(country_iso2="ZZ", zoning_key="industrial")
    assert my.confidence_weight > kh.confidence_weight > zz.confidence_weight


# ── specialist surfaces the ladder provenance ────────────────────────────────


def test_specialist_exposes_country_prior_provenance_for_known_country():
    sp = get_specialist_for("industrial_land")
    v = sp.estimate_land_value({"country_iso2": "MY"}, evidence_items=[])
    prior = v.inputs["country_prior"]
    assert prior["prior_tier"] == "country_pack"
    assert prior["country_iso2"] == "MY"
    # MY pack price drove the valuation (2200), not the generic corpus price.
    assert v.inputs["price_per_sqm"] == pytest.approx(2200.0)
    assert v.inputs["price_tier"] == "country_pack"


def test_specialist_unseen_country_uses_ladder_not_hard_default():
    """An unseen country surfaces a non-country-pack provenance tier and a
    materially different (lower-confidence) estimate path."""
    sp = get_specialist_for("industrial_land")
    v = sp.estimate_land_value({"country_iso2": "ZZ"}, evidence_items=[])
    prior = v.inputs["country_prior"]
    assert prior["prior_tier"] in {"seasia_default", "global_default"}
    assert prior["ladder_walked"][0] == "country_pack[ZZ]"  # tried country first
    # still produced a working estimate (not NO_INFO)
    assert v.tier.value == "scaled_estimate"
    assert v.estimated_gdv and v.estimated_gdv > 0


def test_specialist_provenance_differs_between_countries():
    """The exposed provenance tier is country-specific, not a constant."""
    sp = get_specialist_for("residential_land")
    tiers = {
        iso: sp.estimate_land_value({"country_iso2": iso}, evidence_items=[])
        .inputs["country_prior"]["prior_tier"]
        for iso in ("SG", "KH", "ZZ")
    }
    assert tiers["SG"] == "country_pack"
    assert tiers["KH"] == "region_default"
    assert tiers["ZZ"] == "global_default"


# ── per-asset-class policy (Tier-1 item 3) ────────────────────────────────────


def test_transit_oriented_weights_catalyst_proximity():
    """TOD investment score should rise sharply with catalyst proximity."""
    sp = get_specialist_for("transit_oriented_land")
    hi = sp.estimate_land_value({"country_iso2": "MY", "catalyst_proximity": 0.95}, evidence_items=[])
    lo = sp.estimate_land_value({"country_iso2": "MY", "catalyst_proximity": 0.0}, evidence_items=[])
    assert hi.inputs["investment_score"] > lo.inputs["investment_score"] + 0.2


def test_agricultural_weights_rezoning_probability():
    """Agricultural investment score should rise with rezoning probability."""
    sp = get_specialist_for("agricultural_land")
    hi = sp.estimate_land_value({"country_iso2": "MY", "rezoning_probability": 0.9}, evidence_items=[])
    lo = sp.estimate_land_value({"country_iso2": "MY", "rezoning_probability": 0.0}, evidence_items=[])
    assert hi.inputs["investment_score"] > lo.inputs["investment_score"] + 0.15


def test_industrial_catalyst_weight_lower_than_transit():
    """Catalyst proximity should move TOD more than industrial (policy diff)."""
    tod = get_specialist_for("transit_oriented_land")
    ind = get_specialist_for("industrial_land")
    tod_delta = (
        tod.estimate_land_value({"country_iso2": "MY", "catalyst_proximity": 1.0}, evidence_items=[]).inputs["investment_score"]
        - tod.estimate_land_value({"country_iso2": "MY", "catalyst_proximity": 0.0}, evidence_items=[]).inputs["investment_score"]
    )
    ind_delta = (
        ind.estimate_land_value({"country_iso2": "MY", "catalyst_proximity": 1.0}, evidence_items=[]).inputs["investment_score"]
        - ind.estimate_land_value({"country_iso2": "MY", "catalyst_proximity": 0.0}, evidence_items=[]).inputs["investment_score"]
    )
    assert tod_delta > ind_delta
