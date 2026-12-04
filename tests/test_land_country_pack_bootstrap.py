"""Spec 2, Tier-2 item (a) — land country-pack offline bootstrap.

Hermetic: drafts are written to a tmp dir (pack_path monkeypatched), no
network, no spend. Proves the offline draft is fully land-shaped and graceful
without any LLM, and that an injected LLM refines it.
"""
from __future__ import annotations

import pytest
import yaml

from src.agentic_layer.agents import land_country_pack_bootstrap as mod
from src.agentic_layer.agents.land_country_pack_bootstrap import (
    LandCountryPackBootstrap,
)

_LAND_ECON_KEYS = {
    "sale_price_per_sqm_by_zoning",
    "construction_cost_per_sqm",
    "rpgt_rate_pct",
    "stamp_duty_pct",
    "rezoning_timeline_months",
}
_LEGACY_DOMAIN_KEYS = {"gdv_factors", "constitutional_bound", "gas_yield_to_ffb", "sentinel2_size_bands"}


@pytest.fixture
def drafts_dir(tmp_path, monkeypatch):
    def _pack_path(iso2, *, in_drafts=False, in_overrides=False):
        d = tmp_path / "_drafts"
        d.mkdir(parents=True, exist_ok=True)
        return d / f"{iso2.upper()}.yaml"

    monkeypatch.setattr(mod, "pack_path", _pack_path)
    return tmp_path / "_drafts"


# ── offline draft (the always-on path) ────────────────────────────────────────


def test_offline_bootstrap_drafts_land_shaped_pack(drafts_dir):
    res = LandCountryPackBootstrap().bootstrap(country_iso2="BR", country_name="Brazil")
    assert res.success
    assert res.source == "offline"
    assert res.draft_path is not None and res.draft_path.exists()

    pack = yaml.safe_load(res.draft_path.read_text())
    # land economics present, legacy-domain blocks absent
    assert _LAND_ECON_KEYS <= set(pack["land_economics"].keys())
    assert not (_LEGACY_DOMAIN_KEYS & set(pack.keys()))
    # all six asset classes drafted with land valuation_factors + price_bounds
    assert set(pack["categories"].keys()) == {
        "industrial_land", "residential_land", "commercial_land",
        "agricultural_land", "mixed_development_land", "transit_oriented_land",
    }
    for block in pack["categories"].values():
        assert "valuation_factors" in block
        assert "price_bounds" in block
        assert block["valuation_factors"]["sale_price_per_sqm"] > 0
    # currency + language seeded from the free maps
    assert pack["currency"]["iso"] == "BRL"
    assert pack["languages"]["primary"]["code"] == "pt"
    # land-shaped provenance, flagged for review
    assert pack["_provenance"]["needs_operator_review"] is True
    assert pack["_provenance"]["source"] == "offline"


def test_offline_bootstrap_prices_from_prior_ladder(drafts_dir):
    """BR (non-SE-Asia) → land economics seeded from the SE-Asia/global rung."""
    res = LandCountryPackBootstrap().bootstrap(country_iso2="BR")
    sale = res.pack["land_economics"]["sale_price_per_sqm_by_zoning"]
    # every canonical zoning is priced (graceful, never empty)
    assert set(sale.keys()) == {
        "industrial", "residential", "commercial",
        "agricultural", "mixed_use", "transit_oriented",
    }
    assert all(v > 0 for v in sale.values())


def test_bootstrap_rejects_bad_iso2(drafts_dir):
    res = LandCountryPackBootstrap().bootstrap(country_iso2="BRA")
    assert res.success is False
    assert "invalid_country_iso2" in res.warnings
    assert res.draft_path is None


def test_bootstrap_no_llm_does_not_write_when_disabled(drafts_dir):
    res = LandCountryPackBootstrap().bootstrap(country_iso2="ZA", write_draft=False)
    assert res.success
    assert res.draft_path is None
    assert res.pack["country_iso2"] == "ZA"


# ── LLM-refined draft (graceful) ──────────────────────────────────────────────


def test_llm_refinement_used_when_available(drafts_dir):
    def fake_llm(_prompt: str) -> str:
        return (
            '{"sale_price_per_sqm_by_zoning": {"industrial": 900, "residential": 4000,'
            ' "commercial": 6000, "agricultural": 40, "mixed_use": 4500,'
            ' "transit_oriented": 7000},'
            ' "construction_cost_per_sqm": {"industrial": 500, "residential": 1100,'
            ' "commercial": 1500, "agricultural": 150, "mixed_use": 1300,'
            ' "transit_oriented": 1600},'
            ' "rpgt_rate_pct": 15, "stamp_duty_pct": 3, "rezoning_timeline_months": 18,'
            ' "rationale": "Refined for the target country."}'
        )

    res = LandCountryPackBootstrap(use_llm=True, llm_complete=fake_llm).bootstrap(country_iso2="BR")
    assert res.source == "llm"
    sale = res.pack["land_economics"]["sale_price_per_sqm_by_zoning"]
    assert sale["industrial"] == 900.0
    assert res.pack["land_economics"]["rpgt_rate_pct"] == 15.0


def test_llm_failure_falls_back_to_offline(drafts_dir):
    def boom(_prompt: str) -> str:
        raise RuntimeError("model offline")

    res = LandCountryPackBootstrap(use_llm=True, llm_complete=boom).bootstrap(country_iso2="BR")
    assert res.success
    assert res.source == "offline"
    assert "llm_refinement_unavailable_used_offline" in res.warnings
    # still a complete land draft
    assert res.pack["land_economics"]["sale_price_per_sqm_by_zoning"]["industrial"] > 0
