"""Tests for the S1 country-pack loader."""
from __future__ import annotations

import pytest

from src.agentic_layer.services.country_pack import (
    CountryPack,
    CountryPackUnapprovedError,
    has_approved_pack,
    list_approved_packs,
    list_draft_packs,
    load_country_pack,
    pack_path,
    reset_cache,
)


@pytest.fixture(autouse=True)
def _clean_caches():
    reset_cache()
    yield
    reset_cache()


# ── Provisional-bootstrap mutual-recursion guard (production incident) ─────────


def test_unpacked_country_bootstraps_without_recursion():
    """An un-packed country (NL/MX/US/DE — most of the 84 offered markets) must
    auto-bootstrap a provisional pack WITHOUT infinite recursion.

    Regression for the live incident where every European/American/etc. cell
    aborted: load_country_pack → _provisional_pack → bootstrap → offline
    economics → country-prior ladder rung-1 → load_country_pack (same iso) → …
    filled the entire recursion budget. We assert it resolves at a shallow depth
    by forcing a LOW recursion limit — the old cycle would RecursionError here.
    """
    import sys

    old_limit = sys.getrecursionlimit()
    sys.setrecursionlimit(200)  # far below the old cycle's budget-filling depth
    try:
        for iso in ("NL", "MX", "US", "DE"):
            reset_cache()
            pack = load_country_pack(iso)
            assert pack is not None
            assert pack.raw.get("provisional") is True
            # economics resolved from the region/global rungs (not empty)
            econ = (pack.raw.get("land_economics") or {}).get(
                "sale_price_per_sqm_by_zoning"
            )
            assert econ, f"{iso} provisional pack has no land economics"
    finally:
        sys.setrecursionlimit(old_limit)


def test_load_country_pack_allow_bootstrap_false_skips_provisional():
    """`allow_bootstrap=False` must never fabricate a provisional pack — it is
    the switch the prior-ladder rung-1 uses to avoid the recursion."""
    reset_cache()
    with pytest.raises(CountryPackUnapprovedError):
        load_country_pack("NL", allow_bootstrap=False)  # NL has no approved pack


# ── Happy path ───────────────────────────────────────────────────────────────


def test_my_pack_loads():
    pack = load_country_pack("MY")
    assert isinstance(pack, CountryPack)
    assert pack.country_iso2 == "MY"
    assert pack.country_name == "CountryA"
    assert pack.schema_version == "1.0.0"
    assert pack.is_overlay is False


def test_my_currency():
    pack = load_country_pack("MY")
    assert pack.currency.iso == "MYR"
    assert pack.currency.eur_local_exchange_rate == 4.70


def test_my_border_pair_with_countryc():
    pack = load_country_pack("MY")
    sg = pack.border_with("SG")
    assert sg is not None
    assert sg.border_latitude == 1.45


def test_my_no_border_with_unknown():
    pack = load_country_pack("MY")
    assert pack.border_with("BR") is None


def test_my_languages():
    pack = load_country_pack("MY")
    assert pack.languages.primary.code == "ms"
    assert pack.languages.primary.name == "Bahasa Melayu"
    assert set(s.code for s in pack.languages.secondary) == {"en", "zh", "ta", "hi"}
    assert "ms" in pack.languages.all_codes()
    assert "zh" in pack.languages.all_codes()


# ── Registries ───────────────────────────────────────────────────────────────


def test_my_registry_count():
    pack = load_country_pack("MY")
    ids = sorted(r.id for r in pack.registries)
    assert ids == ["agencya", "ptg_region_a", "regionl_local_plan"]


def test_my_registries_cover_every_asset_class():
    pack = load_country_pack("MY")
    # All MY land registries are multi-asset-class (categories: null),
    # so every asset class is covered by all three.
    for asset_class in ("industrial_land", "residential_land", "agricultural_land"):
        covering = pack.registries_for(asset_class)
        assert len(covering) == 3


def test_my_agencya_registry():
    pack = load_country_pack("MY")
    agencya = pack.registry_by_id("agencya")
    assert agencya is not None
    assert agencya.enricher == "agencya"
    assert agencya.categories is None   # multi-asset-class (carries `zoning` column)


def test_my_match_thresholds_uniform():
    pack = load_country_pack("MY")
    for reg in pack.registries:
        assert reg.match.haversine_threshold_km == 0.5
        assert reg.match.name_jaccard_threshold == 0.6


# ── Categories (land asset classes) ──────────────────────────────────────────


def test_my_six_asset_classes():
    pack = load_country_pack("MY")
    assert set(pack.categories.keys()) == {
        "industrial_land", "residential_land", "commercial_land",
        "agricultural_land", "mixed_development_land", "transit_oriented_land",
    }


def test_my_industrial_land_isic():
    pack = load_country_pack("MY")
    # Real-estate ISIC (6810) tags every land asset class.
    assert pack.factors_for("industrial_land").isic == "6810"


def test_my_industrial_land_valuation_factors():
    pack = load_country_pack("MY")
    vf = pack.factors_for("industrial_land").valuation_factors
    assert vf["sale_price_per_sqm"] == 2200
    assert vf["construction_cost_per_sqm"] == 1500
    assert vf["permitted_far"] == 1.0


def test_my_industrial_land_price_bounds():
    pack = load_country_pack("MY")
    bounds = pack.factors_for("industrial_land").price_bounds
    assert bounds["sale_price_per_sqm_min"] == 1500
    assert bounds["sale_price_per_sqm_max"] == 3500


# ── Unknown country: auto-bootstrap (default) vs block (flag off) ─────────────


def test_unknown_country_auto_bootstraps_provisional(monkeypatch):
    """A real, un-packed country auto-generates a PROVISIONAL pack (offline
    priors) so discovery works for any offered country — correct currency +
    language, flagged `provisional`. (Was: hard block.)"""
    monkeypatch.delenv("REOS_COUNTRY_BOOTSTRAP_ENABLED", raising=False)
    from src.agentic_layer.services import country_pack as pack_module

    pack_module.reset_cache()
    pack = load_country_pack("BR")
    assert pack.country_iso2 == "BR"
    assert pack.currency.iso == "BRL"
    assert pack.languages.primary.code == "pt"
    assert pack.raw.get("provisional") is True
    assert pack.categories  # per-asset-class blocks populated


def test_unknown_country_blocks_when_bootstrap_disabled(monkeypatch):
    monkeypatch.setenv("REOS_COUNTRY_BOOTSTRAP_ENABLED", "0")
    from src.agentic_layer.services import country_pack as pack_module

    pack_module.reset_cache()
    with pytest.raises(CountryPackUnapprovedError) as exc_info:
        load_country_pack("BR")
    assert "BR" in str(exc_info.value)
    assert "approve_country_pack.py BR" in str(exc_info.value)


def test_bogus_country_code_still_blocks(monkeypatch):
    """A code we hold no priors for is never fabricated — it still blocks even
    with bootstrap on."""
    monkeypatch.delenv("REOS_COUNTRY_BOOTSTRAP_ENABLED", raising=False)
    from src.agentic_layer.services import country_pack as pack_module

    pack_module.reset_cache()
    with pytest.raises(CountryPackUnapprovedError):
        load_country_pack("ZZ")


# Every country the cockpit Map offers (frontend/src/lib/swarm/countries.ts) —
# the coverage guard below asserts each has baseline currency priors so a run in
# any of them bootstraps a provisional pack with the correct currency (never the
# silent USD default).
_COCKPIT_OFFERED_ISO2 = [
    "MY", "ID", "TH", "VN", "PH", "SG", "KH", "LA", "MM", "BN", "TL",   # SE Asia
    "IN", "CN", "JP", "KR", "BD", "PK", "LK",                            # South/East Asia
    "GB", "DE", "FR", "ES", "IT", "NL", "PL",                            # Europe
    "US", "BR", "MX", "CA", "AR", "CO",                                  # Americas
    "NG", "ZA", "EG", "KE", "AE",                                        # Africa / ME
]


def test_every_offered_country_has_currency_priors():
    from src.agentic_layer.agents.country_pack_discovery_agent import (
        _DEFAULT_CURRENCY_BY_ISO2,
    )

    missing = [c for c in _COCKPIT_OFFERED_ISO2 if c not in _DEFAULT_CURRENCY_BY_ISO2]
    assert not missing, f"cockpit-offered countries without currency priors: {missing}"


def test_offered_country_bootstraps_with_country_pack_tier(monkeypatch):
    """A sample of pack-less offered countries resolve at COUNTRY_PACK tier with
    the right currency (not the USD SE-Asia fallback)."""
    monkeypatch.delenv("REOS_COUNTRY_BOOTSTRAP_ENABLED", raising=False)
    from src.agentic_layer.services import country_pack as pack_module

    pack_module.reset_cache()
    expected = {"DE": "EUR", "BR": "BRL", "NG": "NGN", "KH": "KHR"}
    for iso, ccy in expected.items():
        pack = load_country_pack(iso)
        assert pack.currency.iso == ccy
        assert pack.raw.get("provisional") is True


def test_unknown_country_message_includes_draft_hint_when_draft_exists(tmp_path, monkeypatch):
    """When `_drafts/<ISO2>.yaml` exists, the error message points at it."""
    # Synthesise a fake draft for `XX`
    from src.agentic_layer.services import country_pack as pack_module
    drafts = pack_module._packs_dir() / "_drafts"
    drafts.mkdir(parents=True, exist_ok=True)
    fake_draft = drafts / "XX.yaml"
    fake_draft.write_text("schema_version: '1.0.0'\n", encoding="utf-8")
    try:
        with pytest.raises(CountryPackUnapprovedError) as exc_info:
            load_country_pack("XX")
        assert "draft exists" in str(exc_info.value)
        assert exc_info.value.has_draft is True
    finally:
        fake_draft.unlink(missing_ok=True)


def test_empty_country_iso_blocks():
    with pytest.raises(CountryPackUnapprovedError):
        load_country_pack("")


# ── Listing helpers ──────────────────────────────────────────────────────────


def test_list_approved_includes_my():
    assert "MY" in list_approved_packs()


def test_has_approved_pack_for_my():
    assert has_approved_pack("MY") is True


def test_has_approved_pack_false_for_unknown():
    assert has_approved_pack("BR") is False


def test_list_draft_packs_returns_tuple():
    drafts = list_draft_packs()
    assert isinstance(drafts, tuple)


# ── Path resolution ──────────────────────────────────────────────────────────


def test_pack_path_normalises_lowercase():
    p = pack_path("my")
    assert p.name == "MY.yaml"


def test_pack_path_drafts():
    p = pack_path("BR", in_drafts=True)
    assert p.parent.name == "_drafts"
    assert p.name == "BR.yaml"


def test_pack_path_overrides():
    p = pack_path("MY", in_overrides=True)
    assert p.parent.name == "_overrides"


# ── Cache behavior ───────────────────────────────────────────────────────────


def test_load_country_pack_is_cached():
    a = load_country_pack("MY")
    b = load_country_pack("MY")
    assert a is b   # LRU-cached


def test_reset_cache_drops_singleton():
    a = load_country_pack("MY")
    reset_cache()
    b = load_country_pack("MY")
    assert a is not b
