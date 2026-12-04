"""W2 — keyword corpus loader + land-bundle tests.

Asserts that:
1. The YAML corpus loads cleanly and exposes exactly the 6 land asset-class
   bundles (industrial / residential / commercial / agricultural /
   mixed_development / transit_oriented land).
2. The externalised discovery plan surfaces every land asset class by default
   and preserves the legacy greenfield / redevelopment search terms (parity
   guard against silent drift).
3. Specific land asset classes can be selected via ``REOS_DISCOVERY_CATEGORIES``.
4. Per-language synonym lookup works for every supported language.
5. Each land bundle carries ``valuation_factors`` + ``price_bounds``.
"""
from __future__ import annotations

import pytest

from src.agentic_layer.config.keyword_corpus import (
    get_category_collection_alias,
    get_priority_weight,
    get_queries,
    get_target_id,
    get_asset_role,
    load_corpus,
    reset_cache,
)

# The 6 land asset-class bundles (config/discovery_keywords/*.yaml).
_LAND_CATEGORIES = (
    "industrial_land",
    "residential_land",
    "commercial_land",
    "agricultural_land",
    "mixed_development_land",
    "transit_oriented_land",
)

# Languages every land bundle publishes synonyms in.
_SUPPORTED_LANGUAGES = ("en", "ms", "zh", "ta", "vi", "th", "id")


@pytest.fixture(autouse=True)
def _reset_caches():
    reset_cache()
    yield
    reset_cache()


# ── Bundle loads cleanly ────────────────────────────────────────────────────

def test_load_corpus_has_exactly_the_six_land_categories():
    bundle = load_corpus()
    assert set(bundle.category_ids) == set(_LAND_CATEGORIES)


def test_industrial_land_corpus_fields_complete():
    bundle = load_corpus()
    industrial = bundle.get("industrial_land")
    assert industrial is not None
    assert industrial.asset_role == "greenfield"
    assert industrial.collection_alias == "industrial_land_sources"
    assert industrial.target_id == "industrial_land_target"
    assert industrial.priority_weight == pytest.approx(0.9)
    assert "industrial land for sale" in industrial.languages["en"]["synonyms"]
    assert "tanah perindustrian untuk dijual" in industrial.languages["ms"]["synonyms"]
    assert "工业用地出售" in industrial.languages["zh"]["synonyms"]
    assert "தொழில்துறை நிலம் விற்பனைக்கு" in industrial.languages["ta"]["synonyms"]


# ── Per-language helpers ────────────────────────────────────────────────────

@pytest.mark.parametrize("lang", _SUPPORTED_LANGUAGES)
def test_industrial_land_has_synonyms_in_every_supported_language(lang):
    queries = get_queries("industrial_land", lang=lang)
    assert len(queries) > 0


def test_get_queries_dedupes():
    """If the YAML accidentally repeats a synonym, the loader still dedupes."""
    queries = get_queries("industrial_land", lang="en")
    assert len(queries) == len(set(queries))


def test_unknown_category_returns_empty():
    assert get_queries("does_not_exist") == []


# ── Public accessors ────────────────────────────────────────────────────────

def test_collection_aliases():
    """Each land bundle exposes a ``<class>_sources`` collection alias."""
    assert get_category_collection_alias("industrial_land") == "industrial_land_sources"
    assert get_category_collection_alias("residential_land") == "residential_land_sources"
    assert (
        get_category_collection_alias("transit_oriented_land")
        == "transit_oriented_land_sources"
    )
    # Default fallback for an unknown category
    assert get_category_collection_alias("foobar") == "foobar_sources"


def test_target_ids():
    assert get_target_id("industrial_land") == "industrial_land_target"
    assert get_target_id("residential_land") == "residential_land_target"


def test_asset_role_mapping():
    assert get_asset_role("industrial_land") == "greenfield"
    assert get_asset_role("agricultural_land") == "greenfield"
    assert get_asset_role("mixed_development_land") == "greenfield"
    assert get_asset_role("transit_oriented_land") == "rezoning_play"


def test_priority_weight_country_overrides():
    # industrial_land carries per-country priority overrides
    assert get_priority_weight("industrial_land", "MY") == pytest.approx(0.9)
    assert get_priority_weight("industrial_land", "VN") == pytest.approx(0.85)
    # commercial_land is higher in CountryC (dense city-state)
    assert get_priority_weight("commercial_land", "SG") == pytest.approx(0.85)
    assert get_priority_weight("commercial_land", "MY") == pytest.approx(0.75)
    # default when no country override
    assert get_priority_weight("industrial_land", None) == pytest.approx(0.9)


# ── Discovery-plan parity ────────────────────────────────────────────────────

def test_default_targets_returns_all_land_categories_by_default(monkeypatch):
    """Without ``REOS_DISCOVERY_CATEGORIES`` the discovery plan surfaces every
    land asset class the corpus knows about."""
    monkeypatch.delenv("REOS_DISCOVERY_CATEGORIES", raising=False)
    monkeypatch.delenv("REOS_PER_CATEGORY_QUOTAS_JSON", raising=False)
    from src.agentic_layer import land_heuristics

    land_heuristics.reset_categories_cache()
    targets = land_heuristics._default_targets()
    cats = sorted(t["optimizer_category"] for t in targets)
    assert cats == sorted(_LAND_CATEGORIES)


def test_legacy_industrial_land_target_preserves_search_terms(monkeypatch):
    """The legacy greenfield (industrial_land) maps_queries list must remain a
    subset of the YAML-derived list. This prevents a silent regression where a
    removed YAML synonym would drop a query the legacy plan used."""
    monkeypatch.delenv("REOS_DISCOVERY_CATEGORIES", raising=False)
    monkeypatch.delenv("REOS_PER_CATEGORY_QUOTAS_JSON", raising=False)
    from src.agentic_layer.land_heuristics import (
        _LEGACY_DEFAULT_TARGETS,
        _default_targets,
    )

    legacy = next(
        t for t in _LEGACY_DEFAULT_TARGETS if t["optimizer_category"] == "industrial_land"
    )
    targets = _default_targets()
    new = next(t for t in targets if t["optimizer_category"] == "industrial_land")
    for legacy_q in legacy["maps_queries"]:
        assert legacy_q in new["maps_queries"], (
            f"legacy industrial_land query {legacy_q!r} missing from YAML-derived target"
        )


def test_can_select_specific_categories_via_env(monkeypatch):
    """``REOS_DISCOVERY_CATEGORIES`` restricts the discovery plan to the named
    land asset classes."""
    monkeypatch.setenv(
        "REOS_DISCOVERY_CATEGORIES",
        "industrial_land,residential_land,commercial_land",
    )
    monkeypatch.delenv("REOS_PER_CATEGORY_QUOTAS_JSON", raising=False)
    from src.agentic_layer import land_heuristics

    land_heuristics.reset_categories_cache()
    targets = land_heuristics._default_targets()
    cats = sorted(t["optimizer_category"] for t in targets)
    assert cats == ["commercial_land", "industrial_land", "residential_land"]
    commercial = next(t for t in targets if t["optimizer_category"] == "commercial_land")
    assert "commercial land for sale" in commercial["maps_queries"]


# ── Land-bundle economics ─────────────────────────────────────────────────────

def test_land_bundles_carry_valuation_factors_and_price_bounds():
    bundle = load_corpus()
    for cat_id in _LAND_CATEGORIES:
        cat = bundle.get(cat_id)
        assert cat is not None, cat_id
        vf = cat.raw.get("valuation_factors")
        assert isinstance(vf, dict), cat_id
        assert float(vf["price_per_sqm"]) > 0, cat_id
        assert float(vf["permitted_far"]) > 0, cat_id
        pb = cat.raw.get("price_bounds")
        assert isinstance(pb, dict), cat_id
        assert float(pb["gdv_min"]) < float(pb["gdv_max"]), cat_id
