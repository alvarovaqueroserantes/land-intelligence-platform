"""P9.A1 — HARD ZERO name-token prefilter regression tests.

When an asset class sits at strict-zero quota, the category-field check in
``_filter_strict_zero_quota`` only inspects ``optimizer_category``; an
upstream classifier can mis-label a parcel as the closest non-zero asset
class (e.g. an industrial plot labelled ``residential_land``) and bypass
the filter. P9.A1 adds a name-regex second pass so any candidate whose
company_name matches an excluded asset class's tokens is dropped —
*regardless* of what the upstream classifier said.

These tests pin three invariants:

1. An industrial parcel mislabelled ``residential_land`` upstream is
   dropped when ``industrial_land=0, strict``.
2. An agricultural parcel mislabelled ``residential_land`` upstream is
   dropped when ``agricultural_land=0, strict``.
3. Genuine residential / commercial / transit candidates are NOT dropped
   (no spurious exclusions of legitimate candidates).
"""
from __future__ import annotations

import json

import pytest

from src.agentic_layer.land_intel_agent import LandIntelAgent
from src.agentic_layer.specialists import (
    EXCLUSION_NAME_PATTERNS,
    name_matches_excluded_category,
)


def _row(name: str, category: str) -> tuple[str, str, dict, str]:
    """Build a `(source_type, provider_name, listing, web_evidence)` row
    matching the shape the qualify pipeline produces."""
    return (
        "maps_provider",
        "brightdata_dataset",
        {
            "company_name": name,
            "name": name,
            "optimizer_category": category,
        },
        "",
    )


# ── Direct regex coverage ──────────────────────────────────────────────


@pytest.mark.parametrize(
    "name",
    [
        "Example Site Industrial Park",
        "Example Town Logistics Hub",
        "CityY Warehouse Plot",
        "Tanah Perindustrian Example Town",
        "Kawasan Perindustrian Example Town",
        "Example Town Factory Plot",
    ],
)
def test_industrial_name_matches_industrial_exclusion(name):
    assert name_matches_excluded_category(name, "industrial_land") is True


@pytest.mark.parametrize(
    "name",
    [
        "Example Town Oil Palm Plantation",
        "Ladang Getah Kahang",
        "Kebun Buah Example Town",
        "Sawah Padi Example Town",
        "Example Town Agricultural Land",
        "Example Town Orchard Estate",
    ],
)
def test_agricultural_name_matches_agricultural_exclusion(name):
    assert name_matches_excluded_category(name, "agricultural_land") is True


@pytest.mark.parametrize(
    "name",
    [
        "Sunway Condominium Site",
        "CITYT Central Retail Mall",
        "Gerbang CityY MRT Precinct",
        "Danga Bay Commercial Plaza",
        "Taman Perumahan Example Town",
    ],
)
def test_non_industrial_non_agricultural_does_not_match(name):
    assert name_matches_excluded_category(name, "industrial_land") is False
    assert name_matches_excluded_category(name, "agricultural_land") is False


def test_unknown_excluded_category_is_noop():
    """An excluded category we don't have a regex for must never match."""
    assert name_matches_excluded_category("anything", "made_up_category") is False
    assert name_matches_excluded_category("anything", "") is False


# ── Full filter regression — the industrial-relabel leak ────────────────


def test_industrial_relabel_leak_is_closed(monkeypatch):
    """The flagship leak case: an industrial plot classified
    ``residential_land`` upstream gets dropped at the filter when
    ``industrial_land=0, strict``."""
    monkeypatch.setenv("REOS_QUOTA_STRATEGY", "strict")
    monkeypatch.setenv(
        "REOS_PER_CATEGORY_QUOTAS_JSON",
        json.dumps({
            "industrial_land": 0,
            "agricultural_land": 0,
            "residential_land": 80,
            "commercial_land": 50,
        }),
    )
    rows = [
        _row("Example Site Industrial Park", "residential_land"),        # LEAK — must be dropped
        _row("Example Town Logistics Warehouse Plot", "commercial_land"),  # LEAK — must be dropped
        _row("Bandar Residential Land", "residential_land"),      # KEEP
    ]
    kept, dropped = LandIntelAgent._filter_strict_zero_quota(rows)
    kept_names = {r[2]["company_name"] for r in kept}
    assert "Example Site Industrial Park" not in kept_names
    assert "Example Town Logistics Warehouse Plot" not in kept_names
    assert "Bandar Residential Land" in kept_names
    assert dropped == 2


def test_agricultural_leak_is_closed(monkeypatch):
    """Same shape for agricultural land: a plantation parcel classified
    ``residential_land`` upstream is dropped when agricultural quota is
    zero."""
    monkeypatch.setenv("REOS_QUOTA_STRATEGY", "strict")
    monkeypatch.setenv(
        "REOS_PER_CATEGORY_QUOTAS_JSON",
        json.dumps({"agricultural_land": 0, "residential_land": 80}),
    )
    rows = [
        _row("Ladang Kelapa Sawit Kahang", "residential_land"),    # LEAK
        _row("Taman Perumahan Example Town", "residential_land"),        # KEEP
    ]
    kept, dropped = LandIntelAgent._filter_strict_zero_quota(rows)
    kept_names = {r[2]["company_name"] for r in kept}
    assert "Ladang Kelapa Sawit Kahang" not in kept_names
    assert "Taman Perumahan Example Town" in kept_names
    assert dropped == 1


def test_legitimate_candidates_not_falsely_excluded(monkeypatch):
    """Make sure the regex doesn't spuriously match legitimate residential
    / commercial / mixed / transit candidates. The fix must close the leak
    without raising the false-positive rate."""
    monkeypatch.setenv("REOS_QUOTA_STRATEGY", "strict")
    monkeypatch.setenv(
        "REOS_PER_CATEGORY_QUOTAS_JSON",
        json.dumps({
            "industrial_land": 0,
            "agricultural_land": 0,
            "residential_land": 80,
            "commercial_land": 50,
        }),
    )
    rows = [
        _row("Sunway Condominium Site", "residential_land"),
        _row("CITYT Central Retail Mall", "commercial_land"),
        _row("Gerbang CityY MRT Precinct", "transit_oriented_land"),
        _row("RegionL Integrated Township", "mixed_development_land"),
    ]
    kept, dropped = LandIntelAgent._filter_strict_zero_quota(rows)
    assert dropped == 0
    assert len(kept) == 4


def test_filter_inactive_when_no_strict_quota(monkeypatch):
    """When quota_strategy != 'strict', the prefilter must be a no-op
    so legacy fill-down runs are unaffected."""
    monkeypatch.setenv("REOS_QUOTA_STRATEGY", "fill_down")
    monkeypatch.setenv(
        "REOS_PER_CATEGORY_QUOTAS_JSON",
        json.dumps({"industrial_land": 0, "residential_land": 80}),
    )
    rows = [
        _row("Example Site Industrial Park", "residential_land"),
        _row("Sunway Condominium Site", "residential_land"),
    ]
    kept, dropped = LandIntelAgent._filter_strict_zero_quota(rows)
    assert dropped == 0
    assert len(kept) == 2


# ── Pattern hygiene ────────────────────────────────────────────────────


def test_exclusion_patterns_are_compiled_regex():
    for cat, pattern in EXCLUSION_NAME_PATTERNS.items():
        assert hasattr(pattern, "search"), f"{cat} pattern is not compiled"
        assert pattern.flags & 2, f"{cat} pattern should be case-insensitive"


def test_industrial_and_agricultural_have_explicit_patterns():
    """The two asset classes the platform's strictest exclusion runs target
    must always be in the registry. New asset classes can be added; these
    two must not be removed."""
    assert "industrial_land" in EXCLUSION_NAME_PATTERNS
    assert "agricultural_land" in EXCLUSION_NAME_PATTERNS
