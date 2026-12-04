"""Tests for the S1 ISIC Rev. 4 resolver (land asset-class bridge)."""
from __future__ import annotations

import pytest

from src.agentic_layer.services.isic_resolver import (
    all_known_categories,
    category_to_isic,
    isic_metadata,
    isic_to_categories,
    reset_cache,
)


@pytest.fixture(autouse=True)
def _clean():
    reset_cache()
    yield
    reset_cache()


_LAND_CLASSES = (
    "industrial_land",
    "residential_land",
    "commercial_land",
    "agricultural_land",
    "mixed_development_land",
    "transit_oriented_land",
)


# ── Forward lookups ─────────────────────────────────────────────────────────


@pytest.mark.parametrize("category", list(_LAND_CLASSES))
def test_forward_lookup_land_classes_map_to_real_estate(category):
    # Every land asset class sits under ISIC 6810 (real-estate activities).
    assert category_to_isic(category) == "6810"


def test_forward_lookup_unknown_returns_none():
    assert category_to_isic("unknown_category_xyz") is None


def test_forward_lookup_case_insensitive():
    assert category_to_isic("INDUSTRIAL_LAND") == "6810"
    assert category_to_isic("Industrial_Land") == "6810"


def test_forward_lookup_empty_returns_none():
    assert category_to_isic("") is None
    assert category_to_isic("   ") is None


# ── Reverse lookups ─────────────────────────────────────────────────────────


def test_reverse_real_estate_primary_covers_land_classes():
    """6810 is the shared primary for every land asset class, so the
    reverse lookup returns all of them."""
    cats = isic_to_categories("6810")
    assert set(cats) == set(_LAND_CLASSES)


def test_reverse_related_code_resolves_specific_class():
    """Industrial land's related codes include 5210 (warehousing); the
    reverse lookup on 5210 finds industrial_land."""
    assert "industrial_land" in isic_to_categories("5210")


def test_reverse_unknown_returns_empty():
    assert isic_to_categories("9999") == ()


def test_reverse_empty_returns_empty():
    assert isic_to_categories("") == ()


# ── Metadata ────────────────────────────────────────────────────────────────


def test_metadata_carries_isic_section_division():
    md = isic_metadata("industrial_land")
    assert md is not None
    assert md.primary_code == "6810"
    assert md.parent_section == "L"
    assert md.parent_division == "68"


def test_metadata_unknown_returns_none():
    assert isic_metadata("garbage_category") is None


# ── Listing ─────────────────────────────────────────────────────────────────


def test_all_known_categories_returns_sorted_land_classes():
    cats = all_known_categories()
    assert set(cats) == set(_LAND_CLASSES)
    assert cats == tuple(sorted(cats))
