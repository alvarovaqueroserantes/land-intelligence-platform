"""W13 — Name-vs-asset-class sanity check tests."""
from __future__ import annotations

import pytest

from src.agentic_layer.services.name_category_sanity import (
    NameCategorySanityChecker,
    SanityVerdict,
    suggest_category,
)


@pytest.fixture
def checker():
    return NameCategorySanityChecker()


# ── Primary contradiction: a residential parcel labelled industrial ───────

def test_condominium_flagged_as_industrial_mismatch(checker):
    v = checker.check("Sunway Condominium Site", "industrial_land")
    assert v.passed is False
    assert v.reason == "name_category_mismatch"
    assert "condominium" in v.contradictory_tokens
    assert v.downgrade == pytest.approx(0.30)
    assert v.suggested_category == "residential_land"


def test_condominium_passes_as_residential(checker):
    v = checker.check("Sunway Condominium Site", "residential_land")
    assert v.passed is True
    assert v.downgrade == 0


# ── True positives stay true ──────────────────────────────────────────────

def test_industrial_park_passes_as_industrial(checker):
    v = checker.check("Example Town Industrial Park", "industrial_land")
    assert v.passed is True


def test_plantation_estate_passes_as_agricultural(checker):
    v = checker.check("Example Town Plantation Estate", "agricultural_land")
    assert v.passed is True


def test_name_without_token_passes_by_default():
    """Without a must-have token but no contradiction → passes by default."""
    v = NameCategorySanityChecker().check("Bandar Baru Development", "residential_land")
    assert v.passed is True


# ── Cross-class contradictions ────────────────────────────────────────────

def test_warehouse_flagged_as_residential():
    v = NameCategorySanityChecker().check("Example Town Logistics Warehouse", "residential_land")
    assert v.passed is False
    assert "warehouse" in v.contradictory_tokens


def test_plantation_flagged_as_commercial():
    v = NameCategorySanityChecker().check("Example Town Plantation Land", "commercial_land")
    assert v.passed is False
    assert "plantation" in v.contradictory_tokens


def test_non_land_operator_flagged():
    """A non-land operator (bank/insurer/shipping) is never a land parcel,
    so it's flagged for any predicted asset class."""
    v = NameCategorySanityChecker().check("Maybank Berhad", "industrial_land")
    assert v.passed is False
    assert v.reason == "name_category_mismatch"
    assert "bank" in v.contradictory_tokens


# ── Stricter mode ──────────────────────────────────────────────────────────

def test_require_must_have_any_flags_missing_token():
    checker = NameCategorySanityChecker(require_must_have_any=True)
    v = checker.check("Random Company Ltd", "commercial_land")
    assert v.passed is False
    assert v.reason == "missing_expected_token"


def test_require_must_have_any_off_by_default():
    v = NameCategorySanityChecker().check("Random Company Ltd", "commercial_land")
    assert v.passed is True


# ── Suggestor ──────────────────────────────────────────────────────────────

def test_suggest_category_for_residential():
    assert suggest_category("sunway condominium site") == "residential_land"


def test_suggest_category_for_industrial():
    assert suggest_category("senai logistics warehouse plot") == "industrial_land"


def test_suggest_category_for_agricultural():
    assert suggest_category("ladang kelapa sawit kahang") == "agricultural_land"


def test_suggest_category_returns_none_for_unknown():
    assert suggest_category("random llc") is None


# ── Defensive ──────────────────────────────────────────────────────────────

def test_empty_inputs_pass(checker):
    assert checker.check(None, None).passed is True
    assert checker.check("", "industrial_land").passed is True
    assert checker.check("name", "").passed is True


def test_unknown_category_passes(checker):
    """Unrecognised categories should not raise; just pass through."""
    assert checker.check("some name", "does_not_exist").passed is True
