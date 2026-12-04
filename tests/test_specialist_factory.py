"""Tests for the specialist factory."""
from __future__ import annotations

import pytest

from src.agentic_layer.specialists import (
    KNOWN_SPECIALIST_CATEGORIES,
    get_specialist_for,
)
from src.agentic_layer.specialists._factory import reset_factory_cache


@pytest.fixture(autouse=True)
def _reset():
    reset_factory_cache()
    yield
    reset_factory_cache()


@pytest.mark.parametrize("category,expected_cls_name", [
    ("industrial_land", "LandValuationSpecialist"),
    ("residential_land", "LandValuationSpecialist"),
    ("commercial_land", "LandValuationSpecialist"),
    ("agricultural_land", "LandValuationSpecialist"),
    ("mixed_development_land", "LandValuationSpecialist"),
    ("transit_oriented_land", "LandValuationSpecialist"),
])
def test_factory_resolves_known_categories(category, expected_cls_name):
    spec = get_specialist_for(category)
    assert spec is not None
    assert type(spec).__name__ == expected_cls_name


def test_factory_returns_none_for_unknown():
    assert get_specialist_for("does_not_exist") is None
    assert get_specialist_for("") is None
    assert get_specialist_for(None) is None


def test_factory_normalises_case_and_whitespace():
    assert get_specialist_for("INDUSTRIAL_LAND") is not None
    assert get_specialist_for("  industrial_land  ") is not None
    assert get_specialist_for("Industrial_Land") is not None


def test_known_categories_tuple_matches_factory():
    """Every category in KNOWN_SPECIALIST_CATEGORIES must resolve."""
    for cat in KNOWN_SPECIALIST_CATEGORIES:
        assert get_specialist_for(cat) is not None, f"factory missing {cat}"


def test_factory_caches_instances():
    """Subsequent calls return the same instance (lru_cache)."""
    a = get_specialist_for("industrial_land")
    b = get_specialist_for("industrial_land")
    assert a is b
