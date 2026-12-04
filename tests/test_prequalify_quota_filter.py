"""P6.4 — Pre-qualify quota=0 filter tests.

The Approval Gate enforces ``per_category_quotas`` POST-qualify — every
industrial land candidate burned LLM tokens in run ``20260530T161130Z`` only to be
rejected as ``quota_exceeded``. P6.4 drops strict-zero-quota candidates
BEFORE qualify.

Locked invariants:

  1. ``_resolve_strict_zero_quota_categories`` returns ``set()`` when
     ``REOS_QUOTA_STRATEGY != "strict"`` (fill_down can re-allocate, so
     zeroes don't mean "never qualify").
  2. ``_filter_strict_zero_quota`` keeps every candidate when env is
     unset (legacy run / no manifest).
  3. ``_filter_strict_zero_quota`` drops only the matching categories
     when strict mode + zero quota is active; other categories survive.
"""
from __future__ import annotations

import json

import pytest

from src.agentic_layer.land_intel_agent import LandIntelAgent


def _row(category: str) -> tuple[str, str, dict, str]:
    return ("maps_provider", "brightdata", {"name": f"Mill {category}", "optimizer_category": category}, "evidence")


def test_resolver_empty_when_strategy_not_strict(monkeypatch):
    monkeypatch.setenv("REOS_QUOTA_STRATEGY", "fill_down")
    monkeypatch.setenv("REOS_PER_CATEGORY_QUOTAS_JSON", json.dumps({"industrial_land": 0, "residential_land": 0}))
    assert LandIntelAgent._resolve_strict_zero_quota_categories() == set()


def test_resolver_picks_only_zero_categories_when_strict(monkeypatch):
    monkeypatch.setenv("REOS_QUOTA_STRATEGY", "strict")
    monkeypatch.setenv("REOS_PER_CATEGORY_QUOTAS_JSON", json.dumps({
        "industrial_land": 0,
        "residential_land": 0,
        "commercial_land": 80,
        "agro_industrial": 50,
    }))
    assert LandIntelAgent._resolve_strict_zero_quota_categories() == {"industrial_land", "residential_land"}


def test_resolver_returns_empty_when_env_unset(monkeypatch):
    monkeypatch.delenv("REOS_QUOTA_STRATEGY", raising=False)
    monkeypatch.delenv("REOS_PER_CATEGORY_QUOTAS_JSON", raising=False)
    assert LandIntelAgent._resolve_strict_zero_quota_categories() == set()


def test_filter_drops_only_zero_quota_categories(monkeypatch):
    monkeypatch.setenv("REOS_QUOTA_STRATEGY", "strict")
    monkeypatch.setenv("REOS_PER_CATEGORY_QUOTAS_JSON", json.dumps({
        "industrial_land": 0,
        "residential_land": 0,
        "commercial_land": 80,
    }))
    candidates = [
        _row("industrial_land"),
        _row("residential_land"),
        _row("commercial_land"),
        _row("agro_industrial"),
        _row("mixed_development_land"),
    ]
    kept, dropped = LandIntelAgent._filter_strict_zero_quota(candidates)
    kept_cats = {row[2]["optimizer_category"] for row in kept}
    assert kept_cats == {"commercial_land", "agro_industrial", "mixed_development_land"}
    assert dropped == 2  # industrial_land + residential_land


def test_filter_no_op_under_fill_down_strategy(monkeypatch):
    monkeypatch.setenv("REOS_QUOTA_STRATEGY", "fill_down")
    monkeypatch.setenv("REOS_PER_CATEGORY_QUOTAS_JSON", json.dumps({"industrial_land": 0}))
    candidates = [_row("industrial_land"), _row("commercial_land")]
    kept, dropped = LandIntelAgent._filter_strict_zero_quota(candidates)
    assert len(kept) == 2
    assert dropped == 0


def test_filter_no_op_when_env_unset(monkeypatch):
    monkeypatch.delenv("REOS_QUOTA_STRATEGY", raising=False)
    monkeypatch.delenv("REOS_PER_CATEGORY_QUOTAS_JSON", raising=False)
    candidates = [_row("industrial_land"), _row("commercial_land"), _row("agro_industrial")]
    kept, dropped = LandIntelAgent._filter_strict_zero_quota(candidates)
    assert len(kept) == 3
    assert dropped == 0


def test_filter_handles_malformed_env(monkeypatch):
    monkeypatch.setenv("REOS_QUOTA_STRATEGY", "strict")
    monkeypatch.setenv("REOS_PER_CATEGORY_QUOTAS_JSON", "not valid json {")
    candidates = [_row("industrial_land"), _row("commercial_land")]
    kept, dropped = LandIntelAgent._filter_strict_zero_quota(candidates)
    # Malformed env → fail safe → keep everything.
    assert len(kept) == 2
    assert dropped == 0
