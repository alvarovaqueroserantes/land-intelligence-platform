"""Phase 12 (G-25) — sweep-launch policy engine tests.

Locks the documented checks of `PolicyEngine.evaluate_landintel_sweep_launch`:
anchor coordinate bounds, search radius limits, provider strategy, budget
cap presence, and inventory-fallback authorization.

Reference: docs-vault:docs/08-knowledge/wtb/improvement-plan/2026-05-09_sitescout-improvement-plan.md §8 G-25,
docs-vault:docs/08-knowledge/wtb/improvement-plan/2026-05-09_sitescout-implementation-phases.md §15.4.
"""
from __future__ import annotations

import pytest

from src.runtime.policy import PolicyEngine


@pytest.fixture
def engine() -> PolicyEngine:
    return PolicyEngine()


# ---------------------------------------------------------------------------
# Happy path
# ---------------------------------------------------------------------------


def test_legitimate_launch_allowed(engine: PolicyEngine) -> None:
    decisions = engine.evaluate_landintel_sweep_launch(
        site={"lat": 1.5, "lon": 103.7},
        search_radius_km=25.0,
        provider_strategy="auto",
        budget_units=20,
        allow_inventory_fallback=True,
        run_profile="development",
    )
    assert any(d.decision == "allow" for d in decisions)
    assert not any(d.decision == "deny" for d in decisions)


def test_unbounded_budget_legacy_behavior_allowed(engine: PolicyEngine) -> None:
    """Omitting `budget_units` preserves the legacy unbounded behavior."""
    decisions = engine.evaluate_landintel_sweep_launch(
        site={"lat": 41.4, "lon": -5.99},
        search_radius_km=15.0,
    )
    assert any(d.decision == "allow" for d in decisions)


# ---------------------------------------------------------------------------
# Anchor bounds
# ---------------------------------------------------------------------------


def test_out_of_bounds_anchor_denied(engine: PolicyEngine) -> None:
    decisions = engine.evaluate_landintel_sweep_launch(
        site={"lat": 200.0, "lon": 999.0},
        search_radius_km=25.0,
    )
    assert any(d.decision == "deny" and d.policy == "anchor_coordinate_bounds" for d in decisions)


def test_non_numeric_anchor_denied(engine: PolicyEngine) -> None:
    decisions = engine.evaluate_landintel_sweep_launch(
        site={"lat": "not-a-number", "lon": "also-not"},
        search_radius_km=25.0,
    )
    assert any(d.decision == "deny" and d.policy == "anchor_coordinate_bounds" for d in decisions)


# ---------------------------------------------------------------------------
# Search radius
# ---------------------------------------------------------------------------


def test_radius_above_limit_denied(engine: PolicyEngine) -> None:
    decisions = engine.evaluate_landintel_sweep_launch(
        site={"lat": 1.5, "lon": 103.7},
        search_radius_km=500.0,
    )
    assert any(d.decision == "deny" and d.policy == "anchored_search_radius_limit" for d in decisions)


def test_radius_unusually_large_warns(engine: PolicyEngine) -> None:
    decisions = engine.evaluate_landintel_sweep_launch(
        site={"lat": 1.5, "lon": 103.7},
        search_radius_km=150.0,
    )
    assert any(d.decision == "warn" and d.policy == "anchored_search_radius_large" for d in decisions)


# ---------------------------------------------------------------------------
# Provider strategy
# ---------------------------------------------------------------------------


def test_unknown_provider_strategy_denied(engine: PolicyEngine) -> None:
    decisions = engine.evaluate_landintel_sweep_launch(
        site={"lat": 1.5, "lon": 103.7},
        search_radius_km=25.0,
        provider_strategy="some_made_up_provider",
    )
    assert any(
        d.decision == "deny" and d.policy == "landintel_provider_strategy_known"
        for d in decisions
    )


@pytest.mark.parametrize(
    "strategy",
    ["auto", "google_places", "brightdata_dataset", "brightdata_google_maps", "overpass"],
)
def test_documented_provider_strategies_allowed(engine: PolicyEngine, strategy: str) -> None:
    decisions = engine.evaluate_landintel_sweep_launch(
        site={"lat": 1.5, "lon": 103.7},
        search_radius_km=25.0,
        provider_strategy=strategy,
    )
    assert not any(
        d.decision == "deny" and d.policy == "landintel_provider_strategy_known"
        for d in decisions
    )


# ---------------------------------------------------------------------------
# Budget cap
# ---------------------------------------------------------------------------


def test_budget_cap_zero_denied(engine: PolicyEngine) -> None:
    decisions = engine.evaluate_landintel_sweep_launch(
        site={"lat": 1.5, "lon": 103.7},
        search_radius_km=25.0,
        budget_units=0,
    )
    assert any(
        d.decision == "deny" and d.policy == "landintel_budget_cap_positive"
        for d in decisions
    )


def test_budget_cap_negative_denied(engine: PolicyEngine) -> None:
    decisions = engine.evaluate_landintel_sweep_launch(
        site={"lat": 1.5, "lon": 103.7},
        search_radius_km=25.0,
        budget_units=-10,
    )
    assert any(d.decision == "deny" for d in decisions)


def test_budget_cap_unusually_large_warns(engine: PolicyEngine) -> None:
    decisions = engine.evaluate_landintel_sweep_launch(
        site={"lat": 1.5, "lon": 103.7},
        search_radius_km=25.0,
        budget_units=50_000,
    )
    assert any(
        d.decision == "warn" and d.policy == "landintel_budget_cap_unusually_large"
        for d in decisions
    )


# ---------------------------------------------------------------------------
# Inventory fallback authorization
# ---------------------------------------------------------------------------


def test_production_profile_with_inventory_fallback_denied(engine: PolicyEngine) -> None:
    decisions = engine.evaluate_landintel_sweep_launch(
        site={"lat": 1.5, "lon": 103.7},
        search_radius_km=25.0,
        allow_inventory_fallback=True,
        run_profile="production",
    )
    assert any(
        d.decision == "deny" and d.policy == "landintel_inventory_fallback_unauthorized"
        for d in decisions
    )


def test_staging_profile_with_inventory_fallback_allowed(engine: PolicyEngine) -> None:
    decisions = engine.evaluate_landintel_sweep_launch(
        site={"lat": 1.5, "lon": 103.7},
        search_radius_km=25.0,
        allow_inventory_fallback=True,
        run_profile="staging",
    )
    assert not any(
        d.decision == "deny" and d.policy == "landintel_inventory_fallback_unauthorized"
        for d in decisions
    )


def test_production_profile_without_inventory_fallback_allowed(engine: PolicyEngine) -> None:
    """The combination "production + inventory_fallback=False" is the
    intended deployment configuration."""
    decisions = engine.evaluate_landintel_sweep_launch(
        site={"lat": 1.5, "lon": 103.7},
        search_radius_km=25.0,
        allow_inventory_fallback=False,
        run_profile="production",
    )
    assert any(d.decision == "allow" for d in decisions)


# ---------------------------------------------------------------------------
# Response shape
# ---------------------------------------------------------------------------


def test_policy_decision_to_dict_documented_keys(engine: PolicyEngine) -> None:
    decisions = engine.evaluate_landintel_sweep_launch(
        site={"lat": 1.5, "lon": 103.7},
        search_radius_km=25.0,
    )
    for decision in decisions:
        payload = decision.to_dict()
        assert {"decision", "policy", "severity", "reason", "createdAt"}.issubset(payload.keys())
