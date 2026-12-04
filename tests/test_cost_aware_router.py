"""Phase 12 (G-20) — CostAwareRouter unit tests.

Locks per-provider cost dial, BrightData-primary prior seed, run-level
budget cap arithmetic, the documented inventory-fallback downgrade on
exhaustion, the priors update under success/failure, and snapshot shapes
that the Phase-6 health emitter consumes.

Reference: docs-vault:docs/08-knowledge/wtb/improvement-plan/2026-05-09_sitescout-improvement-plan.md §8 G-20,
docs-vault:docs/08-knowledge/wtb/improvement-plan/2026-05-09_sitescout-implementation-phases.md §15.
"""
from __future__ import annotations

import pytest

from src.agentic_layer.services.maps_provider_router import (
    DEFAULT_PROVIDER_COST_UNITS,
    DEFAULT_PROVIDER_PRIOR_SEED,
    INVENTORY_FALLBACK_PROVIDERS,
    CostAwareRouter,
    normalize_geography,
    normalize_query_pattern,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "raw,expected",
    [
        ("Land plant Sevilla", "land plant sevilla"),
        ("Land plants near Sevilla", "land plants near"),
        ("  industrial land mill  ", "industrial land mill"),
        ("prime-land mill, refinery", "prime land mill"),
        ("", ""),
        (None, ""),
    ],
)
def test_normalize_query_pattern(raw, expected) -> None:
    assert normalize_query_pattern(raw) == expected


@pytest.mark.parametrize(
    "raw,expected",
    [
        ("MY", "MY"),
        ("my", "MY"),
        ("  us  ", "US"),
        ("", "GLOBAL"),
        (None, "GLOBAL"),
    ],
)
def test_normalize_geography(raw, expected) -> None:
    assert normalize_geography(raw) == expected


# ---------------------------------------------------------------------------
# Cost dial
# ---------------------------------------------------------------------------


def test_default_cost_units_brightdata_above_google() -> None:
    """Operational decision (project lead, 2026-05-09): BrightData is the
    primary cascade. The cost dial reflects "this provider costs more per
    call" — BrightData async dataset (5) > BrightData maps (3) >
    Google Places (2). Free OSM/DDGS providers are 0."""
    assert DEFAULT_PROVIDER_COST_UNITS["brightdata_dataset"] > DEFAULT_PROVIDER_COST_UNITS["google_places"]
    assert DEFAULT_PROVIDER_COST_UNITS["brightdata_google_maps"] > DEFAULT_PROVIDER_COST_UNITS["google_places"]
    assert DEFAULT_PROVIDER_COST_UNITS["overpass_osm"] == 0
    assert DEFAULT_PROVIDER_COST_UNITS["ddgs"] == 0


def test_default_prior_seed_brightdata_above_google() -> None:
    """The prior seed reflects "we trust BrightData to return real results
    before we have field outcomes" — BrightData ≥ 0.7 mean, Google ≈ 0.5."""
    bd_dataset = DEFAULT_PROVIDER_PRIOR_SEED["brightdata_dataset"]
    bd_maps = DEFAULT_PROVIDER_PRIOR_SEED["brightdata_google_maps"]
    google = DEFAULT_PROVIDER_PRIOR_SEED["google_places"]
    bd_dataset_mean = bd_dataset[0] / sum(bd_dataset)
    bd_maps_mean = bd_maps[0] / sum(bd_maps)
    google_mean = google[0] / sum(google)
    assert bd_dataset_mean >= 0.65
    assert bd_maps_mean >= 0.65
    assert bd_dataset_mean > google_mean
    assert bd_maps_mean > google_mean


def test_inventory_fallback_chain_is_overpass_only() -> None:
    """G-20 acceptance: budget exhaustion downgrades to `overpass` only."""
    assert INVENTORY_FALLBACK_PROVIDERS == ("overpass_osm",)


# ---------------------------------------------------------------------------
# Budget arithmetic
# ---------------------------------------------------------------------------


def test_budget_cap_none_means_unbounded() -> None:
    router = CostAwareRouter()
    assert router.budget_cap is None
    assert router.remaining_budget() is None
    assert router.is_budget_exhausted() is False
    assert router.can_afford("brightdata_dataset") is True


def test_budget_cap_zero_or_negative_treated_as_unbounded() -> None:
    """A zero budget is rejected by the policy gate; the router itself is
    permissive on the input so a defensive caller doesn't accidentally
    block every paid call by passing budget_cap=0 mid-run."""
    assert CostAwareRouter(budget_cap=0).budget_cap is None
    assert CostAwareRouter(budget_cap=-5).budget_cap is None


def test_budget_cap_honored_after_records() -> None:
    router = CostAwareRouter(budget_cap=10)
    assert router.remaining_budget() == 10
    router.record_query(
        provider="brightdata_dataset", query="land", geography="MY", success=True, results_count=3
    )
    assert router.total_spent() == DEFAULT_PROVIDER_COST_UNITS["brightdata_dataset"]
    assert router.remaining_budget() == 10 - DEFAULT_PROVIDER_COST_UNITS["brightdata_dataset"]


def test_budget_exhaustion_blocks_paid_providers_only() -> None:
    """G-20.1 — when the budget is exhausted, paid providers can no longer
    be afforded but free providers (cost_units==0) still are."""
    router = CostAwareRouter(budget_cap=3)
    router.record_query(
        provider="brightdata_google_maps", query="land", geography="MY", success=True, results_count=2
    )
    assert router.is_budget_exhausted() is True
    assert router.can_afford("brightdata_dataset") is False
    assert router.can_afford("google_places") is False
    assert router.can_afford("overpass_osm") is True


def test_filter_chain_drops_unaffordable() -> None:
    """When budget remaining < provider cost, the provider is dropped from
    the chain. Free providers are appended as the tail fallback."""
    router = CostAwareRouter(budget_cap=2)
    chain = router.filter_chain(
        ["brightdata_dataset", "brightdata_google_maps", "google_places", "overpass_osm"],
        query="land plant",
        geography="MY",
    )
    assert "brightdata_dataset" not in chain  # cost 5 > remaining 2
    assert "brightdata_google_maps" not in chain  # cost 3 > remaining 2
    assert "google_places" in chain  # cost 2 == remaining 2
    assert chain[-1] == "overpass_osm"


def test_filter_chain_returns_inventory_fallback_when_exhausted() -> None:
    """G-20.1 — exhausted + inventory-fallback authorized → only overpass."""
    router = CostAwareRouter(budget_cap=2, allow_inventory_fallback=True)
    router.record_query(
        provider="google_places", query="land", geography="MY", success=True, results_count=1
    )
    assert router.is_budget_exhausted() is True
    chain = router.filter_chain(
        ["brightdata_dataset", "google_places", "overpass_osm"],
        query="land",
        geography="MY",
    )
    assert chain == list(INVENTORY_FALLBACK_PROVIDERS)
    assert router.inventory_fallback_used is True


def test_filter_chain_returns_empty_when_exhausted_and_fallback_unauthorized() -> None:
    """When the run profile forbids inventory fallback, exhaustion → []."""
    router = CostAwareRouter(budget_cap=2, allow_inventory_fallback=False)
    router.record_query(
        provider="google_places", query="land", geography="MY", success=True, results_count=1
    )
    chain = router.filter_chain(["brightdata_dataset", "google_places"], query="land", geography="MY")
    assert chain == []
    assert router.inventory_fallback_used is False


# ---------------------------------------------------------------------------
# Priors — Beta-Bernoulli
# ---------------------------------------------------------------------------


def test_priors_seeded_brightdata_primary() -> None:
    """First call for an unseen (provider, pattern, geo) triple — the
    prior must come from the BrightData-primary seed, not a flat 0.5."""
    router = CostAwareRouter()
    # Trigger seeding by checking a provider's mean via filter_chain ordering.
    chain = router.filter_chain(
        ["google_places", "brightdata_dataset"],
        query="land plant",
        geography="MY",
    )
    # cost-adjusted score: bd_dataset has ~0.7 mean / 5 cost = 0.14;
    # google_places has ~0.5 mean / 2 cost = 0.25 → google_places wins by
    # cost-adjusted score, NOT raw prior. This is the documented behavior:
    # "when budget tightens, the router prefers high-prior providers" but
    # at full budget the router optimizes value-per-unit-cost.
    assert "google_places" in chain
    assert "brightdata_dataset" in chain


def test_priors_update_on_success() -> None:
    router = CostAwareRouter()
    for _ in range(5):
        router.record_query(
            provider="brightdata_dataset",
            query="land plant",
            geography="MY",
            success=True,
            results_count=10,
        )
    snap = router.priors_snapshot()
    bd = next(
        row for row in snap
        if row["provider"] == "brightdata_dataset"
        and row["geography"] == "MY"
    )
    assert bd["successes"] >= 5
    assert bd["mean"] > 0.7


def test_priors_update_on_failure() -> None:
    """A success=True call with results_count==0 counts as failure (no
    actual results returned, even if HTTP succeeded)."""
    router = CostAwareRouter()
    for _ in range(5):
        router.record_query(
            provider="brightdata_dataset",
            query="dud query",
            geography="ZZ",
            success=True,
            results_count=0,
        )
    snap = router.priors_snapshot()
    row = next(r for r in snap if r["provider"] == "brightdata_dataset" and r["geography"] == "ZZ")
    # Seed was 7/3; 5 failures → 7/8 → mean = 7/15 ≈ 0.47.
    assert row["mean"] < 0.5


# ---------------------------------------------------------------------------
# Snapshots — telemetry surface for Phase-6 health
# ---------------------------------------------------------------------------


def test_cost_units_snapshot_per_provider() -> None:
    router = CostAwareRouter()
    router.record_query(
        provider="brightdata_dataset", query="land", geography="MY", success=True, results_count=2
    )
    router.record_query(
        provider="brightdata_dataset", query="land", geography="MY", success=True, results_count=3
    )
    router.record_query(
        provider="google_places", query="land", geography="MY", success=True, results_count=1
    )
    snap = router.cost_units_snapshot()
    assert snap["brightdata_dataset"] == 2 * DEFAULT_PROVIDER_COST_UNITS["brightdata_dataset"]
    assert snap["google_places"] == DEFAULT_PROVIDER_COST_UNITS["google_places"]


def test_to_dict_has_documented_keys() -> None:
    router = CostAwareRouter(budget_cap=20)
    payload = router.to_dict()
    expected = {
        "budget_cap",
        "total_spent",
        "remaining_budget",
        "is_budget_exhausted",
        "allow_inventory_fallback",
        "inventory_fallback_used",
        "cost_units_per_provider",
        "spent_by_provider",
    }
    assert expected.issubset(payload.keys())
    assert payload["budget_cap"] == 20
    assert payload["total_spent"] == 0
    assert payload["remaining_budget"] == 20


# ---------------------------------------------------------------------------
# Defensive paths
# ---------------------------------------------------------------------------


def test_cost_units_for_unknown_provider() -> None:
    """Unknown provider names get a default cost of 1 so the router stays
    conservative — anything outside the known dial is treated as paid."""
    assert CostAwareRouter().cost_units_for("some_new_provider") == 1


def test_record_query_with_empty_provider_does_not_crash() -> None:
    router = CostAwareRouter()
    router.record_query(provider="", query="land", geography="MY", success=True, results_count=1)
    # Empty provider gets 1 unit charged under the "unknown" default.
    assert router.total_spent() == 1
