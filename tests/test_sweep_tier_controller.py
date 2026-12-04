"""Phase 4 (G-08) — SweepTierController unit tests.

Locks the four documented stop conditions, the schedule resolver, and the
per-tier accumulation/dedup contract. All tests use deterministic in-memory
callbacks — no network, no agent invocation.

Reference: docs-vault:docs/08-knowledge/wtb/improvement-plan/2026-05-09_sitescout-improvement-plan.md §8 G-08.
"""
from __future__ import annotations

from collections import Counter
from typing import Any

import pytest

from src.agentic_layer.services.sweep_tier_controller import (
    DEFAULT_EPSILON_MARGINAL,
    DEFAULT_K_PER_CATEGORY,
    DEFAULT_TIER_SCHEDULE_KM,
    STOP,
    SweepTierController,
    TierBatchResult,
    TierResult,
    evaluate_stop_condition,
    resolve_tier_schedule,
)


@pytest.fixture(autouse=True)
def _clear_tier_schedule_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """Isolate tier-schedule tests from the `.env` sweet-spot override.

    `REOS_LANDINTEL_TIER_SCHEDULE_KM` is set in `.env` to 25,50,75,100 for
    production sweet-spot runs. These unit tests exercise the documented
    *function-level* defaults (25,50,75), so we strip the override.
    """
    monkeypatch.delenv("REOS_LANDINTEL_TIER_SCHEDULE_KM", raising=False)


# ---------------------------------------------------------------------------
# resolve_tier_schedule
# ---------------------------------------------------------------------------


def test_default_schedule_when_no_inputs() -> None:
    schedule = resolve_tier_schedule(explicit_schedule=None, radius_km_cap=None)
    assert schedule == DEFAULT_TIER_SCHEDULE_KM


def test_explicit_schedule_is_sorted_and_deduped() -> None:
    schedule = resolve_tier_schedule(
        explicit_schedule=[50.0, 25.0, 50.0, 75.0], radius_km_cap=100.0
    )
    assert schedule == (25.0, 50.0, 75.0)


def test_explicit_schedule_capped_at_radius() -> None:
    schedule = resolve_tier_schedule(
        explicit_schedule=[25.0, 50.0, 75.0, 100.0], radius_km_cap=60.0
    )
    # 75 and 100 trimmed; 60 appended as final tier.
    assert schedule == (25.0, 50.0, 60.0)


def test_default_schedule_capped_at_short_radius() -> None:
    schedule = resolve_tier_schedule(explicit_schedule=None, radius_km_cap=20.0)
    # All defaults exceed the cap → single-tier sweep at 20 km.
    assert schedule == (20.0,)


def test_default_schedule_appends_cap_when_not_in_defaults() -> None:
    schedule = resolve_tier_schedule(explicit_schedule=None, radius_km_cap=60.0)
    assert schedule == (25.0, 50.0, 60.0)


def test_default_schedule_when_cap_matches_existing_tier() -> None:
    schedule = resolve_tier_schedule(explicit_schedule=None, radius_km_cap=50.0)
    assert schedule == (25.0, 50.0)


def test_negative_or_zero_radii_filtered() -> None:
    schedule = resolve_tier_schedule(
        explicit_schedule=[-5, 0, 25.0, 50.0], radius_km_cap=None
    )
    assert schedule == (25.0, 50.0)


# ---------------------------------------------------------------------------
# evaluate_stop_condition (unit-level)
# ---------------------------------------------------------------------------


def test_budget_takes_precedence() -> None:
    reason = evaluate_stop_condition(
        tier_index=0,
        schedule_length=3,
        by_category_so_far=Counter({"industrial_land": 100}),
        new_count_this_tier=20,
        cumulative_count_before_tier=0,
        budget_exhausted=True,
        quota_exhausted=True,
    )
    assert reason == STOP.BUDGET


def test_quota_takes_precedence_over_saturation() -> None:
    reason = evaluate_stop_condition(
        tier_index=0,
        schedule_length=3,
        by_category_so_far=Counter({"industrial_land": 100}),
        new_count_this_tier=20,
        cumulative_count_before_tier=0,
        quota_exhausted=True,
    )
    assert reason == STOP.QUOTA


def test_saturation_when_every_category_at_or_above_k() -> None:
    reason = evaluate_stop_condition(
        tier_index=0,
        schedule_length=3,
        by_category_so_far=Counter({"industrial_land": 12, "residential_land": 11}),
        new_count_this_tier=23,
        cumulative_count_before_tier=0,
        k_per_category=10,
    )
    assert reason == STOP.SATURATION


def test_no_saturation_when_one_category_short() -> None:
    reason = evaluate_stop_condition(
        tier_index=0,
        schedule_length=3,
        by_category_so_far=Counter({"industrial_land": 11, "residential_land": 5}),  # residential_land under K
        new_count_this_tier=16,
        cumulative_count_before_tier=0,
        k_per_category=10,
    )
    # Should not saturate — residential_land under K. Tier 0 of 3 → not max_tier.
    assert reason == STOP.NONE


def test_marginal_rate_below_epsilon() -> None:
    reason = evaluate_stop_condition(
        tier_index=1,  # Not the last tier
        schedule_length=3,
        by_category_so_far=Counter({"industrial_land": 5, "residential_land": 3}),  # under saturation
        new_count_this_tier=1,
        cumulative_count_before_tier=20,  # 1/20 = 5% < 10%
        epsilon_marginal=0.10,
    )
    assert reason == STOP.MARGINAL_RATE


def test_marginal_rate_above_epsilon_does_not_stop() -> None:
    reason = evaluate_stop_condition(
        tier_index=0,
        schedule_length=3,
        by_category_so_far=Counter({"industrial_land": 5}),
        new_count_this_tier=15,
        cumulative_count_before_tier=10,  # 15/10 = 150% growth
        epsilon_marginal=0.10,
    )
    assert reason == STOP.NONE


def test_marginal_rate_skipped_when_no_prior_cumulative() -> None:
    """First tier has cumulative_count_before_tier=0; division would be undefined."""
    reason = evaluate_stop_condition(
        tier_index=0,
        schedule_length=3,
        by_category_so_far=Counter({"industrial_land": 1}),
        new_count_this_tier=1,
        cumulative_count_before_tier=0,
    )
    assert reason == STOP.NONE


def test_max_tier_when_schedule_exhausted() -> None:
    reason = evaluate_stop_condition(
        tier_index=2,  # last index of a length-3 schedule
        schedule_length=3,
        by_category_so_far=Counter({"industrial_land": 5}),
        new_count_this_tier=5,
        cumulative_count_before_tier=5,
    )
    assert reason == STOP.MAX_TIER


# ---------------------------------------------------------------------------
# Controller.run — end-to-end driver
# ---------------------------------------------------------------------------


def _candidate(source_id: str, category: str = "industrial_land") -> dict[str, Any]:
    return {
        "source_id": source_id,
        "name": f"facility-{source_id}",
        "category": category,
        "lat": 1.8,
        "lon": 20.65958,
    }


def test_controller_walks_full_schedule_when_no_stop_triggers() -> None:
    """Three tiers, each yielding small distinct sets, none trigger early stop."""
    fake_tier_results = {
        25.0: [_candidate("A1"), _candidate("A2", category="residential_land")],
        50.0: [_candidate("B1"), _candidate("B2", category="residential_land")],
        75.0: [_candidate("C1"), _candidate("C2", category="residential_land")],
    }
    controller = SweepTierController(
        schedule=(25.0, 50.0, 75.0), k_per_category=100, epsilon_marginal=0.0
    )
    result = controller.run(
        target_id="ANCHOR-1",
        per_tier_fn=lambda r: fake_tier_results[r],
    )
    assert isinstance(result, TierBatchResult)
    assert len(result.tiers) == 3
    assert result.final_stop_reason == STOP.MAX_TIER
    assert {c["source_id"] for c in result.candidates} == {"A1", "A2", "B1", "B2", "C1", "C2"}
    assert all(t.tier_radius_km in {25.0, 50.0, 75.0} for t in result.tiers)


def test_controller_dedups_across_tiers_by_source_id() -> None:
    """A candidate seen at tier 25 must NOT be counted again at tier 50."""
    shared = _candidate("OVERLAP")
    fake = {25.0: [shared], 50.0: [shared, _candidate("NEW")], 75.0: []}
    controller = SweepTierController(schedule=(25.0, 50.0, 75.0))
    result = controller.run(target_id="A", per_tier_fn=lambda r: list(fake[r]))
    assert {c["source_id"] for c in result.candidates} == {"OVERLAP", "NEW"}
    # Tier 1: 1 new (OVERLAP). Tier 2: 1 new (NEW), OVERLAP filtered.
    assert result.tiers[0].new_count == 1
    assert result.tiers[1].new_count == 1


def test_controller_stops_on_saturation() -> None:
    """K=2 per category. Tier 0 yields 3 industrial_land + 3 residential_land → saturated immediately."""
    payload = [_candidate(f"P{i}", category="industrial_land") for i in range(3)] + [
        _candidate(f"Q{i}", category="residential_land") for i in range(3)
    ]
    controller = SweepTierController(
        schedule=(25.0, 50.0, 75.0), k_per_category=2, epsilon_marginal=0.0
    )
    result = controller.run(target_id="A", per_tier_fn=lambda r: payload if r == 25.0 else [])
    assert len(result.tiers) == 1
    assert result.final_stop_reason == STOP.SATURATION


def test_controller_stops_on_marginal_rate_below_epsilon() -> None:
    """Tier 1 gives 100. Tier 2 gives 1 NEW (1/100 = 1% < 10% epsilon) → stop."""
    fake = {
        25.0: [_candidate(f"A{i}") for i in range(100)],
        50.0: [_candidate("B1")],  # marginal new = 1
        75.0: [_candidate("C1")],
    }
    controller = SweepTierController(
        schedule=(25.0, 50.0, 75.0),
        k_per_category=10_000,  # never saturates
        epsilon_marginal=0.10,
    )
    result = controller.run(target_id="A", per_tier_fn=lambda r: fake[r])
    assert len(result.tiers) == 2
    assert result.final_stop_reason == STOP.MARGINAL_RATE


def test_controller_handles_quota_exhaustion() -> None:
    fake = {25.0: [_candidate("A")], 50.0: [_candidate("B")], 75.0: []}
    controller = SweepTierController(schedule=(25.0, 50.0, 75.0))
    quota_state = {"exhausted": False}

    def quota_check() -> bool:
        return quota_state["exhausted"]

    def per_tier_fn(r: float) -> list[dict[str, Any]]:
        if r == 50.0:
            quota_state["exhausted"] = True
        return fake[r]

    result = controller.run(target_id="A", per_tier_fn=per_tier_fn, quota_check=quota_check)
    assert result.final_stop_reason == STOP.QUOTA
    assert len(result.tiers) == 2  # stops after 50.0 because that's when quota exhausted


def test_controller_handles_budget_exhaustion_takes_precedence() -> None:
    controller = SweepTierController(schedule=(25.0, 50.0, 75.0))
    result = controller.run(
        target_id="A",
        per_tier_fn=lambda r: [_candidate("X")],
        budget_check=lambda: True,
    )
    assert result.final_stop_reason == STOP.BUDGET
    assert len(result.tiers) == 1


def test_controller_records_per_tier_telemetry() -> None:
    fake = {
        25.0: [_candidate("A1", category="industrial_land")],
        50.0: [_candidate("B1", category="residential_land")],
    }
    controller = SweepTierController(
        schedule=(25.0, 50.0), k_per_category=100, epsilon_marginal=0.0
    )
    result = controller.run(target_id="A", per_tier_fn=lambda r: fake[r])
    assert len(result.tiers) == 2
    t0 = result.tiers[0]
    assert isinstance(t0, TierResult)
    assert t0.tier_radius_km == 25.0
    assert t0.tier_index == 0
    assert t0.raw_count == 1
    assert t0.new_count == 1
    assert t0.cumulative_count == 1
    assert t0.by_category == {"industrial_land": 1}
    t1 = result.tiers[1]
    assert t1.cumulative_count == 2
    assert t1.by_category == {"industrial_land": 1, "residential_land": 1}


def test_controller_per_tier_callback_failure_treated_as_empty() -> None:
    """A throwing callback must NOT crash the sweep — the tier records 0 raw."""

    def per_tier_fn(r: float) -> list[dict[str, Any]]:
        raise RuntimeError("provider exploded")

    controller = SweepTierController(schedule=(25.0, 50.0))
    result = controller.run(target_id="A", per_tier_fn=per_tier_fn)
    assert result.final_stop_reason == STOP.MAX_TIER
    assert all(t.raw_count == 0 for t in result.tiers)


def test_controller_on_tier_start_callback_invoked() -> None:
    invocations: list[tuple[int, float]] = []
    controller = SweepTierController(schedule=(25.0, 50.0, 75.0))
    controller.run(
        target_id="A",
        per_tier_fn=lambda r: [_candidate(f"X{r}")],
        on_tier_start=lambda i, r: invocations.append((i, r)),
    )
    assert invocations == [(0, 25.0), (1, 50.0), (2, 75.0)]


def test_controller_default_constants_match_reference() -> None:
    """Reference §8 G-08 defaults: tiers 25/50/75; K=10 per category; ε=10%."""
    assert DEFAULT_TIER_SCHEDULE_KM == (25.0, 50.0, 75.0)
    assert DEFAULT_K_PER_CATEGORY == 10
    assert DEFAULT_EPSILON_MARGINAL == 0.10
