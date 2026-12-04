"""Phase 3 (G-05) — deterministic priority score tests.

Locks the two acceptance criteria:
  1. `priority_score` is reproducible from `priority_components` (no hidden state).
  2. Sorting by `priority_score` reproduces the Decision Room order.

Plus extensive coverage of monotonicity, range, and dedup-penalty effects.

Reference: docs-vault:docs/08-knowledge/wtb/improvement-plan/2026-05-09_sitescout-improvement-plan.md §8 G-05.
"""
from __future__ import annotations

import pytest

from src.agentic_layer.services.priority_score import (
    DEFAULT_WEIGHTS,
    PriorityWeights,
    compute_priority_score,
    haversine_km,
    reproduce_priority_score,
)


def _kwargs(**overrides):
    base = dict(
        land_relevance_score=0.85,
        confidence_score=0.80,
        geocode_confidence=0.95,
        provenance_strength=0.58,
        candidate_asset_role="greenfield",
        target_asset_role="greenfield",
        distance_km=12.0,
        estimated_gdv=120.0,
        is_duplicate=False,
        qualification_warning_count=0,
    )
    base.update(overrides)
    return base


# ---------------------------------------------------------------------------
# Acceptance criterion 1: reproducible from sub-scores
# ---------------------------------------------------------------------------


def test_score_reproducible_from_components() -> None:
    score, components = compute_priority_score(**_kwargs())
    assert reproduce_priority_score(components) == score


def test_score_reproducible_under_random_inputs() -> None:
    """Coverage for multiple input combinations."""
    cases = [
        _kwargs(land_relevance_score=0.0, confidence_score=0.0, geocode_confidence=0.0),
        _kwargs(provenance_strength=1.0, distance_km=0.0),
        _kwargs(is_duplicate=True),
        _kwargs(qualification_warning_count=3),
        _kwargs(candidate_asset_role="greenfield", target_asset_role="brownfield"),
        _kwargs(estimated_gdv=10000.0),  # outside band
        _kwargs(estimated_gdv=None),
        _kwargs(distance_km=None),
    ]
    for case in cases:
        score, components = compute_priority_score(**case)
        assert reproduce_priority_score(components) == score, (
            f"Reproducibility failed for {case}"
        )


# ---------------------------------------------------------------------------
# Range / clamping
# ---------------------------------------------------------------------------


def test_score_is_clamped_to_unit_interval() -> None:
    """All-1.0 inputs without penalties → 1.0 cap."""
    score, _ = compute_priority_score(
        **_kwargs(
            land_relevance_score=1.0,
            confidence_score=1.0,
            geocode_confidence=1.0,
            provenance_strength=1.0,
            distance_km=0.0,
            estimated_gdv=100.0,
        )
    )
    assert score == 1.0

    # Excessive penalties → 0.0 floor.
    score_neg, _ = compute_priority_score(
        **_kwargs(is_duplicate=True, qualification_warning_count=999, land_relevance_score=0.0)
    )
    assert score_neg >= 0.0


# ---------------------------------------------------------------------------
# Acceptance criterion 2: sorting matches the persisted score
# ---------------------------------------------------------------------------


def test_sorting_matches_persisted_scores() -> None:
    """Build N candidates, sort by computed score, sort by persisted score
    field — both orderings must be identical."""
    candidates = []
    for i, conf in enumerate([0.3, 0.9, 0.5, 0.7, 0.1]):
        score, components = compute_priority_score(**_kwargs(confidence_score=conf))
        candidates.append({"id": i, "priority_score": score, "components": components})

    by_computed = sorted(candidates, key=lambda c: c["priority_score"], reverse=True)
    by_reproduced = sorted(
        candidates,
        key=lambda c: reproduce_priority_score(c["components"]),
        reverse=True,
    )
    assert [c["id"] for c in by_computed] == [c["id"] for c in by_reproduced]


# ---------------------------------------------------------------------------
# Monotonicity
# ---------------------------------------------------------------------------


def test_higher_provenance_strength_yields_higher_score() -> None:
    weak, _ = compute_priority_score(**_kwargs(provenance_strength=0.0))
    strong, _ = compute_priority_score(**_kwargs(provenance_strength=1.0))
    assert strong > weak


def test_higher_geocode_confidence_yields_higher_score() -> None:
    bad, _ = compute_priority_score(**_kwargs(geocode_confidence=0.30))
    good, _ = compute_priority_score(**_kwargs(geocode_confidence=1.0))
    assert good > bad


def test_closer_anchor_yields_higher_score() -> None:
    far, _ = compute_priority_score(**_kwargs(distance_km=200.0))
    near, _ = compute_priority_score(**_kwargs(distance_km=2.0))
    assert near > far


def test_asset_role_match_yields_higher_score() -> None:
    matched, _ = compute_priority_score(
        **_kwargs(candidate_asset_role="greenfield", target_asset_role="greenfield")
    )
    mismatched, _ = compute_priority_score(
        **_kwargs(candidate_asset_role="brownfield", target_asset_role="greenfield")
    )
    assert matched > mismatched


# ---------------------------------------------------------------------------
# Penalties
# ---------------------------------------------------------------------------


def test_duplicate_penalty_lowers_score() -> None:
    primary, _ = compute_priority_score(**_kwargs(is_duplicate=False))
    duplicate, _ = compute_priority_score(**_kwargs(is_duplicate=True))
    assert duplicate < primary
    assert primary - duplicate == pytest.approx(DEFAULT_WEIGHTS.dedup_penalty, abs=1e-3)


def test_qualification_warnings_penalize_score_proportionally() -> None:
    none, _ = compute_priority_score(**_kwargs(qualification_warning_count=0))
    one, _ = compute_priority_score(**_kwargs(qualification_warning_count=1))
    two, _ = compute_priority_score(**_kwargs(qualification_warning_count=2))
    assert none > one > two


# ---------------------------------------------------------------------------
# Edge cases
# ---------------------------------------------------------------------------


def test_none_distance_treats_as_zero_proximity() -> None:
    """A candidate with no distance can't be rewarded for proximity."""
    score_none, _ = compute_priority_score(**_kwargs(distance_km=None))
    score_far, _ = compute_priority_score(**_kwargs(distance_km=10000.0))
    # Far is still a tiny positive proximity → very close to None case.
    # The explicit-None case must NOT be penalised (>= far).
    assert score_none >= score_far - 0.001


def test_unknown_asset_role_yields_zero_match() -> None:
    score, components = compute_priority_score(
        **_kwargs(candidate_asset_role="", target_asset_role="greenfield")
    )
    assert components["asset_role_match"] == 0.0


def test_gdv_outside_band_decays() -> None:
    inside, ci = compute_priority_score(**_kwargs(estimated_gdv=120.0))
    huge, ch = compute_priority_score(**_kwargs(estimated_gdv=10_000_000.0))
    assert ci["gdv_calibration_prior"] == 1.0
    assert ch["gdv_calibration_prior"] < 1.0
    assert huge < inside


def test_zero_gdv_zeroes_the_prior() -> None:
    _, components = compute_priority_score(**_kwargs(estimated_gdv=0.0))
    assert components["gdv_calibration_prior"] == 0.0


# ---------------------------------------------------------------------------
# Custom weights
# ---------------------------------------------------------------------------


def test_custom_weights_alter_scores_predictably() -> None:
    custom = PriorityWeights(
        land_relevance_score=1.0,
        confidence_score=0.0,
        geocode_confidence=0.0,
        provenance_strength=0.0,
        asset_role_match=0.0,
        proximity_score=0.0,
        gdv_calibration_prior=0.0,
        dedup_penalty=0.0,
        qualification_warning_penalty=0.0,
    )
    score, _ = compute_priority_score(**_kwargs(land_relevance_score=0.42), weights=custom)
    assert score == pytest.approx(0.42, abs=1e-3)


# ---------------------------------------------------------------------------
# Haversine helper
# ---------------------------------------------------------------------------


def test_haversine_zero_distance() -> None:
    assert haversine_km(anchor_lat=1.8, anchor_lon=20.65958, lat=1.8, lon=20.65958) == pytest.approx(0.0)


def test_haversine_known_distance_region_a_countryc() -> None:
    """Region A (~10.5, 20.5) to central CountryC (~1.3521, 103.8198) is roughly 53 km."""
    d = haversine_km(anchor_lat=10.5, anchor_lon=20.5, lat=1.3521, lon=103.8198)
    assert 50.0 <= d <= 56.0
