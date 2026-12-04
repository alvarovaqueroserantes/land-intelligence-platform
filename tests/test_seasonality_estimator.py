"""Phase 16 (G-23) — SeasonalityEstimator unit tests.

Locks the documented `SeasonalityProfile` Pydantic-shape (length 12,
mean 1.0, confidence ∈ [0, 1]), the per-asset-class demand-absorption
priors, the non-default coverage on the documented land asset classes
(`residential_land`, `commercial_land`, `industrial_land`), the
uniform-default fallback for other classes, the defensive degraded path,
and the per-run telemetry that drives the G-23 acceptance ratio.

Reference: docs-vault:docs/08-knowledge/wtb/improvement-plan/2026-05-09_sitescout-improvement-plan.md §8 G-23,
docs-vault:docs/08-knowledge/wtb/improvement-plan/2026-05-09_sitescout-implementation-phases.md §19.4.
"""
from __future__ import annotations

import pytest

from src.agentic_layer.services.seasonality_estimator import (
    ALL_SEASONALITY_METHODS,
    METHOD_CATEGORY_PRIOR,
    METHOD_DEFAULT,
    METHOD_DEGRADED,
    METHOD_KG_BLENDED,
    MONTHLY_INDEX_LENGTH,
    SEASONAL_CATEGORIES,
    SeasonalityEstimator,
)

# An asset class with no documented demand-absorption prior → default path.
_UNSEASONAL = "agricultural_land"


# ---------------------------------------------------------------------------
# Documented constants
# ---------------------------------------------------------------------------


def test_monthly_index_length_is_12() -> None:
    """G-23 contract: `monthly_index: list[float], length 12`."""
    assert MONTHLY_INDEX_LENGTH == 12


def test_seasonal_categories_are_land_asset_classes() -> None:
    """G-23.1 acceptance applies to the land asset classes with a
    documented demand-absorption shape."""
    assert set(SEASONAL_CATEGORIES) == {
        "residential_land",
        "commercial_land",
        "industrial_land",
    }


def test_all_seasonality_methods_documented() -> None:
    assert set(ALL_SEASONALITY_METHODS) == {
        "category_prior",
        "kg_blended",
        "default",
        "degraded",
    }


# ---------------------------------------------------------------------------
# Documented Pydantic contract (length 12, mean 1.0)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("category", list(SEASONAL_CATEGORIES))
def test_seasonal_category_returns_length_12_mean_1(category: str) -> None:
    """G-23 contract — every seasonal asset class produces a 12-vector
    whose mean is exactly 1.0 (so DCF consumers can multiply annual
    valuation/absorption by the monthly factor directly)."""
    est = SeasonalityEstimator()
    block = est.estimate(category=category)
    assert len(block["monthly_index"]) == 12
    assert abs(sum(block["monthly_index"]) / 12.0 - 1.0) < 1e-9


def test_block_carries_documented_pydantic_keys() -> None:
    """Pydantic-shaped contract: `monthly_index` and `confidence` are
    mandatory. Phase-16 operational extensions add `verification_method`,
    `peak_month`, `trough_month`, `category`, `country_iso2`, `notes`."""
    est = SeasonalityEstimator()
    block = est.estimate(category="residential_land")
    for required_key in ("monthly_index", "confidence"):
        assert required_key in block
    for extension_key in (
        "verification_method",
        "peak_month",
        "trough_month",
        "category",
        "country_iso2",
        "notes",
    ):
        assert extension_key in block


def test_confidence_is_in_unit_interval() -> None:
    est = SeasonalityEstimator()
    for category in (*SEASONAL_CATEGORIES, _UNSEASONAL, None):
        block = est.estimate(category=category)
        assert 0.0 <= block["confidence"] <= 1.0


# ---------------------------------------------------------------------------
# Per-asset-class prior shape
# ---------------------------------------------------------------------------


def test_residential_land_peaks_mid_year() -> None:
    """Residential absorption/transaction volume is firmest mid-year and
    softer around year-end/festive periods, so the peak sits in May."""
    est = SeasonalityEstimator()
    block = est.estimate(category="residential_land")
    assert 4 <= block["peak_month"] <= 7, (
        f"residential peak expected Apr–Jul, got month {block['peak_month']}"
    )


def test_commercial_land_peaks_mid_year() -> None:
    est = SeasonalityEstimator()
    block = est.estimate(category="commercial_land")
    assert 4 <= block["peak_month"] <= 7


def test_industrial_land_is_flattest() -> None:
    """Industrial land has the gentlest seasonal swing — its peak-to-trough
    spread is the smallest of the three seasonal classes."""
    est = SeasonalityEstimator()
    idx = est.estimate(category="industrial_land")["monthly_index"]
    res = est.estimate(category="residential_land")["monthly_index"]
    assert (max(idx) - min(idx)) < (max(res) - min(res))


# ---------------------------------------------------------------------------
# Method discriminators
# ---------------------------------------------------------------------------


def test_seasonal_categories_get_category_prior() -> None:
    est = SeasonalityEstimator()
    for category in SEASONAL_CATEGORIES:
        block = est.estimate(category=category)
        assert block["verification_method"] == METHOD_CATEGORY_PRIOR


def test_unknown_category_falls_to_default_method() -> None:
    est = SeasonalityEstimator()
    block = est.estimate(category=_UNSEASONAL)
    assert block["verification_method"] == METHOD_DEFAULT
    # Uniform default → all 12 indices == 1.0.
    assert block["monthly_index"] == [1.0] * 12


def test_empty_or_none_category_falls_to_default() -> None:
    est = SeasonalityEstimator()
    for value in (None, "", "   "):
        block = est.estimate(category=value)
        assert block["verification_method"] == METHOD_DEFAULT


def test_kg_blended_method_fires_when_hints_supplied() -> None:
    """The estimator records `kg_blended` when KG hints are present.
    The v1 estimator passes through the prior unchanged but flips the
    method so telemetry can distinguish the two paths from Phase N+
    onward when the real blend lands."""
    est = SeasonalityEstimator()
    block = est.estimate(
        category="residential_land",
        kg_hints=[{"competitor_density": 0.7, "observed_peak_month": 7}],
    )
    assert block["verification_method"] == METHOD_KG_BLENDED
    # Confidence should be higher than pure category prior.
    assert block["confidence"] >= 0.80


# ---------------------------------------------------------------------------
# Per-candidate apply + telemetry (drives G-23 acceptance)
# ---------------------------------------------------------------------------


def test_apply_to_candidate_mutates_in_place() -> None:
    est = SeasonalityEstimator()
    candidate = {"candidate_id": "c1", "category": "residential_land"}
    est.apply_to_candidate(candidate)
    assert "demand_seasonality" in candidate
    assert candidate["demand_seasonality"]["verification_method"] == METHOD_CATEGORY_PRIOR


def test_apply_to_candidate_reads_optimizer_category_fallback() -> None:
    """When `category` is missing, fall back to `optimizer_category`
    (consistent with the rest of the agent's candidate shape)."""
    est = SeasonalityEstimator()
    candidate = {"candidate_id": "c1", "optimizer_category": "commercial_land"}
    est.apply_to_candidate(candidate)
    assert candidate["demand_seasonality"]["category"] == "commercial_land"
    assert candidate["demand_seasonality"]["verification_method"] == METHOD_CATEGORY_PRIOR


def test_g23_coverage_ratio_meets_80pct() -> None:
    """G-23.1 acceptance: ≥ 80% of candidates whose asset class has a
    documented demand-absorption prior carry a non-default
    `SeasonalityProfile`. The estimator's default behavior gives 100%
    coverage on those classes — the test confirms we cross the 80% bar."""
    est = SeasonalityEstimator()
    candidates = [
        {"candidate_id": f"c{i}", "category": cat}
        for i, cat in enumerate(
            ["residential_land", "commercial_land", "industrial_land",
             "residential_land", _UNSEASONAL]
        )
    ]
    est.apply_to_all(candidates)
    coverage = est.telemetry.coverage_ratio()
    assert coverage >= 0.80, f"G-23 acceptance failed: coverage={coverage:.2f}"


def test_telemetry_counts_per_method() -> None:
    est = SeasonalityEstimator()
    est.apply_to_all(
        [
            {"candidate_id": "c1", "category": "residential_land"},
            {"candidate_id": "c2", "category": "commercial_land"},
            {"candidate_id": "c3", "category": _UNSEASONAL},
        ]
    )
    telem = est.telemetry.to_dict()
    assert telem["total"] == 3
    assert telem["seasonal_total"] == 2  # residential + commercial
    assert telem["seasonal_with_profile"] == 2
    assert telem["method_counts"]["category_prior"] == 2
    assert telem["method_counts"]["default"] == 1


def test_coverage_ratio_zero_when_no_seasonal_candidates() -> None:
    """Empty seasonal cohort → `coverage_ratio == 0.0`, never raises."""
    est = SeasonalityEstimator()
    est.apply_to_all([{"candidate_id": "c1", "category": _UNSEASONAL}])
    assert est.telemetry.coverage_ratio() == 0.0


# ---------------------------------------------------------------------------
# Defensive paths
# ---------------------------------------------------------------------------


def test_disabled_estimator_returns_default_profile() -> None:
    est = SeasonalityEstimator(enabled=False)
    block = est.estimate(category="residential_land")
    assert block["verification_method"] == METHOD_DEFAULT
    assert block["monthly_index"] == [1.0] * 12


def test_apply_to_candidate_handles_non_dict() -> None:
    est = SeasonalityEstimator()
    # Non-dict candidate is returned unchanged (no crash).
    out = est.apply_to_candidate("not a dict")  # type: ignore[arg-type]
    assert out == "not a dict"
    assert est.telemetry.total == 0


def test_apply_to_all_handles_non_list() -> None:
    est = SeasonalityEstimator()
    out = est.apply_to_all("not a list")  # type: ignore[arg-type]
    assert out == "not a list"


def test_injected_priors_re_normalized_to_mean_1() -> None:
    """A bad on-disk prior (mean != 1.0) must be re-normalized so the
    documented G-23 invariant holds even if the prior file is wrong."""
    est = SeasonalityEstimator(
        category_priors={
            "residential_land": [2.0] * 12,  # mean 2.0; must rescale to 1.0
            "commercial_land": [0.5] * 12,   # mean 0.5; must rescale
            "industrial_land": [1.0] * 12,
        }
    )
    for cat in ("residential_land", "commercial_land"):
        block = est.estimate(category=cat)
        assert abs(sum(block["monthly_index"]) / 12.0 - 1.0) < 1e-9


def test_injected_zero_prior_falls_back_to_uniform() -> None:
    """A pathological all-zero prior must not divide-by-zero; the
    estimator returns the uniform default."""
    est = SeasonalityEstimator(category_priors={"residential_land": [0.0] * 12})
    block = est.estimate(category="residential_land")
    assert block["monthly_index"] == [1.0] * 12


def test_wrong_length_prior_falls_back_to_uniform() -> None:
    est = SeasonalityEstimator(category_priors={"residential_land": [1.0] * 11})
    block = est.estimate(category="residential_land")
    assert block["monthly_index"] == [1.0] * 12


def test_unknown_method_label_never_surfaces() -> None:
    """`verification_method` MUST be in the documented set on every
    return — operator-facing UI assumes this enum."""
    est = SeasonalityEstimator()
    for category in (*SEASONAL_CATEGORIES, _UNSEASONAL, None, ""):
        block = est.estimate(category=category)
        assert block["verification_method"] in ALL_SEASONALITY_METHODS


# ---------------------------------------------------------------------------
# Peak / trough month invariants
# ---------------------------------------------------------------------------


def test_peak_and_trough_are_one_indexed_in_1_through_12() -> None:
    est = SeasonalityEstimator()
    for category in SEASONAL_CATEGORIES:
        block = est.estimate(category=category)
        assert 1 <= block["peak_month"] <= 12
        assert 1 <= block["trough_month"] <= 12


def test_default_profile_peak_and_trough_are_both_january() -> None:
    """Uniform profile → argmax/argmin both return index 0 (= January)
    deterministically. Locked so UI can distinguish "real seasonality"
    from "default placeholder"."""
    est = SeasonalityEstimator()
    block = est.estimate(category=_UNSEASONAL)
    assert block["peak_month"] == 1
    assert block["trough_month"] == 1
