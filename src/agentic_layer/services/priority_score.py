"""PriorityScoreComposer — Phase 3 (G-05) deterministic ranking.

Computes a `priority_score` for every staged candidate as a documented,
operator-defensible weighted sum of the qualification, geocode, provenance,
spatial, and dedup signals. The persisted `priority_components` dict
reproduces the score exactly — no hidden state.

Reference: docs-vault:docs/08-knowledge/wtb/improvement-plan/2026-05-09_sitescout-improvement-plan.md §8 G-05.

The component/parameter names `land_relevance_score` (the investment_score
in [0,1]), `gdv_calibration_prior`, `estimated_gdv` (the GDV/valuation
scalar) and the `asset_role` arguments (the development posture
greenfield/brownfield) are the stable cross-module scoring contract consumed
by the registry, the frontend, and `test_priority_score.py`. They carry land
valuation semantics; nothing legacy-domain vocabulary leaks into operator-facing
output.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class PriorityWeights:
    """Default weights for the deterministic priority score.

    Each weight names the component it multiplies. The constants are public
    so they can be inspected by tests and overridden per run via
    `providerOverrides` (Phase 12 / G-20 will wire the override path).

    Sum of positive weights = 1.0; penalty weights are independent.
    """

    land_relevance_score: float = 0.20  # documented qualification field
    confidence_score: float = 0.15  # LLM-emitted, treated as one input
    geocode_confidence: float = 0.15  # G-01 / G-02
    provenance_strength: float = 0.20  # G-07
    asset_role_match: float = 0.10  # 1.0 if matched_target.asset_role aligns
    proximity_score: float = 0.15  # 1 / (1 + km_to_anchor); spatial bias
    gdv_calibration_prior: float = 0.05  # bayesian shrinkage
    # Penalties
    dedup_penalty: float = 0.20  # subtracted when this row is a duplicate
    qualification_warning_penalty: float = 0.10  # subtracted per warning (Phase 6)


DEFAULT_WEIGHTS = PriorityWeights()

# Valuation calibration prior — for now a simple distance-from-canonical
# benchmark on the candidate's GDV estimate. (The component field NAME below
# keeps the stable `gdv_calibration_prior` spelling — it is the
# cross-module scoring-component contract consumed by the registry + frontend.)
# Active learning will replace this with field-feedback-derived priors per
# (geography, asset class).
#
# When the AI qualifier could not extract a citable valuation
# (`valuation_tier = "no_info_extracted"`), the priority score must not
# penalize the candidate for missing data.
#
# 0.5 is true neutral — "missing info is neither bonus nor penalty"; the other
# six scoring components (confidence, evidence_strength, geocode, proximity,
# asset_role/posture, dedup) carry the real signal. A 1.0 value here would
# saturate every priority_score and destroy differentiation.
NEUTRAL_GDV_PRIOR = 0.5
# GDV band (in the valuation scalar's units) used for the calibration prior.
GDV_PRIOR_LOW_BAND = 5.0  # low end of the documented valuation band
GDV_PRIOR_HIGH_BAND = 5000.0  # high end of the documented valuation band


def _proximity_score(distance_km: float | None) -> float:
    """Spatial bias: 1 / (1 + km_to_anchor)."""
    if distance_km is None:
        return 0.0
    try:
        d = max(0.0, float(distance_km))
    except (TypeError, ValueError):
        return 0.0
    return round(1.0 / (1.0 + d), 4)


def _asset_role_match(candidate_role: str, target_role: str) -> float:
    """1.0 when candidate_role matches the matched_target's asset_role; 0.0 else.

    Both sides are normalized via lower-casing + strip. Empty strings on either
    side resolve to 0.0 — we never reward "unknown" alignment.
    """
    a = (candidate_role or "").strip().lower()
    b = (target_role or "").strip().lower()
    if not a or not b:
        return 0.0
    return 1.0 if a == b else 0.0


def _gdv_calibration_prior(estimated_gdv: float | None) -> float:
    """Bayesian-shrinkage prior centered on the documented GDV valuation band.

    Inside the band → 1.0; outside → falls off log-linearly. Active learning
    will replace with field-derived posteriors. Returns a value in [0.0, 1.0].
    """
    if estimated_gdv is None:
        return NEUTRAL_GDV_PRIOR
    try:
        t = float(estimated_gdv)
    except (TypeError, ValueError):
        return NEUTRAL_GDV_PRIOR
    if t <= 0.0:
        return 0.0
    if GDV_PRIOR_LOW_BAND <= t <= GDV_PRIOR_HIGH_BAND:
        return 1.0
    # Distance in log10 space outside the band.
    log_t = math.log10(t)
    log_low = math.log10(GDV_PRIOR_LOW_BAND)
    log_high = math.log10(GDV_PRIOR_HIGH_BAND)
    if t < GDV_PRIOR_LOW_BAND:
        delta = max(0.0, log_low - log_t)
    else:
        delta = max(0.0, log_t - log_high)
    decayed = max(0.0, 1.0 - 0.5 * delta)
    return round(decayed, 4)


def compute_priority_score(
    *,
    land_relevance_score: float,
    confidence_score: float,
    geocode_confidence: float,
    provenance_strength: float,
    candidate_asset_role: str,
    target_asset_role: str,
    distance_km: float | None,
    estimated_gdv: float | None,
    is_duplicate: bool = False,
    qualification_warning_count: int = 0,
    weights: PriorityWeights = DEFAULT_WEIGHTS,
) -> tuple[float, dict[str, float]]:
    """Return `(score, components)` so the persisted dict can reproduce the score exactly.

    The score is clamped to `[0.0, 1.0]` so downstream sorting is monotonic
    and operator UIs never need to handle negative or out-of-range values.
    """

    components: dict[str, float] = {
        "land_relevance_score": float(land_relevance_score),
        "confidence_score": float(confidence_score),
        "geocode_confidence": float(geocode_confidence),
        "provenance_strength": float(provenance_strength),
        "asset_role_match": _asset_role_match(candidate_asset_role, target_asset_role),
        "proximity_score": _proximity_score(distance_km),
        "gdv_calibration_prior": _gdv_calibration_prior(estimated_gdv),
        "dedup_penalty": 1.0 if is_duplicate else 0.0,
        "qualification_warning_penalty": float(max(0, qualification_warning_count)),
    }

    positive = (
        weights.land_relevance_score * components["land_relevance_score"]
        + weights.confidence_score * components["confidence_score"]
        + weights.geocode_confidence * components["geocode_confidence"]
        + weights.provenance_strength * components["provenance_strength"]
        + weights.asset_role_match * components["asset_role_match"]
        + weights.proximity_score * components["proximity_score"]
        + weights.gdv_calibration_prior * components["gdv_calibration_prior"]
    )
    penalty = (
        weights.dedup_penalty * components["dedup_penalty"]
        + weights.qualification_warning_penalty
        * components["qualification_warning_penalty"]
    )
    raw = positive - penalty
    clamped = max(0.0, min(1.0, raw))
    components["_score_raw"] = round(raw, 4)
    components["_score_clamped"] = round(clamped, 4)
    return round(clamped, 4), {k: round(v, 4) for k, v in components.items()}


def reproduce_priority_score(
    components: dict[str, float],
    weights: PriorityWeights = DEFAULT_WEIGHTS,
) -> float:
    """Re-compute the score from a persisted components dict.

    Used by the test suite to lock the "no hidden state" invariant — the
    sorted Decision Room order MUST be reproducible from the registry alone.
    """
    positive = (
        weights.land_relevance_score * components.get("land_relevance_score", 0.0)
        + weights.confidence_score * components.get("confidence_score", 0.0)
        + weights.geocode_confidence * components.get("geocode_confidence", 0.0)
        + weights.provenance_strength * components.get("provenance_strength", 0.0)
        + weights.asset_role_match * components.get("asset_role_match", 0.0)
        + weights.proximity_score * components.get("proximity_score", 0.0)
        + weights.gdv_calibration_prior * components.get("gdv_calibration_prior", 0.0)
    )
    penalty = (
        weights.dedup_penalty * components.get("dedup_penalty", 0.0)
        + weights.qualification_warning_penalty
        * components.get("qualification_warning_penalty", 0.0)
    )
    raw = positive - penalty
    return round(max(0.0, min(1.0, raw)), 4)


def _haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Great-circle distance in km. Pure-python — no numpy dep."""
    r_km = 6371.0088
    phi1 = math.radians(lat1)
    phi2 = math.radians(lat2)
    delta_phi = math.radians(lat2 - lat1)
    delta_lambda = math.radians(lon2 - lon1)
    a = (
        math.sin(delta_phi / 2) ** 2
        + math.cos(phi1) * math.cos(phi2) * math.sin(delta_lambda / 2) ** 2
    )
    c = 2 * math.atan2(math.sqrt(a), math.sqrt(1 - a))
    return r_km * c


def haversine_km(
    *, anchor_lat: float, anchor_lon: float, lat: float, lon: float
) -> float:
    """Public wrapper used by the agent and by tests."""
    return _haversine_km(anchor_lat, anchor_lon, lat, lon)
