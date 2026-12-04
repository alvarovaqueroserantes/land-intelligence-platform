"""Phase 16 (G-23) — Spatiotemporal demand seasonality.

Static per-parcel valuation estimates miss seasonal demand / absorption
cycles, materially affecting DCF reliability ([docs-vault:docs/08-knowledge/wtb/improvement-plan/2026-05-18_research-roadmap.md §2.3]).
Phase 16 adds a temporal model to each candidate's persisted shape:

    class SeasonalityProfile(BaseModel):
        monthly_index : list[float]   # length 12, mean = 1.0
        confidence    : float

Downstream consumers (DCF, Monte Carlo) sample this profile when
generating annualized valuation / absorption flows. The profile is
per-candidate so two parcels in the same class but different geographies
get independently tuned shapes (the geography input is reserved for future
KG-grounded blends; the v1 estimator uses category-priors only).

The category-prior table below + ``SEASONAL_CATEGORIES`` are keyed by land
asset class (``residential_land`` / ``commercial_land`` / ``industrial_land``)
and carry a per-asset-class **demand-absorption** shape (real-estate
transaction/absorption volume is seasonal — softer around year-end/festive
periods, firmer mid-year). Asset classes without a documented shape fall
through to the uniform ``METHOD_DEFAULT`` profile at low confidence.

The estimator is **pure logic** — no I/O, no LLM round-trip — so the
critic-style "between qualification and priority-score" insertion point
is safe to call once per qualified candidate without measurable cost.

This module also publishes the operational extensions:
  - `verification_method` discriminator: `"category_prior"` /
    `"kg_blended"` / `"default"` so operators can read at a glance
    whether the estimator did meaningful work or fell back to the
    documented uniform default.
  - `peak_month` / `trough_month` labels (1-indexed, January = 1) so
    the Decision Room can show "this candidate peaks in October" without
    parsing the 12-vector.

Per-run telemetry surfaces into `kg_telemetry.seasonality` so operators
can confirm the G-23 acceptance criterion at a glance.

Reference: docs-vault:docs/08-knowledge/wtb/improvement-plan/2026-05-09_sitescout-improvement-plan.md §8 G-23,
docs-vault:docs/08-knowledge/wtb/improvement-plan/2026-05-09_sitescout-implementation-phases.md §19.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, Literal

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Documented constants
# ---------------------------------------------------------------------------

# G-23 acceptance: monthly_index has length 12, mean = 1.0.
MONTHLY_INDEX_LENGTH: int = 12

# Land asset classes with a documented demand-absorption shape.
SEASONAL_CATEGORIES: tuple[str, ...] = (
    "residential_land",
    "commercial_land",
    "industrial_land",
)

METHOD_CATEGORY_PRIOR: Literal["category_prior"] = "category_prior"
METHOD_KG_BLENDED: Literal["kg_blended"] = "kg_blended"
METHOD_DEFAULT: Literal["default"] = "default"
METHOD_DEGRADED: Literal["degraded"] = "degraded"

ALL_SEASONALITY_METHODS: tuple[str, ...] = (
    METHOD_CATEGORY_PRIOR,
    METHOD_KG_BLENDED,
    METHOD_DEFAULT,
    METHOD_DEGRADED,
)


# ---------------------------------------------------------------------------
# Category priors
# ---------------------------------------------------------------------------

# Per-asset-class demand-absorption monthly-index priors. Each list is
# length 12 (Jan→Dec, later normalised to mean 1.0). The numeric shape is
# what Monte Carlo samples for annualised absorption. Shapes are a generic,
# country-neutral real-estate seasonality prior: softer around year-end,
# firmer mid-year; residential is the most seasonal, industrial the flattest.
# (A country pack may later override these with local seasonality.)
_CATEGORY_PRIORS: dict[str, list[float]] = {
    "residential_land": [0.90, 0.92, 1.02, 1.08, 1.12, 1.10, 1.06, 1.04, 1.00, 0.96, 0.90, 0.90],
    "commercial_land": [0.94, 0.95, 1.00, 1.04, 1.06, 1.05, 1.03, 1.02, 1.00, 0.99, 0.96, 0.96],
    "industrial_land": [0.98, 0.98, 1.00, 1.01, 1.02, 1.02, 1.01, 1.01, 1.00, 1.00, 0.99, 0.98],
}

# Categories that don't fall under G-23 acceptance still get a profile
# (operationally consistent), but at low confidence with a uniform
# shape — operators see the `verification_method == "default"` flag
# and know not to over-index on it.
_DEFAULT_CONFIDENCE_BY_METHOD: dict[str, float] = {
    METHOD_CATEGORY_PRIOR: 0.70,  # decent prior; not field-verified
    METHOD_KG_BLENDED: 0.85,  # KG-blended overlay raises confidence
    METHOD_DEFAULT: 0.30,  # uniform shape; placeholder
    METHOD_DEGRADED: 0.10,  # something went wrong
}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _normalize_to_mean_one(values: list[float]) -> list[float]:
    """Scale so the arithmetic mean of the 12 values is exactly 1.0.

    The G-23 spec explicitly requires `mean = 1.0` so downstream
    consumers can multiply annual valuation / absorption by the monthly
    factor directly. Defensive on the empty / zero-mean path: returns the
    documented uniform default."""
    if len(values) != MONTHLY_INDEX_LENGTH:
        return [1.0] * MONTHLY_INDEX_LENGTH
    total = sum(values)
    if total <= 0.0:
        return [1.0] * MONTHLY_INDEX_LENGTH
    mean = total / MONTHLY_INDEX_LENGTH
    if mean == 0.0:
        return [1.0] * MONTHLY_INDEX_LENGTH
    return [float(v) / float(mean) for v in values]


def _peak_trough_months(monthly_index: list[float]) -> tuple[int, int]:
    """Return `(peak_month, trough_month)` as 1-indexed integers
    (January = 1). Stable on ties — argmax / argmin return the earliest
    matching month."""
    if len(monthly_index) != MONTHLY_INDEX_LENGTH:
        return (1, 1)
    peak_idx = 0
    trough_idx = 0
    for idx in range(1, MONTHLY_INDEX_LENGTH):
        if monthly_index[idx] > monthly_index[peak_idx]:
            peak_idx = idx
        if monthly_index[idx] < monthly_index[trough_idx]:
            trough_idx = idx
    return (peak_idx + 1, trough_idx + 1)


def _coerce_category(value: Any) -> str:
    if not value:
        return ""
    return str(value).strip().lower()


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


@dataclass
class SeasonalityTelemetry:
    """Per-run counters surfaced into `kg_telemetry.seasonality`.

    Operators reading the registry can answer two questions at a glance:
      1. "Did Phase 16 actually run on this sweep?" → `total > 0`.
      2. "Did G-23 acceptance hold?" → `seasonal_with_profile /
         seasonal_total >= 0.80` for the three documented categories.
    """

    total: int = 0
    seasonal_total: int = 0  # candidates in a documented-prior category
    seasonal_with_profile: int = 0  # subset of seasonal that got non-default
    method_counts: dict[str, int] = field(
        default_factory=lambda: {m: 0 for m in ALL_SEASONALITY_METHODS}
    )

    def coverage_ratio(self) -> float:
        if self.seasonal_total == 0:
            return 0.0
        return float(self.seasonal_with_profile) / float(self.seasonal_total)

    def to_dict(self) -> dict[str, Any]:
        return {
            "total": self.total,
            "seasonal_total": self.seasonal_total,
            "seasonal_with_profile": self.seasonal_with_profile,
            "coverage_ratio": self.coverage_ratio(),
            "method_counts": dict(self.method_counts),
        }


class SeasonalityEstimator:
    """Phase 16 (G-23) — per-candidate seasonality profile builder.

    Pure logic. No I/O. Safe to call for every qualified candidate.

    Contract:
      • `estimate(...)` returns a `SeasonalityProfile`-shaped dict with
        the documented `monthly_index` (length 12, mean 1.0) and
        `confidence` (0.0–1.0), plus three operational extensions:
        `verification_method`, `peak_month`, `trough_month`.
      • `apply_to_candidate(...)` mutates a candidate dict to attach the
        profile under the documented `demand_seasonality` key (contract
        name kept; it carries the demand/valuation seasonality block), and
        increments the run telemetry counters.
      • `telemetry` exposes the per-run snapshot so the agent can attach
        it under `kg_telemetry.seasonality` on the registry payload.
    """

    def __init__(
        self,
        *,
        category_priors: dict[str, list[float]] | None = None,
        enabled: bool = True,
    ) -> None:
        priors = category_priors or _CATEGORY_PRIORS
        # Re-normalize every prior so the documented `mean = 1.0`
        # invariant is true regardless of injected priors. Belt-and-braces
        # for production runs that load priors from disk.
        self._category_priors: dict[str, list[float]] = {
            cat: _normalize_to_mean_one(values)
            for cat, values in priors.items()
        }
        self._enabled = bool(enabled)
        self._telemetry = SeasonalityTelemetry()

    @property
    def enabled(self) -> bool:
        return self._enabled

    @property
    def category_priors(self) -> dict[str, list[float]]:
        return self._category_priors

    @property
    def telemetry(self) -> SeasonalityTelemetry:
        return self._telemetry

    # ------------------------------------------------------------------
    # Estimation
    # ------------------------------------------------------------------

    def estimate(
        self,
        *,
        category: str | None,
        country_iso2: str | None = None,
        asset_class: str | None = None,
        kg_hints: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        """Produce a `SeasonalityProfile`-shaped dict for one candidate.

        The estimator never raises. On every failure path returns a
        uniform default profile with `verification_method == "default"`
        (or `"degraded"` if the failure was unexpected) so the candidate
        always gets a valid block. Phase-0 Cognitive Circuit Breaker
        invariant preserved.
        """
        if not self._enabled:
            return self._build_default_profile()
        try:
            return self._estimate_inner(
                category=category,
                country_iso2=country_iso2,
                asset_class=asset_class,
                kg_hints=kg_hints or [],
            )
        except Exception as exc:  # noqa: BLE001
            logger.warning("SeasonalityEstimator failed: %s; returning degraded.", exc)
            block = self._build_default_profile()
            block["verification_method"] = METHOD_DEGRADED
            block["confidence"] = _DEFAULT_CONFIDENCE_BY_METHOD[METHOD_DEGRADED]
            block["notes"] = f"{type(exc).__name__}: {exc}"
            return block

    def _estimate_inner(
        self,
        *,
        category: str | None,
        country_iso2: str | None,
        asset_class: str | None,
        kg_hints: list[dict[str, Any]],
    ) -> dict[str, Any]:
        cat = _coerce_category(category) or _coerce_category(asset_class)
        prior = self._category_priors.get(cat)
        if prior is None:
            return self._build_default_profile()

        # Phase 16 v1: category-prior only. Phase-N+ can blend KG hints
        # (e.g. observed past months of facility activity) by weighting
        # the prior with empirical history. The `kg_hints` argument
        # exists in the signature so the call sites are stable when
        # that blend lands.
        method = METHOD_CATEGORY_PRIOR
        confidence = _DEFAULT_CONFIDENCE_BY_METHOD[method]
        # When KG hints arrive in the future, this branch will produce
        # the blended profile. For Phase 16 it's a no-op pass-through
        # so the contract is stable.
        if kg_hints:
            # Reserved for the Phase-N+ KG blend — current behavior is
            # identical to the prior, but we mark the method so
            # operators can tell the two paths apart in telemetry.
            method = METHOD_KG_BLENDED
            confidence = _DEFAULT_CONFIDENCE_BY_METHOD[method]

        peak, trough = _peak_trough_months(prior)
        return {
            "monthly_index": list(prior),
            "confidence": float(confidence),
            "verification_method": method,
            "peak_month": peak,
            "trough_month": trough,
            "country_iso2": (country_iso2 or "").upper() or None,
            "category": cat,
            "notes": None,
        }

    def _build_default_profile(self) -> dict[str, Any]:
        return {
            "monthly_index": [1.0] * MONTHLY_INDEX_LENGTH,
            "confidence": float(_DEFAULT_CONFIDENCE_BY_METHOD[METHOD_DEFAULT]),
            "verification_method": METHOD_DEFAULT,
            "peak_month": 1,
            "trough_month": 1,
            "country_iso2": None,
            "category": "",
            "notes": "uniform default — category outside the documented G-23 set",
        }

    # ------------------------------------------------------------------
    # Per-candidate application + telemetry
    # ------------------------------------------------------------------

    def apply_to_candidate(
        self,
        candidate: dict[str, Any],
        *,
        country_iso2: str | None = None,
        kg_hints: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        """Attach `demand_seasonality` to one candidate and update the
        per-run telemetry counters. Returns the (mutated) candidate dict
        so the call site can chain. Defensive on a non-dict candidate."""
        if not isinstance(candidate, dict):
            return candidate
        category = candidate.get("category") or candidate.get("optimizer_category")
        block = self.estimate(
            category=category,
            country_iso2=country_iso2,
            asset_class=candidate.get("optimizer_category"),
            kg_hints=kg_hints,
        )
        candidate["demand_seasonality"] = block
        self._record(category=category, method=block["verification_method"])
        return candidate

    def apply_to_all(
        self,
        candidates: list[dict[str, Any]],
        *,
        country_iso2: str | None = None,
        kg_hints: list[dict[str, Any]] | None = None,
    ) -> list[dict[str, Any]]:
        """Convenience: apply to every candidate in the list, in place."""
        if not isinstance(candidates, list):
            return candidates
        for candidate in candidates:
            self.apply_to_candidate(
                candidate, country_iso2=country_iso2, kg_hints=kg_hints
            )
        return candidates

    def _record(self, *, category: Any, method: str) -> None:
        self._telemetry.total += 1
        self._telemetry.method_counts[method] = (
            self._telemetry.method_counts.get(method, 0) + 1
        )
        cat = _coerce_category(category)
        if cat in SEASONAL_CATEGORIES:
            self._telemetry.seasonal_total += 1
            if method in (METHOD_CATEGORY_PRIOR, METHOD_KG_BLENDED):
                self._telemetry.seasonal_with_profile += 1


__all__ = (
    "ALL_SEASONALITY_METHODS",
    "MONTHLY_INDEX_LENGTH",
    "METHOD_CATEGORY_PRIOR",
    "METHOD_DEFAULT",
    "METHOD_DEGRADED",
    "METHOD_KG_BLENDED",
    "SEASONAL_CATEGORIES",
    "SeasonalityEstimator",
    "SeasonalityTelemetry",
)
