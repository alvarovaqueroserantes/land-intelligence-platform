"""ConstitutionalCritic — Phase 6 (G-10) Critique-and-Revise loop.

After the `BatchLLMQualifier` produces structured output, the critic runs four
hard rules against `(qualified, listing, provenance_bundle, location_identity)`
and either:

  • Lets the qualification through unchanged (no warnings).
  • Tags one or more `qualification_warning` strings and downgrades
    `confidence_score` accordingly.

Phase 6 takes the cheaper path: detect violation → tag + downgrade. The
optional LLM-revision round documented in the reference plan is queued as a
Phase-6b enhancement; the contract slot exists but is not enabled by default.

Hard rules (verbatim from reference §8 G-10):
  1. Every non-trivial claim in `reasoning` must cite at least one item from
     the candidate's `provenance_bundle`.
  2. `confidence_score` cannot exceed `geocode_confidence × evidence_strength`.
  3. `treatability=easy` (high development feasibility) requires at least one
     asset-class-specific evidence item.
  4. The valuation estimate (`estimated_gdv`, carrying GDV) must
     lie within ±2σ of the canonical valuation prior band, or be tagged
     `qualification_warning: "gdv_off_prior"`.

NOTE: the warning-label strings (e.g. `gdv_off_prior`) and the
`estimated_gdv` field name are kept as the stable cross-module
contract rendered by the Decision Room. In the land domain the scalar carries a
gross development value (GDV); TODO(land) deep-rename once the DTO migrates.

Reference: docs-vault:docs/08-knowledge/wtb/improvement-plan/2026-05-09_sitescout-improvement-plan.md §8 G-10.
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Any

# ---------------------------------------------------------------------------
# Documented warning labels (stable strings the Decision Room renders)
# ---------------------------------------------------------------------------

WARNING_NO_EVIDENCE = "no_evidence_for_non_trivial_claims"
WARNING_CONFIDENCE_OVER_ENVELOPE = "confidence_exceeds_evidence_envelope"
WARNING_EASY_NEEDS_CATEGORY_EVIDENCE = "easy_treatability_needs_category_evidence"
WARNING_GDV_OFF_PRIOR = "gdv_off_prior"

ALL_WARNINGS: tuple[str, ...] = (
    WARNING_NO_EVIDENCE,
    WARNING_CONFIDENCE_OVER_ENVELOPE,
    WARNING_EASY_NEEDS_CATEGORY_EVIDENCE,
    WARNING_GDV_OFF_PRIOR,
)

# Valuation (GDV) band shared with priority_score so the prior is consistent
# across the agent. Active learning will replace these with field-feedback
# posteriors per (geography, asset class).
GDV_PRIOR_LOW = 5.0  # low end of the GDV valuation band
GDV_PRIOR_HIGH = 5000.0  # high end of the GDV valuation band
GDV_PRIOR_LOG_SIGMA = 0.6  # log10 σ; ±2σ → ±1.2 decades around band

# Confidence downgrade factor applied per warning emitted.
CONFIDENCE_DOWNGRADE_PER_WARNING = 0.20

# Heuristic: claim tokens that, when present in `reasoning`, mark the
# statement as "non-trivial" and therefore require evidence backing.
_NON_TRIVIAL_CLAIM_TOKENS = (
    "sqm",
    "sq m",
    "square met",
    "acre",
    "hectare",
    "price per",
    "per sqm",
    "gdv",
    "valuation",
    "far",
    "plot ratio",
    "zoning",
    "rezoning",
    "capacity",
    "annual",
    "per year",
    "incentive",
    "subsidy",
    "permit",
    "license",
    "license number",
    "established",
    "founded",
    "owns",
    "operated by",
)

_NUMERIC_RE = re.compile(r"\b\d+(?:[.,]\d+)?\b")


# ---------------------------------------------------------------------------
# Result dataclass
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CritiqueResult:
    """Outcome of one critique pass.

    Attributes:
      passed_clean    — True iff no warnings fired.
      warnings        — list of warning labels (subset of `ALL_WARNINGS`).
      revised_fields  — dict of field-name → new-value updates the agent
                        applies to the QualifiedDiscoveryCandidate (e.g.
                        `{"confidence_score": 0.42}`). Empty if no revision.
      was_revised     — True iff `revised_fields` is non-empty.
      reasoning_note  — short string the agent can append to the qualified
                        candidate's `reasoning` field describing what changed.
    """

    passed_clean: bool
    warnings: list[str]
    revised_fields: dict[str, Any]
    was_revised: bool
    reasoning_note: str
    # P5 — strict mode flag. When True the caller MUST drop this
    # candidate; the soft revisions in ``revised_fields`` are not enough.
    hard_rejected: bool = False
    rejection_reason: str = ""


# ---------------------------------------------------------------------------
# Pure-function rule implementations (testable in isolation)
# ---------------------------------------------------------------------------


def reasoning_makes_non_trivial_claims(reasoning: str) -> bool:
    """A best-effort detector: does `reasoning` make claims that need evidence?

    Heuristic: contains any `_NON_TRIVIAL_CLAIM_TOKENS` token OR contains a
    numeric value. Returns False for short generic reasonings like
    "Likely qualified candidate" — those don't need evidence to be safe.
    """
    if not reasoning:
        return False
    text = reasoning.lower()
    if any(token in text for token in _NON_TRIVIAL_CLAIM_TOKENS):
        return True
    return bool(_NUMERIC_RE.search(text))


def evidence_strength_from_bundle(provenance_bundle: dict[str, Any] | None) -> float:
    """Pull `provenance_strength` from a Phase-3 bundle. Defaults to 0 if absent."""
    if not isinstance(provenance_bundle, dict):
        return 0.0
    try:
        return float(provenance_bundle.get("provenance_strength") or 0.0)
    except (TypeError, ValueError):
        return 0.0


def evidence_count(provenance_bundle: dict[str, Any] | None) -> int:
    if not isinstance(provenance_bundle, dict):
        return 0
    return len(provenance_bundle.get("evidence_items") or [])


def has_category_specific_evidence(
    *,
    provenance_bundle: dict[str, Any] | None,
    asset_class: str,
) -> bool:
    """True if at least one evidence item's query/snippet mentions the asset class.

    Heuristic match — active learning will replace with a learned
    classifier per `(geography, asset class)`.
    """
    if not isinstance(provenance_bundle, dict):
        return False
    cleaned = (asset_class or "").strip().lower()
    if not cleaned:
        return False
    tokens = {cleaned, cleaned.replace("_", " ")}
    if cleaned == "industrial_land":
        tokens.update({"industrial land", "logistics", "warehouse", "factory plot", "industrial estate"})
    elif cleaned == "residential_land":
        tokens.update({"residential land", "housing plot", "development land", "subdivision"})
    elif cleaned == "commercial_land":
        tokens.update({"commercial land", "retail site", "office land", "shoplot"})
    elif cleaned == "agricultural_land":
        tokens.update({"agricultural land", "farmland", "plantation land", "orchard"})
    elif cleaned == "mixed_development_land":
        tokens.update({"mixed use", "integrated development", "township"})
    elif cleaned == "transit_oriented_land":
        tokens.update({"transit", "mrt station", "tod", "interchange"})
    for item in provenance_bundle.get("evidence_items") or []:
        if not isinstance(item, dict):
            continue
        haystack = " ".join(
            (
                str(item.get("query") or ""),
                str(item.get("snippet") or ""),
                str(item.get("url") or ""),
            )
        ).lower()
        if any(token in haystack for token in tokens):
            return True
    return False


def gdv_within_prior(estimated_gdv: float | None) -> bool:
    """±2σ band around the canonical GDV valuation log-window (5 – 5000).

    Outside this band → `gdv_off_prior` warning (stable label). Active
    learning replaces with field-feedback posteriors per `(geography, asset class)`.
    """
    if estimated_gdv is None:
        return True  # No estimate is not a violation; the prior is silent.
    try:
        t = float(estimated_gdv)
    except (TypeError, ValueError):
        return True
    if t <= 0.0:
        return False
    log_t = math.log10(t)
    log_low = math.log10(GDV_PRIOR_LOW) - 2 * GDV_PRIOR_LOG_SIGMA
    log_high = math.log10(GDV_PRIOR_HIGH) + 2 * GDV_PRIOR_LOG_SIGMA
    return log_low <= log_t <= log_high


def confidence_envelope(*, geocode_confidence: float, evidence_strength: float) -> float:
    """The maximum justifiable confidence given this row's evidence + geometry."""
    g = max(0.0, min(1.0, float(geocode_confidence)))
    e = max(0.0, min(1.0, float(evidence_strength)))
    return round(g * e, 4)


# ---------------------------------------------------------------------------
# ConstitutionalCritic
# ---------------------------------------------------------------------------


class ConstitutionalCritic:
    """Phase-6 Critique-and-Revise pass. Pure logic — no LLM, no I/O.

    The critic is stateless; one instance can serve every candidate in a
    sweep. Phase 8 (active learning) will pass per-(geography, category)
    posteriors via constructor kwargs.
    """

    def __init__(
        self,
        *,
        confidence_downgrade_per_warning: float = CONFIDENCE_DOWNGRADE_PER_WARNING,
        strict_mode: bool | None = None,
    ) -> None:
        self._downgrade = float(confidence_downgrade_per_warning)
        # P5 — strict mode promotes WARNING_NO_EVIDENCE from a confidence
        # downgrade to a hard reject. Default behaviour reads
        # ``REOS_CONSTITUTIONAL_STRICT`` from the environment; callers may
        # override explicitly via the kwarg (used in tests).
        if strict_mode is None:
            import os
            raw = os.getenv("REOS_CONSTITUTIONAL_STRICT", "0").strip().lower()
            strict_mode = raw in {"1", "true", "yes", "on", "enabled"}
        self._strict_mode = bool(strict_mode)

    @property
    def strict_mode(self) -> bool:
        return self._strict_mode

    def critique(
        self,
        *,
        qualified: Any,
        asset_class: str,
        provenance_bundle: dict[str, Any] | None,
        geocode_confidence: float,
        evidence_strength: float | None = None,
    ) -> CritiqueResult:
        """Apply the four hard rules. Returns a `CritiqueResult` describing the
        verdict and any field revisions to apply.

        Phase 17.3 — `evidence_strength` is now an *explicit* input. When
        the caller passes a value, the critic uses it directly; otherwise
        it falls back to reading `provenance_strength` from the bundle.
        The plumbed value should come from
        `candidate_qualifier.compute_evidence_strength(...)`, which is
        independent of the candidate's own confidence_score (the previous
        bundle-only path created a circular cap that fired on 100% of
        candidates in run 20260511T133008Z).
        """
        warnings: list[str] = []

        reasoning_text = str(getattr(qualified, "reasoning", "") or "")
        confidence = float(getattr(qualified, "confidence_score", 0.0))
        treatability = str(getattr(qualified, "treatability", "") or "").strip().lower()
        gdv = getattr(qualified, "estimated_gdv", None)
        ev_count = evidence_count(provenance_bundle)
        if evidence_strength is None:
            strength = evidence_strength_from_bundle(provenance_bundle)
        else:
            strength = max(0.0, min(1.0, float(evidence_strength)))

        # Rule 1 — non-trivial reasoning without evidence backing.
        if reasoning_makes_non_trivial_claims(reasoning_text) and ev_count == 0:
            warnings.append(WARNING_NO_EVIDENCE)

        # Rule 2 — confidence beyond the evidence × geometry envelope.
        envelope = confidence_envelope(
            geocode_confidence=geocode_confidence, evidence_strength=strength
        )
        # We only fire this rule when there IS some evidence — when the
        # bundle is empty Rule 1 already captures the situation.
        if (strength > 0.0 or geocode_confidence > 0.0) and confidence > envelope + 1e-3:
            warnings.append(WARNING_CONFIDENCE_OVER_ENVELOPE)

        # Rule 3 — easy treatability claim must have category-specific backing.
        if treatability == "easy" and not has_category_specific_evidence(
            provenance_bundle=provenance_bundle,
            asset_class=asset_class,
        ):
            warnings.append(WARNING_EASY_NEEDS_CATEGORY_EVIDENCE)

        # Rule 4 — gdv outside the canonical prior band.
        if not gdv_within_prior(gdv):
            warnings.append(WARNING_GDV_OFF_PRIOR)

        revised_fields: dict[str, Any] = {}
        reasoning_note = ""
        if warnings:
            # Apply confidence downgrades:
            #   • Rule 2 violation → cap at the envelope (hard ceiling).
            #   • Other rules → subtract `_downgrade` per remaining warning.
            new_confidence = confidence
            non_envelope_warnings = [
                w for w in warnings if w != WARNING_CONFIDENCE_OVER_ENVELOPE
            ]
            if WARNING_CONFIDENCE_OVER_ENVELOPE in warnings:
                new_confidence = min(new_confidence, envelope)
            if non_envelope_warnings:
                new_confidence = max(0.0, new_confidence - self._downgrade * len(non_envelope_warnings))
            new_confidence = round(max(0.0, min(1.0, new_confidence)), 4)
            if abs(new_confidence - confidence) > 1e-3:
                revised_fields["confidence_score"] = new_confidence
                reasoning_note = (
                    f"[Constitutional critique] Downgraded confidence "
                    f"{confidence:.2f} → {new_confidence:.2f}; warnings: {', '.join(warnings)}."
                )

        # P5 — strict mode: WARNING_NO_EVIDENCE becomes a hard reject so
        # the audit-readiness gate fails closed on uncited Tier-1 claims
        # instead of silently downgrading confidence and shipping the
        # candidate.
        hard_rejected = False
        rejection_reason = ""
        if self._strict_mode and WARNING_NO_EVIDENCE in warnings:
            hard_rejected = True
            rejection_reason = (
                "constitutional_critic_strict: candidate makes non-trivial "
                "reasoning claims with zero evidence backing "
                "(WARNING_NO_EVIDENCE). Strict mode rejects rather than "
                "downgrading confidence."
            )

        return CritiqueResult(
            passed_clean=not warnings,
            warnings=warnings,
            revised_fields=revised_fields,
            was_revised=bool(revised_fields),
            reasoning_note=reasoning_note,
            hard_rejected=hard_rejected,
            rejection_reason=rejection_reason,
        )
