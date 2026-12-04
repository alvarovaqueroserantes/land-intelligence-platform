"""Server-side valuation delta for a change-set diff row.

**Platform invariant — "no AI calculates money".** The value shown in the diff
card is computed here by the deterministic :class:`LandValuationSpecialist`
(``estimate_land_value``), run on the *before* image and the *after* image of a
candidate / KG entity. LLMs never produce these numbers, and the frontend only
renders them (no TS valuation mirror). A failure to value degrades to ``None``
rather than blocking the diff.
"""
from __future__ import annotations

import logging
from typing import Any

logger = logging.getLogger(__name__)

# Entities that carry land economics worth a valuation delta.
_VALUABLE = {"kg_entity", "candidate"}
_DEFAULT_ASSET_CLASS = "industrial_land"


def _asset_class(before: dict[str, Any] | None, after: dict[str, Any] | None) -> str:
    for source in (after, before):
        if not source:
            continue
        for key in ("asset_class", "optimizer_category", "category"):
            value = str(source.get(key) or "").strip().lower()
            if value:
                return value
    return _DEFAULT_ASSET_CLASS


def _estimate(specialist: Any, candidate: dict[str, Any] | None) -> tuple[float | None, float | None]:
    """Return ``(gdv, investment_score)`` from a deterministic valuation, or
    ``(None, None)`` when there is nothing to value / it raises."""
    if not candidate:
        return None, None
    try:
        verdict = specialist.estimate_land_value(candidate)
    except Exception:  # noqa: BLE001 — valuation never blocks a diff
        logger.debug("valuation delta skipped for %s", candidate.get("entity_id"), exc_info=True)
        return None, None
    gdv = verdict.estimated_gdv
    score = None
    try:
        score = verdict.inputs.get("investment_score")
    except AttributeError:  # pragma: no cover — verdict always has inputs
        score = None
    return (float(gdv) if gdv is not None else None,
            float(score) if score is not None else None)


def compute_valuation_delta(
    entity: str,
    before: dict[str, Any] | None,
    after: dict[str, Any] | None,
) -> dict[str, Any] | None:
    """``{gdvBefore, gdvAfter, investmentScoreBefore, investmentScoreAfter}`` or
    ``None`` when the entity kind carries no land economics."""
    if entity not in _VALUABLE:
        return None
    try:
        from src.agentic_layer.specialists.land_valuation_specialist import (
            LandValuationSpecialist,
        )

        specialist = LandValuationSpecialist(_asset_class(before, after))
    except Exception:  # noqa: BLE001 — specialist construction never blocks a diff
        logger.debug("valuation specialist unavailable", exc_info=True)
        return None
    gdv_before, score_before = _estimate(specialist, before)
    gdv_after, score_after = _estimate(specialist, after)
    if all(v is None for v in (gdv_before, gdv_after, score_before, score_after)):
        return None
    return {
        "gdvBefore": gdv_before,
        "gdvAfter": gdv_after,
        "investmentScoreBefore": score_before,
        "investmentScoreAfter": score_after,
    }


__all__ = ["compute_valuation_delta"]
