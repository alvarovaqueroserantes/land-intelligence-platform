"""Specialist-agent base class + valuation verdict types.

The contract every specialist follows is `estimate_land_value(candidate, *,
evidence_items, llm_verdict) -> LandValuationVerdict`. The verdict carries the
estimated gross development value (GDV), the resolution tier, a confidence
band, and a citation — enough to reproduce the number from cold (no hidden
state).

``estimated_gdv`` is the single serialized valuation scalar (gross development
value, local currency) — the same key used across the KG store, run artifacts,
and cockpit payloads.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

from src.agentic_layer.config.keyword_corpus import load_corpus
from src.config.logger import get_logger

logger = get_logger("SpecialistAgent")


# ── Valuation resolution tiers (in priority order) ──────────────────────────

class ValuationTier(str, Enum):
    """Resolution tier for a GDV (valuation) estimate. Higher tier (lower
    string distance to ``web_evidence_cited``) implies stronger provenance."""

    WEB_EVIDENCE_CITED       = "web_evidence_cited"
    INVENTORY_GDV     = "inventory_gdv"
    PUBLIC_REGISTRY_LOOKUP   = "public_registry_lookup"
    SATELLITE_SIZE_PROXY     = "satellite_size_proxy"
    INDUSTRY_CODE_INFERRED   = "industry_code_inferred"
    SCALED_ESTIMATE          = "scaled_estimate"
    DENSITY_MODEL            = "density_model"
    NO_INFO_EXTRACTED        = "no_info_extracted"



# Tiers that the specialist may OVERRIDE on a candidate (others are
# considered already-resolved with stronger provenance).
OVERRIDEABLE_TIERS: frozenset[str] = frozenset({
    ValuationTier.NO_INFO_EXTRACTED.value,
    ValuationTier.SCALED_ESTIMATE.value,
})


@dataclass(frozen=True)
class LandValuationVerdict:
    """Output of a specialist's ``estimate_land_value`` call.

    ``estimated_gdv`` carries the estimated **gross development value (GDV)**
    of the parcel in local currency. It is None when the specialist couldn't
    resolve the candidate at any tier (``tier == NO_INFO_EXTRACTED``).

    Narrative fields (``reasoning``, ``provenance_trail``) describe every
    signal the verdict consumed, making the valuation auditable.
    """
    estimated_gdv: float | None
    tier: ValuationTier
    confidence: float
    citation: str | None
    method_detail: str
    inputs: dict[str, Any] = field(default_factory=dict)
    factor_block: dict[str, Any] = field(default_factory=dict)
    warnings: tuple[str, ...] = ()
    reasoning: str = ""
    provenance_trail: tuple[dict[str, Any], ...] = ()

    def to_audit_dict(self) -> dict[str, Any]:
        return {
            "tier": self.tier.value,
            "estimated_gdv": (
                round(float(self.estimated_gdv), 1)
                if self.estimated_gdv is not None
                else None
            ),
            "confidence": round(float(self.confidence), 3),
            "citation": self.citation,
            "method_detail": self.method_detail,
            "inputs": self.inputs,
            "factor_block": self.factor_block,
            "warnings": list(self.warnings),
            "reasoning": self.reasoning,
            "provenance_trail": [dict(step) for step in self.provenance_trail],
        }


# ── Regex patterns for Tier-1 evidence scanning ─────────────────────────────
# These `_VOLUME_*` names + the `_UNIT_TO_MULTIPLIER` table are a stable
# cross-module contract (retrieval_evaluator.py imports them by name), so the
# names and shapes are kept. In the land domain the richer area/price scan
# lives in land_valuation_specialist.py; these provide the legacy explicit
# numeric scan the shared evidence scanner still falls back on.

# Matches a numeric quantity-and-unit phrase ("X t/day", "X tonnes/month",
# "X tons per year", "X tpd", etc.) — the legacy explicit-quantity surface kept
# for backward-compat parsing. Captures the numeric value and the unit.
# Tolerates commas, decimals, spaces and a few unit abbreviations.
_VOLUME_REGEX = re.compile(
    r"""
    (?P<value>\d{1,3}(?:[,\d]{0,9})?(?:\.\d+)?)        # 1 — 999,999,999.99
    \s*
    (?:tonnes?|tons?|metric\stons?|t)\b                # tonne / tonnes / ton / tons / metric tons / t
    (?:\s+of\s+\w+(?:\s+\w+){0,3})?                    # optional "of <substance>"  (up to 4 tokens)
    \s*
    (?:per|/|a)?\s*
    (?P<unit>day|d|month|mo|year|yr|annum|a)\b         # time unit
    """,
    re.IGNORECASE | re.VERBOSE,
)

# "X tpd" / "X tpm" / "X tpy" shorthand
_VOLUME_SHORTHAND_REGEX = re.compile(
    r"\b(?P<value>\d{1,3}(?:[,\d]{0,9})?(?:\.\d+)?)\s*(?P<unit>tpd|tpm|tpy)\b",
    re.IGNORECASE,
)

_UNIT_TO_MULTIPLIER = {
    # Stable name + shape (imported by retrieval_evaluator.py). Normalises a
    # matched quantity to the verdict scalar via these legacy multipliers.
    "day":   30.0,
    "d":     30.0,
    "month": 1.0,
    "mo":    1.0,
    "year":  1.0 / 12.0,
    "yr":    1.0 / 12.0,
    "annum": 1.0 / 12.0,
    "a":     1.0 / 12.0,
    "tpd":   30.0,
    "tpm":   1.0,
    "tpy":   1.0 / 12.0,
}


def scan_evidence_for_explicit_volume(
    evidence_items: list[dict[str, Any]] | None,
) -> tuple[float | None, str | None]:
    """Tier-1 regex scan over a list of evidence items for an explicit
    numeric signal (area / price / volume). Returns ``(value, citation)`` for
    the first item whose ``snippet`` carries an explicit quantity, else
    ``(None, None)``. The function name + return shape are stable across the
    codebase; the first slot carries the land valuation scalar in this domain.

    Module-level so callers outside the specialist (e.g. the Google Place
    Details enricher and the retrieval evaluator) can reuse the *same*
    extraction rules instead of duplicating the regexes. Richer area/price
    parsing lives in ``land_valuation_specialist._scan_evidence_for_land_signals``;
    this is the legacy explicit-quantity fallback. Each evidence item is a
    dict with at least ``snippet`` and optionally ``url`` / ``source``.
    """
    if not evidence_items:
        return None, None
    for item in evidence_items:
        snippet = str(item.get("snippet") or "")
        if not snippet:
            continue
        match = _VOLUME_REGEX.search(snippet) or _VOLUME_SHORTHAND_REGEX.search(snippet)
        if not match:
            continue
        raw_value = match.group("value").replace(",", "")
        try:
            value = float(raw_value)
        except ValueError:
            continue
        unit = match.group("unit").lower()
        multiplier = _UNIT_TO_MULTIPLIER.get(unit)
        if multiplier is None:
            continue
        gdv = value * multiplier
        citation = (
            str(item.get("url") or "").strip()
            or f"evidence[{item.get('source', '?')}]:{snippet[:120]}"
        )
        return gdv, citation
    return None, None


# ── Base class ──────────────────────────────────────────────────────────────

class SpecialistAgent:
    """Abstract base for a land-valuation specialist. Subclasses set
    ``optimizer_category`` (the asset class) and implement ``estimate_land_value``
    (which returns a ``LandValuationVerdict`` with GDV). The base provides shared
    helpers: corpus loading, price-bound clamping, and evidence regex scanning."""

    optimizer_category: str = ""

    # ── Public surface ─────────────────────────────────────────────────

    def estimate_land_value(
        self,
        candidate: dict[str, Any],
        *,
        evidence_items: list[dict[str, Any]] | None = None,
        llm_verdict: dict[str, Any] | None = None,
    ) -> LandValuationVerdict:
        raise NotImplementedError(
            f"{type(self).__name__} must implement estimate_land_value()"
        )

    # ── Shared helpers ─────────────────────────────────────────────────

    def _load_corpus_block(self) -> dict[str, Any]:
        """Return the corpus YAML payload for this specialist's asset class.

        Falls back to an empty dict if the corpus doesn't know the
        asset class (specialist still emits NO_INFO_EXTRACTED in that case).
        """
        corp = load_corpus().get(self.optimizer_category)
        if corp is None:
            return {}
        return corp.raw

    def _factor_block(self) -> dict[str, Any]:
        # The land valuation-factor block. Mirrors
        # LandValuationSpecialist._factor_block so the two agree.
        return self._load_corpus_block().get("valuation_factors") or {}

    def _operator_proxy_block(self) -> dict[str, Any]:
        return self._load_corpus_block().get("default_operator_proxy", {}) or {}

    def _constitutional_bound_block(self) -> dict[str, Any]:
        # The land price-bound block (`price_bounds`). Mirrors
        # LandValuationSpecialist.
        return self._load_corpus_block().get("price_bounds") or {}

    def _constitutional_clamp(self, value: float) -> tuple[float, list[str]]:
        """Clamp a GDV estimate to the asset class's price band
        (``gdv_min`` / ``gdv_max``). Returns the clamped value plus any
        warnings if a clamp happened. The full Constitutional Critic still
        runs downstream — this helper just ensures the specialist never
        proposes a wildly out-of-band valuation."""
        block = self._constitutional_bound_block()
        warnings: list[str] = []
        clamped = float(value)
        lo = block.get("gdv_min")
        hi = block.get("gdv_max")
        if lo is not None and clamped < float(lo):
            warnings.append(
                f"specialist_clamp_floor: {clamped:.0f} → {float(lo):.0f}"
            )
            clamped = float(lo)
        if hi is not None and clamped > float(hi):
            warnings.append(
                f"specialist_clamp_ceiling: {clamped:.0f} → {float(hi):.0f}"
            )
            clamped = float(hi)
        return clamped, warnings

    def _scan_evidence_for_explicit_volume(
        self, evidence_items: list[dict[str, Any]] | None,
    ) -> tuple[float | None, str | None]:
        """Tier-1 regex scan. Returns (value, citation_url|None) — the value
        slot carries the land valuation scalar — or (None, None) if nothing
        matched. Delegates to the module-level
        :func:`scan_evidence_for_explicit_volume` so external callers share
        the exact same extraction rules."""
        return scan_evidence_for_explicit_volume(evidence_items)
