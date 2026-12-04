"""GenericLandSpecialist — the runtime body of a *generated* expert (A3).

A specialist in this codebase is mostly data: the base-class machinery plus a
discovery-keyword YAML carrying ``valuation_factors`` + ``price_bounds``. So a
dynamically-created expert needs **no new Python** — the
:class:`~src.agentic_layer.specialists.dynamic_factory.ExpertFactory` writes a
generated corpus pack, and this one generic class estimates the gross
development value (GDV) for any such asset class by reading that pack.

Estimation ladder (same provenance tiers as the hand-written specialists):
  1. **Tier-1 web evidence** — an explicit numeric signal (area / price) in the
     candidate's evidence items (the specialists' shared scanner).
  2. **Scaled estimate** — the generated ``valuation_factors.scaled_estimate_gdv``
     corpus field (a representative GDV the factory drafted for a typical parcel
     of this asset class; the field name keeps the stable scalar slot),
     clamped to the price band.
  3. **No info** — nothing to go on.
"""

from __future__ import annotations

from typing import Any

from src.agentic_layer.specialists._base import (
    SpecialistAgent,
    ValuationTier,
    LandValuationVerdict,
    scan_evidence_for_explicit_volume,
)


class GenericLandSpecialist(SpecialistAgent):
    """A config-driven valuation specialist bound to a generated asset class."""

    def __init__(self, category: str) -> None:
        self.optimizer_category = category.strip().lower()

    def estimate_land_value(
        self,
        candidate: dict[str, Any],
        *,
        evidence_items: list[dict[str, Any]] | None = None,
        llm_verdict: dict[str, Any] | None = None,
    ) -> LandValuationVerdict:
        factors = self._factor_block()

        # Tier-1 — explicit numeric land signal (area / price) cited in evidence.
        gdv, citation = scan_evidence_for_explicit_volume(evidence_items)
        if gdv is not None:
            clamped, warnings = self._constitutional_clamp(gdv)
            return LandValuationVerdict(
                estimated_gdv=clamped,
                tier=ValuationTier.WEB_EVIDENCE_CITED,
                confidence=0.85,
                citation=citation,
                method_detail=f"generated expert '{self.optimizer_category}': cited web evidence",
                inputs={"raw_gdv": gdv},
                factor_block=factors,
                warnings=tuple(warnings),
                reasoning=(
                    f"Generated {self.optimizer_category} expert read an explicit "
                    f"valuation signal from web evidence and clamped the GDV to the "
                    f"asset-class price band."
                ),
            )

        # Scaled estimate — the factory's representative GDV for this asset class.
        # The corpus field name keeps the stable scalar slot for on-disk packs.
        scaled = factors.get("scaled_estimate_gdv") if factors else None
        if scaled is not None:
            try:
                value = float(scaled)
            except (TypeError, ValueError):
                value = None
            if value is not None:
                clamped, warnings = self._constitutional_clamp(value)
                return LandValuationVerdict(
                    estimated_gdv=clamped,
                    tier=ValuationTier.SCALED_ESTIMATE,
                    confidence=float(factors.get("confidence_floor", 0.4)),
                    citation=str(factors.get("source", "")) or None,
                    method_detail=(
                        f"generated expert '{self.optimizer_category}' scaled estimate: "
                        f"GDV {value:g} (representative parcel)"
                    ),
                    inputs={"scaled_estimate_gdv": value},
                    factor_block=factors,
                    warnings=tuple(warnings),
                    reasoning=(
                        f"No explicit valuation signal found; applied the generated "
                        f"{self.optimizer_category} expert's representative parcel scale."
                    ),
                )

        return LandValuationVerdict(
            estimated_gdv=None,
            tier=ValuationTier.NO_INFO_EXTRACTED,
            confidence=0.2,
            citation=None,
            method_detail=f"generated expert '{self.optimizer_category}': no evidence or factors",
            factor_block=factors or {},
        )


# Readable alias — same object, no behaviour change.
LandExpertSpecialist = GenericLandSpecialist

__all__ = ["GenericLandSpecialist", "LandExpertSpecialist"]
