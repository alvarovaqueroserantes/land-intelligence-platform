"""Per-asset-class specialist-agent layer for the Platform LandIntel pipeline.

One generic :class:`LandValuationSpecialist` is bound per land asset class
(industrial_land / residential_land / commercial_land / agricultural_land /
mixed_development_land / transit_oriented_land). It returns a valuation estimate
(buildable GDV) + confidence band + quality score (``investment_score``) using a
3-tier resolution ladder:

1. Web-evidence cited (regex-match an explicit area / price-per-sqm in snippets)
2. Scaled-estimate fallback (corpus YAML `valuation_factors`, clamped to `price_bounds`)
3. No-info-extracted (returns None — the legacy LLM rubric path stays in control)

Primary interface: ``estimate_land_value(candidate, ...) -> LandValuationVerdict``
"""
from __future__ import annotations

from src.agentic_layer.specialists._base import (
    SpecialistAgent,
    LandValuationVerdict,
    ValuationTier,
)
from src.agentic_layer.specialists._factory import (
    EXCLUSION_NAME_PATTERNS,
    KNOWN_SPECIALIST_CATEGORIES,
    get_specialist_for,
    is_supported_asset_class,
    name_matches_excluded_category,
    supported_asset_classes,
)
from src.agentic_layer.specialists.land_valuation_specialist import (
    LandValuationSpecialist,
)

__all__ = [
    "SpecialistAgent",
    "LandValuationVerdict",
    "ValuationTier",
    "LandValuationSpecialist",
    "get_specialist_for",
    "KNOWN_SPECIALIST_CATEGORIES",
    "EXCLUSION_NAME_PATTERNS",
    "name_matches_excluded_category",
    "supported_asset_classes",
    "is_supported_asset_class",
]
