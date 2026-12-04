"""Specialist routing — asset_class → SpecialistAgent instance (memoised).

Platform LandIntel binds one generic :class:`LandValuationSpecialist` per land
asset class. The public surface is ``get_specialist_for`` +
``supported_asset_classes`` / ``is_supported_asset_class``.
"""
from __future__ import annotations

import re
from functools import cache

from src.agentic_layer.specialists._base import SpecialistAgent

# The six Platform LandIntel land asset classes (each maps 1:1 to its own
# optimizer_category).
KNOWN_SPECIALIST_CATEGORIES: tuple[str, ...] = (
    "industrial_land",
    "residential_land",
    "commercial_land",
    "agricultural_land",
    "mixed_development_land",
    "transit_oriented_land",
)


# ─── Name-based exclusion guard (strict-zero-quota second pass) ──────────────
# When an asset class sits at strict-zero quota, the field check alone is not
# enough: an upstream classifier can mis-label a parcel as the closest non-zero
# asset class and bypass the filter. The platform drops any candidate whose name
# matches the exclusion regex for an excluded asset class, regardless of what
# `optimizer_category` upstream assigned. Tokens are broad (English + Malay).
EXCLUSION_NAME_PATTERNS: dict[str, re.Pattern[str]] = {
    "agricultural_land": re.compile(
        r"\b(farm|farmland|plantation|estate|kebun|ladang|sawah|orchard|paddy|"
        r"agricultural\s*land|agri\s*land)\b",
        re.IGNORECASE,
    ),
    "industrial_land": re.compile(
        r"\b(industrial\s*land|industrial\s*park|logistics|warehouse|factory\s*plot|"
        r"kawasan\s*perindustrian|tanah\s*perindustrian)\b",
        re.IGNORECASE,
    ),
}


def name_matches_excluded_category(
    candidate_name: str, excluded_category: str
) -> bool:
    """Return True if ``candidate_name`` belongs to an excluded asset class
    based on its tokens.

    Used by ``land_intel_agent._filter_strict_zero_quota`` as a name-based
    second pass on top of the `optimizer_category` field check, so a parcel
    labelled with the wrong asset class upstream is still excluded when that
    asset class's quota is zero."""
    pattern = EXCLUSION_NAME_PATTERNS.get((excluded_category or "").strip().lower())
    if pattern is None:
        return False
    return bool(pattern.search(candidate_name or ""))


@cache
def get_specialist_for(optimizer_category: str | None) -> SpecialistAgent | None:
    """Return the matching specialist for ``optimizer_category`` (an asset
    class) or None when no specialist owns it (the legacy LLM rubric stays in
    control in that case)."""
    if not optimizer_category:
        return None
    key = optimizer_category.strip().lower()
    # A canonical asset class → the generic land-valuation specialist.
    if key in KNOWN_SPECIALIST_CATEGORIES:
        from src.agentic_layer.specialists.land_valuation_specialist import (
            LandValuationSpecialist,
        )

        return LandValuationSpecialist(key)
    # A3 — a dynamically-generated expert: a generated corpus pack exists for
    # this asset class, so bind the config-driven generic specialist.
    if _is_generated_category(key):
        from src.agentic_layer.specialists._generic_specialist import (
            GenericLandSpecialist,
        )

        return GenericLandSpecialist(key)
    return None


def _is_generated_category(key: str) -> bool:
    """True if `key` is backed by an A3 generated corpus pack (``generated: true``)."""
    try:
        from src.agentic_layer.config.keyword_corpus import load_corpus

        corpus = load_corpus().get(key)
        return bool(corpus and corpus.raw.get("generated"))
    except Exception:  # noqa: BLE001 — corpus issues must not break resolution
        return False


def supported_asset_classes() -> tuple[str, ...]:
    """All asset classes with a working specialist: the canonical ones plus any
    A3 generated experts currently on disk."""
    generated: list[str] = []
    try:
        from src.agentic_layer.config.keyword_corpus import load_corpus

        for cat, corpus in load_corpus().categories.items():
            if corpus.raw.get("generated") and cat not in KNOWN_SPECIALIST_CATEGORIES:
                generated.append(cat)
    except Exception:  # noqa: BLE001
        pass
    return KNOWN_SPECIALIST_CATEGORIES + tuple(sorted(generated))


def is_supported_asset_class(category: str | None) -> bool:
    return bool(category) and category.strip().lower() in supported_asset_classes()


def reset_factory_cache() -> None:
    """Test helper — clear the memoised specialist instances so tests can
    re-load after editing corpus YAMLs."""
    get_specialist_for.cache_clear()
