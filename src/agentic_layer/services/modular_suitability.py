"""Modular-home suitability — the deterministic guiding filter/score.

Anchors every parcel to the business goal (sourcing land to build modular homes):
gates on residential/modular zoning + buildable plot size + physical buildability,
and produces a 0-1 suitability score + human reasons that feed both ranking and
the investment-thesis reasoning. Config-driven (config/modular_home_profile.yaml,
country-overridable); deterministic (no LLM, no money) so it's reproducible.
"""
from __future__ import annotations

import functools
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from src.config.logger import get_logger

logger = get_logger("ModularSuitability")

_DEFAULTS: dict[str, Any] = {
    "residential_zoning_tokens": ["residential", "mixed", "housing"],
    "plot_area_sqm": {"min": 300, "ideal_min": 500, "ideal_max": 5000, "max": 20000},
    "buildability": {
        "max_terrain_slope_pct": 15.0,
        "disallow_flood_ratings": ["extreme", "high"],
        "disallow_high_voltage_intersect": True,
        "min_permitted_far": 0.3,
    },
    "utilities": {"require_access": False},
    "cluster": {"min_parcels": 3, "max_spacing_km": 5.0},
}


def _profile_path() -> Path:
    override = os.getenv("REOS_MODULAR_PROFILE_PATH", "").strip()
    if override:
        return Path(override)
    return Path(__file__).resolve().parents[3] / "config" / "modular_home_profile.yaml"


@functools.lru_cache(maxsize=1)
def load_modular_profile() -> dict[str, Any]:
    path = _profile_path()
    if not path.exists():
        return dict(_DEFAULTS)
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        return {**_DEFAULTS, **data}
    except Exception as exc:  # noqa: BLE001 — a bad profile must not break discovery
        logger.warning("Modular profile unreadable (%s) — using defaults.", exc)
        return dict(_DEFAULTS)


def reset_modular_profile_cache() -> None:
    load_modular_profile.cache_clear()


@dataclass
class ModularSuitability:
    score: float  # 0-1 fitness for a modular-home project
    suitable: bool  # passes the hard gates (zoning + size + buildability)
    reasons: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {"score": self.score, "suitable": self.suitable, "reasons": list(self.reasons)}


def _f(value: Any) -> float | None:
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def score_modular_suitability(
    candidate: dict[str, Any], profile: dict[str, Any] | None = None
) -> ModularSuitability:
    """Deterministic modular-home suitability of a single parcel."""
    profile = profile or load_modular_profile()
    reasons: list[str] = []
    score = 1.0
    suitable = True

    tokens = [str(t).lower() for t in profile.get("residential_zoning_tokens", [])]
    zoning = str(candidate.get("land_use_official") or candidate.get("current_zoning_type") or "").lower()
    if zoning:
        if any(t in zoning for t in tokens):
            reasons.append(f"zoning '{zoning}' permits residential/modular")
        else:
            suitable = False
            score *= 0.2
            reasons.append(f"zoning '{zoning}' is not residential/modular")
    else:
        score *= 0.7
        reasons.append("zoning unverified")

    pa = profile.get("plot_area_sqm", {})
    area = _f(candidate.get("registered_area_sqm")) or _f(candidate.get("area_sqm"))
    if area is not None:
        if area < pa.get("min", 0) or area > pa.get("max", 1e12):
            suitable = False
            score *= 0.3
            reasons.append(f"plot {area:.0f} m² outside buildable range")
        elif pa.get("ideal_min", 0) <= area <= pa.get("ideal_max", 1e12):
            reasons.append(f"plot {area:.0f} m² in the ideal modular range")
        else:
            score *= 0.85
            reasons.append(f"plot {area:.0f} m² buildable but non-ideal size")
    else:
        score *= 0.8
        reasons.append("plot area unknown")

    b = profile.get("buildability", {})
    slope = _f(candidate.get("terrain_slope_pct"))
    if slope is not None and slope > float(b.get("max_terrain_slope_pct", 100)):
        suitable = False
        score *= 0.2
        reasons.append(f"terrain slope {slope:.0f}% too steep for modular pads")
    flood = str(candidate.get("flood_risk_rating") or "").lower()
    if flood and flood in [str(r).lower() for r in b.get("disallow_flood_ratings", [])]:
        suitable = False
        score *= 0.3
        reasons.append(f"flood risk '{flood}'")
    if b.get("disallow_high_voltage_intersect") and candidate.get("high_voltage_intersect"):
        suitable = False
        score *= 0.4
        reasons.append("high-voltage line intersection")
    far = _f(candidate.get("permitted_far"))
    if far is not None and far < float(b.get("min_permitted_far", 0)):
        score *= 0.7
        reasons.append(f"low permitted FAR {far:.2f}")

    return ModularSuitability(score=round(max(0.0, min(1.0, score)), 3), suitable=suitable, reasons=reasons)


__all__ = [
    "ModularSuitability",
    "load_modular_profile",
    "reset_modular_profile_cache",
    "score_modular_suitability",
]
