"""Deterministic site-development-score calculator for the land business-case run.

Produces a unitless ``site_development_score`` (lower is better / more marketable)
from land development proxies — infrastructure, access, servicing and incentive
terms. Land carries no carbon economics, so there is no carbon-credit revenue here;
:func:`estimate_development_incentive` only exposes a bounded, score-derived
development-incentive signal usable inside the ALNS objective.
"""
from __future__ import annotations

from typing import Any


def _compute_site_development_projection(
    *,
    ci_defaults: dict[str, Any],
    assumptions: dict[str, Any],
    site_scale: float,
    mean_access_km: float,
    market_access_km: float,
    servicing_offset_pct: float,
    secondary_use_ratio: float,
) -> dict[str, Any]:
    default_access_distance = float(ci_defaults.get("default_access_distance_km", 75.0))
    default_market_distance = float(ci_defaults.get("default_market_distance_km", 200.0))

    base_infrastructure_penalty = float(ci_defaults.get("base_infrastructure_penalty", 5.05))
    site_access_cost = float(ci_defaults.get("site_access_cost", 2.48)) * (
        (mean_access_km or default_access_distance) / max(default_access_distance, 1e-6)
    )
    market_access_cost = float(ci_defaults.get("market_access_cost", 0.33)) * (
        (market_access_km or default_market_distance) / max(default_market_distance, 1e-6)
    )
    servicing_power_cost = float(ci_defaults.get("servicing_power_cost", 8.10))
    servicing_thermal_cost = float(ci_defaults.get("servicing_thermal_cost", 2.38)) * max(
        0.0, 1.0 - servicing_offset_pct
    )
    green_building_incentive = float(
        ci_defaults.get(
            "green_building_incentive",
            assumptions.get("ci", {}).get("default_green_building_incentive", -40.0),
        )
    )
    secondary_use_incentive = float(
        ci_defaults.get(
            "secondary_use_incentive",
            assumptions.get("ci", {}).get("default_secondary_use_incentive", -54.0),
        )
    ) * float(max(0.0, secondary_use_ratio))

    projected_score = (
        base_infrastructure_penalty
        + site_access_cost
        + market_access_cost
        + servicing_power_cost
        + servicing_thermal_cost
        + green_building_incentive
        + secondary_use_incentive
    )

    thresholds = assumptions.get("ci", {}).get("marketability_thresholds", {})
    premium_threshold = float(thresholds.get("premium", -30.0))
    favourable_threshold = float(thresholds.get("favourable", 0.0))
    if projected_score <= premium_threshold:
        band = "premium"
        hint = "Eligible for premium site positioning."
    elif projected_score <= favourable_threshold:
        band = "favourable"
        hint = "Commercially attractive site positioning."
    else:
        band = "baseline"
        hint = "Further access or servicing optimization needed for premium positioning."

    return {
        "site_development_score": float(projected_score),
        "marketability_band": band,
        "premium_eligibility_hint": hint,
        "thresholds": {
            "premium": premium_threshold,
            "favourable": favourable_threshold,
        },
        "breakdown": {
            "base_infrastructure_penalty": float(base_infrastructure_penalty),
            "site_access_cost": float(site_access_cost),
            "market_access_cost": float(market_access_cost),
            "servicing_power_cost": float(servicing_power_cost),
            "servicing_thermal_cost": float(servicing_thermal_cost),
            "green_building_incentive": float(green_building_incentive),
            "secondary_use_incentive": float(secondary_use_incentive),
        },
        "inputs": {
            "site_scale": float(site_scale),
            "mean_access_km": float(mean_access_km),
            "market_access_km": float(market_access_km),
            "servicing_offset_pct": float(servicing_offset_pct),
            "secondary_use_ratio": float(secondary_use_ratio),
        },
    }


def project_site_development_score(
    *,
    ci_defaults: dict[str, Any],
    assumptions: dict[str, Any],
    site_scale: float,
    mean_access_km: float,
    market_access_km: float,
    servicing_offset_pct: float,
    secondary_use_ratio: float,
) -> dict[str, Any]:
    return _compute_site_development_projection(
        ci_defaults=ci_defaults,
        assumptions=assumptions,
        site_scale=site_scale,
        mean_access_km=mean_access_km,
        market_access_km=market_access_km,
        servicing_offset_pct=servicing_offset_pct,
        secondary_use_ratio=secondary_use_ratio,
    )


def estimate_development_incentive(
    *,
    ci_defaults: dict[str, Any],
    assumptions: dict[str, Any],
    site_scale: float,
    mean_access_km: float,
    market_access_km: float,
    servicing_offset_pct: float,
    secondary_use_ratio: float,
) -> dict[str, Any]:
    """Translate the deterministic site-development model into a land signal for ALNS.

    Land has no carbon economics, so this exposes no credit revenue. A more
    marketable (lower / more negative) score lifts a bounded development-incentive
    multiplier; the monetised ``development_incentive_eur`` is neutral (0.0) so the
    ALNS objective adds no incentive revenue while keeping a stable return contract.
    """
    projection = _compute_site_development_projection(
        ci_defaults=ci_defaults,
        assumptions=assumptions,
        site_scale=site_scale,
        mean_access_km=mean_access_km,
        market_access_km=market_access_km,
        servicing_offset_pct=servicing_offset_pct,
        secondary_use_ratio=secondary_use_ratio,
    )

    projected_score = float(projection["site_development_score"])
    premium_threshold = float(projection["thresholds"]["premium"])
    scale_base = max(abs(premium_threshold), 1.0)

    incentive_multiplier = max(0.10, min(2.00, 1.0 + ((-projected_score) / scale_base) * 0.50))

    return {
        **projection,
        "incentive_multiplier": float(incentive_multiplier),
        "development_incentive_eur": 0.0,
    }
