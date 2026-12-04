"""W7 — Per-plant CAPEX tier resolver.

Maps a facility's expected annual throughput onto a technology-supplier
tier defined in ``config/capex_supplier_tiers.json``. The hub facility
gets a configurable upcharge (default +15 %) for its incremental
development scope and site interconnection.

Public entrypoint::

    resolve_facility_capex(facility_ctx, throughput_annual, *, is_hub=False) -> dict

The returned dict contains ``capex_eur``, ``tier_id``, ``capex_eur_min``,
``capex_eur_max``, ``vendor_band`` and a short ``rationale`` string for
audit trails. The W8 DCF engine consumes this dict per facility.

This module is gated by ``business_case_assumptions.objective_toggles.use_variable_capex``
in W7's wiring inside :mod:`src.heuristics.site_selector` so behaviour
stays byte-identical to today's CAPEX_MASTER / CAPEX_SATELLITE constants
until the flag flips.
"""
from __future__ import annotations

from typing import Any

from src.business_case.assumptions import load_capex_supplier_tiers, select_capex_tier
from src.business_case.assumptions import load_business_case_assumptions


def use_variable_capex_enabled() -> bool:
    """Feature flag — read once from business_case_assumptions.json."""
    toggles = load_business_case_assumptions().get("objective_toggles", {}) or {}
    return bool(toggles.get("use_variable_capex", False))


def resolve_facility_capex(
    facility_ctx: dict[str, Any] | None,
    throughput_annual: float,
    *,
    is_hub: bool = False,
    override: dict[str, Any] | None = None,
    pipeline_capex_eur: float = 0.0,
) -> dict[str, Any]:
    """Choose a CAPEX tier for a single facility.

    Args:
        facility_ctx: arbitrary per-facility context (passed through for
            future LLM-assisted overrides; not consumed today).
        throughput_annual: expected annual asset throughput. Drives
            the tier lookup; if 0 or negative, the smallest tier is used.
        is_hub: when True the hub upcharge (default +15 %) is applied.
        override: optional dict overlaid on the loaded tiers JSON.
        pipeline_capex_eur: incremental capex for gas-pipeline trenching;
            added to ``capex_eur`` of the tier (hub only).

    Returns a dict with:
        capex_eur — chosen capex
        tier_id — identifier from the registry
        vendor_band — first vendor example for audit
        capex_eur_min / max — tier range (for MC stress in W9)
        rationale — short audit text
        hub_upcharge_applied — float (1.0 if no upcharge)
    """
    tier = select_capex_tier(
        float(max(throughput_annual, 0.0)),
        is_hub=is_hub,
        override=override,
    )
    base_capex = float(tier.get("capex_eur_mid") or tier.get("capex_eur_max") or 12_000_000.0)
    capex_eur = base_capex + float(pipeline_capex_eur or 0.0)
    vendor_examples = tier.get("vendor_examples", []) or []
    vendor_band = str(vendor_examples[0]) if vendor_examples else "unspecified"
    rationale = (
        f"throughput={throughput_annual:.0f} units/y → tier "
        f"{tier.get('tier_id')} (cap_max={tier.get('throughput_annual_max')})"
    )
    if is_hub:
        rationale += f"; hub upcharge ×{tier.get('hub_upcharge_applied', 1.0):.2f}"
    if pipeline_capex_eur:
        rationale += f"; +€{pipeline_capex_eur:,.0f} trenching"
    return {
        "capex_eur": capex_eur,
        "tier_id": str(tier.get("tier_id", "fallback")),
        "vendor_band": vendor_band,
        "capex_eur_min": float(tier.get("capex_eur_min", base_capex) or base_capex),
        "capex_eur_max": float(tier.get("capex_eur_max", base_capex) or base_capex),
        "rationale": rationale,
        "hub_upcharge_applied": float(tier.get("hub_upcharge_applied", 1.0)),
        "is_hub": bool(is_hub),
        "pipeline_capex_eur": float(pipeline_capex_eur or 0.0),
    }
