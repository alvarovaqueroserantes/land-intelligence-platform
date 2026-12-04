"""Versioned business-case assumptions for fiscal, energy, asset-input and site-scoring models.

This module loads the externalised configuration that drives the financial
model. Every loader returns baked-in fallbacks if the JSON file is missing
so existing replays and CI runs keep working.

Resolution model (`resolve_for_region`):
    default config <- region-specific overlay <- caller-supplied override
"""
from __future__ import annotations

import copy
from functools import lru_cache
from pathlib import Path
from typing import Any

from src.config.settings import config, read_json_file


# ── Paths ───────────────────────────────────────────────────────────────────

def assumptions_path() -> Path:
    return config.Paths.CONFIG_DIR / "business_case_assumptions.json"


def dcf_defaults_path() -> Path:
    return config.Paths.CONFIG_DIR / "dcf_defaults.json"


def financing_scenarios_path() -> Path:
    return config.Paths.CONFIG_DIR / "financing_scenarios.json"


def capex_supplier_tiers_path() -> Path:
    return config.Paths.CONFIG_DIR / "capex_supplier_tiers.json"


# ── Loaders (memoised) ──────────────────────────────────────────────────────

@lru_cache(maxsize=1)
def load_business_case_assumptions() -> dict[str, Any]:
    payload = read_json_file(assumptions_path(), default={})
    if payload:
        return payload
    return {
        "assumption_model_version": "fallback-defaults",
        "objective_toggles": {"sez": True, "energy": True, "asset": True, "ci": True},
        "fiscality": {
            "base_corporate_tax_rate": 0.17,
            "sez_tax_rate": 0.15,
            "screening_mode": "admin_boundary_screening",
            "max_candidate_shift_km": 5.0,
        },
        "energy": {
            "waste_heat_decay_km": 8.0,
            "gateway_decay_km": 15.0,
            "max_heat_offset_pct": 0.7,
            "heat_demand_mwh_per_ton": 0.025,
            "gateway_readiness_bonus_eur_per_ton": 12.0,
            "fallback_heat_price_eur_mwh": 35.0,
            "fallback_electricity_price_eur_mwh": 175.0,
            "fallback_gas_price_eur_mwh": 5.0,
        },
        "objective_weights": {"post_tax_roi": 1.0, "energy_bonus": 1.0, "sez_bonus": 1.0, "ci_bonus": 0.0},
        "asset": {
            "client_asset_family_map": {"primary": "primary reference", "secondary": "secondary reference"},
            "sanity_bounds": {
                "primary": {
                    "dry_matter_pct_min": 0.02,
                    "dry_matter_pct_max": 0.15,
                    "yield_per_unit_min": 0.15,
                    "yield_per_unit_max": 0.45,
                },
                "secondary": {
                    "dry_matter_pct_min": 0.20,
                    "dry_matter_pct_max": 0.70,
                    "yield_per_unit_min": 0.10,
                    "yield_per_unit_max": 0.40,
                },
            },
        },
        "ci": {
            "marketability_thresholds": {"premium": -30.0, "favourable": 0.0},
            "default_green_building_incentive": -40.0,
            "default_secondary_use_incentive": -54.0,
        },
    }


@lru_cache(maxsize=1)
def load_dcf_defaults() -> dict[str, Any]:
    """Discounted-cash-flow defaults previously hardcoded in DCFCalculator + SiteSelector."""
    payload = read_json_file(dcf_defaults_path(), default={})
    if payload:
        return payload
    return {
        "schema_version": "1.0.0",
        "wacc_pct": 0.08,
        "project_lifespan_years": 20,
        "phase_years": [0, 2, 4],
        "base_year": 2026,
        "devex": {
            "fallback_fraction_of_capex": 0.05,
            "year0_fraction": 0.40,
            "year1_fraction": 0.60,
        },
        "capex_deploy_year": 2,
        "ops_start_year": 3,
        "depreciation": {
            "method": "straight_line",
            "useful_life_years": 18,
            "salvage_value_pct": 0.0,
        },
        "working_capital_pct_revenue": 0.0,
        "transport_cost_eur_per_km": 0.15,
        "transport_cost_eur_per_km_diffuse": 0.375,
        "stochastic_mode": "scalar_legacy",
    }


@lru_cache(maxsize=1)
def load_financing_scenarios() -> dict[str, Any]:
    """Debt/equity financing scenarios. Default is all-equity to preserve legacy behaviour."""
    payload = read_json_file(financing_scenarios_path(), default={})
    if payload:
        return payload
    return {
        "schema_version": "1.0.0",
        "scenarios": {
            "default": {
                "debt_equity_ratio": 0.0,
                "cost_of_debt_pct": 0.0,
                "cost_of_equity_pct": 0.12,
                "tenor_years": 0,
                "grace_period_years": 0,
                "schedule_type": "linear",
                "capitalize_grace_interest": False,
            }
        },
    }


@lru_cache(maxsize=1)
def load_capex_supplier_tiers() -> dict[str, Any]:
    """Technology-supplier CAPEX tiers (€5–20M range, hub upcharge +15%)."""
    payload = read_json_file(capex_supplier_tiers_path(), default={})
    if payload:
        return payload
    return {
        "schema_version": "1.0.0",
        "selection_rule": "throughput_to_tier",
        "hub_upcharge_factor": 1.15,
        "tiers": [
            {"tier_id": "tier_M", "throughput_annual_max": 90000,
             "capex_eur_min": 8000000, "capex_eur_mid": 12000000, "capex_eur_max": 15000000,
             "vendor_examples": []},
        ],
    }


# ── Resolution helper ───────────────────────────────────────────────────────

def _deep_merge(base: dict[str, Any], overlay: dict[str, Any]) -> dict[str, Any]:
    """Recursively merge `overlay` into `base`. `overlay` keys win."""
    result = copy.deepcopy(base)
    for key, value in overlay.items():
        if (
            key in result
            and isinstance(result[key], dict)
            and isinstance(value, dict)
        ):
            result[key] = _deep_merge(result[key], value)
        else:
            result[key] = copy.deepcopy(value)
    return result


def resolve_financing_scenario(
    region_key: str | None = None,
    *,
    override: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Resolve financing terms for a region.

    Resolution order: ``default`` <- ``<region_key>`` overlay <- caller ``override``.

    Returns a dict with the keys: ``debt_equity_ratio``, ``cost_of_debt_pct``,
    ``cost_of_equity_pct``, ``tenor_years``, ``grace_period_years``,
    ``schedule_type``, ``capitalize_grace_interest``.
    """
    cfg = load_financing_scenarios()
    scenarios = cfg.get("scenarios", {})
    base = scenarios.get("default", {})
    if region_key and region_key != "default" and region_key in scenarios:
        base = _deep_merge(base, scenarios[region_key])
    if override:
        base = _deep_merge(base, override)
    # Strip private documentation keys
    return {k: v for k, v in base.items() if not k.startswith("_")}


def select_capex_tier(
    throughput_annual: float,
    *,
    is_hub: bool = False,
    override: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Pick the smallest tier whose ``throughput_annual_max`` ≥ requested throughput.

    Applies the ``hub_upcharge_factor`` to ``capex_eur_*`` when ``is_hub`` is true.
    A ``null`` cap on a tier means "unbounded" (matches the largest tier).
    """
    cfg = load_capex_supplier_tiers()
    if override:
        cfg = _deep_merge(cfg, override)
    tiers: list[dict[str, Any]] = sorted(
        cfg.get("tiers", []),
        key=lambda t: float("inf") if t.get("throughput_annual_max") is None else float(t["throughput_annual_max"]),
    )
    chosen: dict[str, Any] | None = None
    for tier in tiers:
        cap = tier.get("throughput_annual_max")
        if cap is None or float(throughput_annual) <= float(cap):
            chosen = tier
            break
    if chosen is None and tiers:
        chosen = tiers[-1]
    if chosen is None:
        return {"tier_id": "fallback", "capex_eur_mid": 12_000_000.0}
    result = copy.deepcopy(chosen)
    if is_hub:
        factor = float(cfg.get("hub_upcharge_factor", 1.0))
        for key in ("capex_eur_min", "capex_eur_mid", "capex_eur_max"):
            if key in result and result[key] is not None:
                result[key] = float(result[key]) * factor
        result["hub_upcharge_applied"] = factor
    return result


def reset_caches() -> None:
    """Test helper: clear the @lru_cache state so a test can re-load after writing fresh config."""
    load_business_case_assumptions.cache_clear()
    load_dcf_defaults.cache_clear()
    load_financing_scenarios.cache_clear()
    load_capex_supplier_tiers.cache_clear()
