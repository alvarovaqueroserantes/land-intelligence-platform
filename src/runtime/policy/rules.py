"""Default policy rules for bounded agentic execution."""
from __future__ import annotations

from typing import Any

from src.runtime.policy.schemas import PolicyDecision


def validate_anchor_bounds(site: dict[str, Any]) -> list[PolicyDecision]:
    decisions: list[PolicyDecision] = []
    try:
        lat = float(site.get("lat"))
        lon = float(site.get("lon"))
    except Exception:
        return [PolicyDecision("deny", "anchor_coordinate_bounds", "hard_stop", "Anchor coordinates must be numeric.")]
    if not (-90.0 <= lat <= 90.0 and -180.0 <= lon <= 180.0):
        decisions.append(PolicyDecision("deny", "anchor_coordinate_bounds", "hard_stop", "Anchor coordinates are outside WGS84 bounds."))
    return decisions


def validate_search_radius(radius_km: float | None) -> list[PolicyDecision]:
    if radius_km is None:
        return []
    radius = float(radius_km)
    if radius <= 0 or radius > 250:
        return [PolicyDecision("deny", "anchored_search_radius_limit", "hard_stop", "Search radius must be > 0 and <= 250 km.")]
    if radius > 100:
        return [PolicyDecision("warn", "anchored_search_radius_large", "soft_warning", "Search radius is unusually large and may degrade runtime and evidence quality.")]
    return []


def validate_run_complete(run_trace: dict[str, Any] | None, *, run_ref: str | None = None) -> list[PolicyDecision]:
    state = str((run_trace or {}).get("state", "")).lower()
    if state in {"queued", "running", "failed", "cancelled"}:
        return [PolicyDecision("deny", "run_must_be_complete", "hard_stop", "Tribunal requires a completed run.", run_ref=run_ref)]
    return []


def validate_investment_verdict(verdict: dict[str, Any], policy_decisions: list[dict[str, Any]]) -> list[PolicyDecision]:
    recommendation = str(verdict.get("recommendation", "")).upper()
    hard_stops = [item for item in policy_decisions if item.get("decision") == "deny"]
    if recommendation == "PROCEED" and hard_stops:
        return [PolicyDecision("deny", "proceed_blocked_by_policy", "hard_stop", "A PROCEED recommendation is blocked by unresolved hard-stop policies.")]
    return []


_KNOWN_LANDINTEL_PROVIDER_STRATEGIES = (
    "auto",
    "google_places",
    "brightdata_dataset",
    "brightdata_google_maps",
    "overpass",
)


def validate_landintel_provider_strategy(strategy: str | None) -> list[PolicyDecision]:
    """G-25 — only documented provider strategies may launch a sweep."""
    if strategy is None or str(strategy).strip() == "":
        return []
    value = str(strategy).strip().lower()
    if value not in _KNOWN_LANDINTEL_PROVIDER_STRATEGIES:
        return [
            PolicyDecision(
                "deny",
                "landintel_provider_strategy_known",
                "hard_stop",
                f"Unknown maps provider strategy '{strategy}'. Allowed: "
                f"{sorted(_KNOWN_LANDINTEL_PROVIDER_STRATEGIES)}.",
            )
        ]
    return []


def validate_landintel_budget_cap(budget_units: int | float | None) -> list[PolicyDecision]:
    """G-25 — when the operator supplies a budget cap, it must be a positive
    integer. None means "unbounded" and is allowed (preserves the legacy
    behavior). A zero or negative value is rejected as a configuration
    mistake — a cap of zero would prevent any paid lookup at all and is
    almost certainly a typo."""
    if budget_units is None:
        return []
    try:
        value = int(budget_units)
    except (TypeError, ValueError):
        return [
            PolicyDecision(
                "deny",
                "landintel_budget_cap_numeric",
                "hard_stop",
                "LandIntel budget cap must be a non-negative integer.",
            )
        ]
    if value <= 0:
        return [
            PolicyDecision(
                "deny",
                "landintel_budget_cap_positive",
                "hard_stop",
                "LandIntel budget cap must be > 0 when supplied (omit to run unbounded).",
            )
        ]
    if value > 10_000:
        return [
            PolicyDecision(
                "warn",
                "landintel_budget_cap_unusually_large",
                "soft_warning",
                f"LandIntel budget cap of {value} units is unusually large; "
                "consider running unbounded if the intent is no cap.",
            )
        ]
    return []


def validate_landintel_inventory_fallback(
    *, allow_inventory_fallback: bool | None, run_profile: str | None
) -> list[PolicyDecision]:
    """G-25 — production runs may not silently fall back to the synthetic
    inventory (`reference_parcels_inventory.json`); only `testing` / `synthetic` run
    profiles authorize that path. The default (`allow_inventory_fallback=
    True`) is permitted because the existing legacy callers depend on it
    in development; the deny only fires when the operator explicitly opts
    in to inventory fallback while the run profile is `production`."""
    if not allow_inventory_fallback:
        return []
    profile = str(run_profile or "").strip().lower()
    if profile == "production":
        return [
            PolicyDecision(
                "deny",
                "landintel_inventory_fallback_unauthorized",
                "hard_stop",
                "Production run profile must not authorize the synthetic inventory "
                "fallback. Set allow_inventory_fallback=false or change the profile.",
            )
        ]
    return []
