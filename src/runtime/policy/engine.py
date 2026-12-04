"""Bounded-Agentic policy engine."""
from __future__ import annotations

from typing import Any

from src.runtime.policy.rules import (
    validate_anchor_bounds,
    validate_landintel_budget_cap,
    validate_landintel_inventory_fallback,
    validate_landintel_provider_strategy,
    validate_investment_verdict,
    validate_run_complete,
    validate_search_radius,
)
from src.runtime.policy.schemas import PolicyDecision


class PolicyEngine:
    def evaluate_pipeline_launch(self, *, site: dict[str, Any] | None, search_radius_km: float | None) -> list[PolicyDecision]:
        decisions: list[PolicyDecision] = []
        if site:
            decisions.extend(validate_anchor_bounds(site))
        decisions.extend(validate_search_radius(search_radius_km))
        if not any(decision.decision == "deny" for decision in decisions):
            decisions.append(PolicyDecision("allow", "pipeline_launch_contract", "info", "Pipeline launch passed bounded-agentic checks."))
        return decisions

    def evaluate_tribunal_start(self, *, run_trace: dict[str, Any] | None, run_ref: str | None = None) -> list[PolicyDecision]:
        decisions = validate_run_complete(run_trace, run_ref=run_ref)
        if not any(decision.decision == "deny" for decision in decisions):
            decisions.append(PolicyDecision("allow", "tribunal_start_contract", "info", "Tribunal start passed bounded-agentic checks.", run_ref=run_ref))
        return decisions

    def evaluate_investment_verdict(self, *, verdict: dict[str, Any], policy_decisions: list[dict[str, Any]]) -> list[PolicyDecision]:
        decisions = validate_investment_verdict(verdict, policy_decisions)
        if not decisions:
            decisions.append(PolicyDecision("allow", "investment_verdict_policy", "info", "Investment verdict is not blocked by policy."))
        return decisions

    def evaluate_landintel_sweep_launch(
        self,
        *,
        site: dict[str, Any] | None,
        search_radius_km: float | None,
        provider_strategy: str | None = None,
        budget_units: int | float | None = None,
        allow_inventory_fallback: bool | None = None,
        run_profile: str | None = None,
    ) -> list[PolicyDecision]:
        """G-25 — gate `POST /api/v1/land-intel` (`maps_sweep`) launches.

        Mirrors `evaluate_pipeline_launch`'s anchor + radius checks, then
        layers the LandIntel-specific rails: provider strategy must be one
        of the documented values, budget cap (when supplied) must be a
        positive integer, and a `production` run profile may not authorize
        the synthetic inventory fallback. The terminal allow decision is
        added only when no deny fired so the API can attach the full list
        to its response payload analogously to the site / tribunal routes.
        """
        decisions: list[PolicyDecision] = []
        if site:
            decisions.extend(validate_anchor_bounds(site))
        decisions.extend(validate_search_radius(search_radius_km))
        decisions.extend(validate_landintel_provider_strategy(provider_strategy))
        decisions.extend(validate_landintel_budget_cap(budget_units))
        decisions.extend(
            validate_landintel_inventory_fallback(
                allow_inventory_fallback=allow_inventory_fallback,
                run_profile=run_profile,
            )
        )
        if not any(decision.decision == "deny" for decision in decisions):
            decisions.append(
                PolicyDecision(
                    "allow",
                    "landintel_sweep_launch_contract",
                    "info",
                    "LandIntel sweep launch passed bounded-agentic checks.",
                )
            )
        return decisions

    @staticmethod
    def assert_allowed(decisions: list[PolicyDecision]) -> None:
        denied = [decision for decision in decisions if decision.decision == "deny"]
        if denied:
            raise ValueError("; ".join(decision.reason for decision in denied))

