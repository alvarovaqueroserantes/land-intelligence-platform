"""Gated agent actions — propose → approve → execute.

Each action wraps an existing platform service (swarm / portfolio / KG) behind a
two-step contract:

- ``propose(params)`` — **side-effect-free**: returns a `Proposal` (human summary,
  cost/impact estimate, danger, reversibility) the cockpit renders as an approval
  card. It NEVER touches the underlying service.
- ``execute(params)`` — performs the real call. Only reached via
  :func:`execute_action`, which enforces the kill switch + per-conversation budget
  cap and writes an audit record either way.

Actions ship **off by default** (`REOS_AGENT_ACTIONS_ENABLED=0`) and stay out of
`main` until the production-readiness gate clears.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from typing import Any

from src.config.logger import get_logger

from .guardrails import (
    actions_enabled,
    budget_remaining,
    executed_count,
    max_actions_per_conversation,
    record_audit,
)

logger = get_logger("assistant.actions.registry")

Danger = str  # "low" | "medium" | "high"


@dataclass
class Proposal:
    action: str
    summary: str
    danger: Danger
    reversible: bool
    estimate: str = ""
    details: dict[str, Any] = field(default_factory=dict)


@dataclass
class ActionResult:
    ok: bool
    summary: str = ""
    data: dict[str, Any] = field(default_factory=dict)
    error: str = ""


@dataclass(frozen=True)
class Action:
    name: str
    label: str
    description: str
    danger: Danger
    reversible: bool
    propose: Callable[[dict[str, Any]], Proposal]
    execute: Callable[[dict[str, Any]], ActionResult]


# ── launch / stop discovery run (swarm_service) ─────────────────────────────
def _propose_launch(params: dict[str, Any]) -> Proposal:
    countries = [str(c).strip().upper() for c in (params.get("countries") or []) if str(c).strip()]
    hours = float(params.get("hours") or 12.0)
    provider = str(params.get("provider") or "deepseek")
    return Proposal(
        action="launch_discovery_run",
        summary=(
            f"Launch a {hours:g}h autonomous discovery run over "
            f"{', '.join(countries) or '(no countries)'} on {provider}."
        ),
        danger="high",
        reversible=True,  # stoppable via stop_discovery_run
        estimate="Spends real API budget (Google/Brave/Claude) for the run's duration.",
        details={"countries": countries, "hours": hours, "provider": provider,
                 "mode": params.get("mode", "live"), "workers": int(params.get("workers") or 1)},
    )


def _execute_launch(params: dict[str, Any]) -> ActionResult:
    from src.api import swarm_service

    try:
        res = swarm_service.start_swarm_run(
            countries=[str(c) for c in (params.get("countries") or [])],
            provider=str(params.get("provider") or "deepseek"),
            mode=str(params.get("mode") or "live"),
            workers=int(params.get("workers") or 1),
            hours=float(params.get("hours") or 12.0),
            reset_regions=bool(params.get("reset_regions", False)),
        )
        return ActionResult(ok=True, summary="Discovery run launched.", data=res)
    except Exception as exc:  # noqa: BLE001
        return ActionResult(ok=False, error=str(exc))


def _propose_stop(_params: dict[str, Any]) -> Proposal:
    return Proposal(
        action="stop_discovery_run",
        summary="Stop the active autonomous discovery run.",
        danger="medium",
        reversible=False,  # in-flight work stops; relaunch is a new run
        estimate="Halts the daemon + worker(s); partial results are kept.",
    )


def _execute_stop(_params: dict[str, Any]) -> ActionResult:
    from src.api import swarm_service

    try:
        return ActionResult(ok=True, summary="Discovery run stopped.", data=swarm_service.stop_swarm_run())
    except Exception as exc:  # noqa: BLE001
        return ActionResult(ok=False, error=str(exc))


# ── optimize portfolio (portfolio_service) ──────────────────────────────────
def _propose_portfolio(params: dict[str, Any]) -> Proposal:
    budget = float(params.get("budget_eur") or 0.0)
    n = len(params.get("anchor_projections") or [])
    return Proposal(
        action="optimize_portfolio",
        summary=f"Optimize a €{budget:,.0f} portfolio across {n} candidate site(s).",
        danger="low",
        reversible=True,  # pure computation; optional artifact write
        estimate="Mean-variance solve; no external API spend.",
        details={"budget_eur": budget, "anchors": n,
                 "solver": params.get("solver", "mean_variance")},
    )


def _execute_portfolio(params: dict[str, Any]) -> ActionResult:
    from src.api.portfolio_service import PortfolioOptimizationRequest, run_portfolio_optimization

    try:
        request = PortfolioOptimizationRequest(
            anchor_projections=params.get("anchor_projections"),
            sweep_payload=params.get("sweep_payload"),
            budget_eur=float(params.get("budget_eur")),
            risk_aversion=float(params.get("risk_aversion") or 0.5),
            correlation_rho=float(params.get("correlation_rho") or 0.2),
            solver=str(params.get("solver") or "mean_variance"),
            allow_partial=bool(params.get("allow_partial", True)),
        )
        return ActionResult(
            ok=True, summary="Portfolio optimized.", data=run_portfolio_optimization(request)
        )
    except Exception as exc:  # noqa: BLE001
        return ActionResult(ok=False, error=str(exc))


# ── curate the cross-run KG (kg_store) ──────────────────────────────────────
def _propose_curate(params: dict[str, Any]) -> Proposal:
    name = str(params.get("canonical_name") or "(unnamed)")
    country = str(params.get("country_iso2") or "??").upper()
    return Proposal(
        action="curate_kg",
        summary=f"Add/correct KG entity '{name}' ({country}) in the cross-run knowledge graph.",
        danger="high",
        reversible=False,  # mutates the shared cross-run store
        estimate="Writes one entity into the persistent KG (visible to all future runs).",
        details={"canonical_name": name, "country_iso2": country,
                 "asset_class": params.get("asset_class"),
                 "entity_type": params.get("entity_type", "company")},
    )


def _kg_store() -> Any:
    """The cross-run KG store (default path). Patchable in tests."""
    from src.agentic_layer.services.kg_store import KGStore

    return KGStore()


def _execute_curate(params: dict[str, Any]) -> ActionResult:
    from src.agentic_layer.schemas.knowledge_graph import KGEntity, derive_entity_id

    try:
        name = str(params.get("canonical_name") or "").strip()
        country = str(params.get("country_iso2") or "").strip().upper()
        if not name or not country:
            return ActionResult(ok=False, error="canonical_name and country_iso2 are required.")
        run_ref = str(params.get("run_ref") or "agent_curation")
        entity = KGEntity(
            entity_id=derive_entity_id(country_iso2=country, canonical_name=name),
            canonical_name=name,
            entity_type=str(params.get("entity_type") or "company"),
            country_iso2=country,
            asset_class=params.get("asset_class"),
            first_seen_run_ref=run_ref,
            # `land_relevance_score` is the internal field name and the wire key
            # the cockpit action form (frontend/src/lib/swarm/actionSpecs.ts) posts.
            land_relevance_score=float(
                params.get("land_relevance_score") or 0.5
            ),
        )
        saved = _kg_store().upsert_entity(entity, run_ref=run_ref)
        return ActionResult(
            ok=True, summary=f"KG entity '{name}' curated.",
            data={"entity_id": getattr(saved, "entity_id", entity.entity_id)},
        )
    except Exception as exc:  # noqa: BLE001
        return ActionResult(ok=False, error=str(exc))


ACTIONS: dict[str, Action] = {
    "launch_discovery_run": Action(
        name="launch_discovery_run", label="Launch discovery run",
        description="Start a country-scoped autonomous discovery run (spends API budget).",
        danger="high", reversible=True, propose=_propose_launch, execute=_execute_launch,
    ),
    "stop_discovery_run": Action(
        name="stop_discovery_run", label="Stop discovery run",
        description="Stop the active autonomous discovery run.",
        danger="medium", reversible=False, propose=_propose_stop, execute=_execute_stop,
    ),
    "optimize_portfolio": Action(
        name="optimize_portfolio", label="Optimize portfolio",
        description="Run mean-variance portfolio optimization over candidate sites.",
        danger="low", reversible=True, propose=_propose_portfolio, execute=_execute_portfolio,
    ),
    "curate_kg": Action(
        name="curate_kg", label="Curate knowledge graph",
        description="Add or correct an entity in the cross-run knowledge graph.",
        danger="high", reversible=False, propose=_propose_curate, execute=_execute_curate,
    ),
}


def action_catalog() -> list[dict[str, Any]]:
    return [
        {"name": a.name, "label": a.label, "description": a.description,
         "danger": a.danger, "reversible": a.reversible}
        for a in ACTIONS.values()
    ]


def propose_action(name: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
    """Side-effect-free proposal for an action (for the approval card). Refuses
    when actions are disabled — so the UI can show *why* nothing happens."""
    action = ACTIONS.get(name)
    if action is None:
        return {"ok": False, "error": f"Unknown action {name!r}."}
    if not actions_enabled():
        return {"ok": False, "enabled": False,
                "error": "Agent actions are disabled (REOS_AGENT_ACTIONS_ENABLED=0)."}
    try:
        proposal = action.propose(params or {})
        return {"ok": True, "enabled": True, "proposal": asdict(proposal)}
    except Exception as exc:  # noqa: BLE001
        return {"ok": False, "error": str(exc)}


def execute_action(
    name: str, params: dict[str, Any] | None = None, *, conversation_id: str | None = None
) -> dict[str, Any]:
    """Execute a *previously-approved* action under the guardrails. Writes an
    audit record for every outcome (denied / executed / failed)."""
    action = ACTIONS.get(name)
    if action is None:
        return {"ok": False, "error": f"Unknown action {name!r}."}
    params = params or {}

    if not actions_enabled():
        record_audit({"phase": "denied", "reason": "disabled", "action": name,
                      "conversationId": conversation_id})
        return {"ok": False, "enabled": False,
                "error": "Agent actions are disabled (REOS_AGENT_ACTIONS_ENABLED=0)."}

    if budget_remaining(conversation_id) <= 0:
        record_audit({"phase": "denied", "reason": "budget_exceeded", "action": name,
                      "conversationId": conversation_id,
                      "cap": max_actions_per_conversation()})
        return {"ok": False, "error": (
            f"Action budget exhausted for this conversation "
            f"({executed_count(conversation_id)}/{max_actions_per_conversation()})."
        )}

    result = action.execute(params)
    record_audit({
        "phase": "executed" if result.ok else "failed",
        "action": name, "conversationId": conversation_id,
        "danger": action.danger, "summary": result.summary or result.error,
        "params": {k: v for k, v in params.items() if k not in ("anchor_projections", "sweep_payload")},
    })
    payload = {"ok": result.ok, "summary": result.summary, "data": result.data,
               "remaining": budget_remaining(conversation_id)}
    if not result.ok:
        payload["error"] = result.error
    return payload


__all__ = [
    "Action", "Proposal", "ActionResult", "ACTIONS",
    "action_catalog", "propose_action", "execute_action",
]
