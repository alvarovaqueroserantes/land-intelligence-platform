"""Desk sub-agent DAG (M4) — Discover → (Enrich ∥ Resolve) → Estimate.

In the swarm tree, an Asset-Class Desk decomposes into four sub-agents that wrap
the existing LandIntel discovery stages:

    Discover ──┬──► Enrich  ──┐
               └──► Resolve ──┴──► Estimate

`Discover` owns the (paid) provider sweep; `Enrich` (reviews/photos/hours) and
`Resolve` (entity resolution) are independent and run in parallel; `Estimate`
(land valuation / GDV) depends on both. Each sub-agent gets its own
**ModelClient** assignment from the M1 Model Router (`role` → tier → provider)
and its own LLM-telemetry **role** context (M2), so spend is attributable per
stage and Mission Control (M5) can render the tree.

Two surfaces:
- `DeskSubAgentDAG.plan(...)` — a pure, no-spend decomposition used by the desk
  to annotate its cycle report (`DeskCycleReport.subagents`). Safe in shadow +
  live; the real discovery path is unchanged (output parity).
- `DeskSubAgentDAG.run(...)` — the async execution skeleton (Discover →
  gather(Enrich, Resolve) → Estimate), each stage wrapped in `llm_context`.
  Stage runners are injected, so this is the seam the live decomposition (and
  tests) drive without touching the monolithic pipeline.

Reference: docs/technical/swarm-multiagent-architecture.md (desk sub-agent DAG).
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from src.runtime.llm_telemetry import llm_context
from src.runtime.swarm.schemas import DiscoveryPlan, WatchlistCell

logger = logging.getLogger(__name__)

# The DAG edges: role → the roles it depends on. Discover is the root; Enrich
# and Resolve fan out from it in parallel; Estimate joins them.
SUBAGENT_DEPENDENCIES: dict[str, tuple[str, ...]] = {
    "discover": (),
    "enrich": ("discover",),
    "resolve": ("discover",),
    "estimate": ("enrich", "resolve"),
}
SUBAGENT_ORDER: tuple[str, ...] = ("discover", "enrich", "resolve", "estimate")


@dataclass
class SubAgentPlan:
    """One sub-agent's planned shape: assigned model + dependencies + cost."""

    role: str
    provider: str
    model_id: str
    tier: str
    estimated_cost_units: float
    depends_on: tuple[str, ...]
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "role": self.role,
            "provider": self.provider,
            "model": self.model_id,
            "tier": self.tier,
            "estimatedCostUnits": self.estimated_cost_units,
            "dependsOn": list(self.depends_on),
            "notes": list(self.notes),
        }


class DeskSubAgentDAG:
    """Builds + (optionally) runs the four-stage desk sub-agent DAG."""

    def __init__(self, *, router: Any | None = None) -> None:
        self._router = router  # ModelRouter | None — resolved lazily

    def _assignment(self, role: str) -> tuple[str, str, str]:
        """(provider, model_id, tier) the Model Router assigns to `role`.
        Falls back to ('unknown', …) when the router/config is unavailable so
        planning never raises."""
        try:
            from src.agentic_layer.model_router import get_model_router

            router = self._router or get_model_router()
            spec = router.for_role(role)
            return spec.provider, spec.id, router.tier_for_role(role)
        except Exception as exc:  # noqa: BLE001 — planning must never break a run
            logger.debug("Sub-agent model assignment unavailable for %s: %s", role, exc)
            return "unknown", "unknown", "unknown"

    def plan(self, *, plan: DiscoveryPlan, cell: WatchlistCell) -> list[SubAgentPlan]:
        """Pure decomposition (no spend, no model invoke). Discover carries the
        provider sweep cost; the other stages are cheap LLM steps (0 provider
        units here — their $ shows up in LLM telemetry when they run live)."""
        discover_cost = float(plan.estimated_cost_units)
        out: list[SubAgentPlan] = []
        for role in SUBAGENT_ORDER:
            provider, model_id, tier = self._assignment(role)
            out.append(
                SubAgentPlan(
                    role=role,
                    provider=provider,
                    model_id=model_id,
                    tier=tier,
                    estimated_cost_units=discover_cost if role == "discover" else 0.0,
                    depends_on=SUBAGENT_DEPENDENCIES[role],
                )
            )
        return out

    async def run(self, *, stage_runners: dict[str, Callable[[], Any]]) -> dict[str, Any]:
        """Execute the DAG: Discover → gather(Enrich, Resolve) → Estimate.

        ⚠️ NOT ON THE LIVE PATH. Production discovery runs the 9-stage
        `LandDiscoveryOrchestrator` sequence, not this 4-stage parallel DAG; only
        `.plan()` (the no-spend model-assignment preview, used for cockpit
        annotation) is called in production. This `.run()` executor is exercised
        only by tests. (Audit docs-vault:docs/08-knowledge/re-os/report/2026-07-13_multi-agent-systems-audit-and-improvement-report.md §4.1.)

        Each stage runs in a worker thread (`asyncio.to_thread`) wrapped in its
        own `llm_context(role=...)`. `stage_runners` maps each role to a
        zero-arg callable; missing stages are skipped."""

        def _wrapped(role: str) -> Callable[[], Any]:
            runner = stage_runners.get(role)

            def _call() -> Any:
                if runner is None:
                    return None
                with llm_context(role=role):
                    return runner()

            return _call

        results: dict[str, Any] = {}
        results["discover"] = await asyncio.to_thread(_wrapped("discover"))
        enrich, resolve = await asyncio.gather(
            asyncio.to_thread(_wrapped("enrich")),
            asyncio.to_thread(_wrapped("resolve")),
        )
        results["enrich"] = enrich
        results["resolve"] = resolve
        results["estimate"] = await asyncio.to_thread(_wrapped("estimate"))
        return results
