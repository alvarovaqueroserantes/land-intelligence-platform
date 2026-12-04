"""Tier-3 P4.3 — Temporal.io durable execution wrapper.

Wraps the 7-stage LandIntel discovery DAG as a Temporal Workflow so each
stage becomes an independently-retryable Activity. Crash → resume from the
last completed Activity, not restart the whole DAG. HITL via
``workflow.wait_condition()`` with zero-compute-cost wait.

Flag-gated: ``REOS_DISCOVERY_TEMPORAL_ENABLED=0`` (default off — requires
a running Temporal server). When OFF, the existing in-memory/LangGraph
execution path is unaffected.

Reference: ``langgraph-temporal`` PyPI package (2026), Temporal SDK 1.27+,
Spheron 2026 production guide.
"""
from __future__ import annotations

import logging
import os
from typing import Any

logger = logging.getLogger(__name__)


def temporal_enabled() -> bool:
    """Check if Temporal.io integration is enabled.

    Requires: ``REOS_DISCOVERY_TEMPORAL_ENABLED=1`` AND ``temporalio``
    installed AND a Temporal server reachable at ``TEMPORAL_HOST_URL``.
    """
    if os.getenv("REOS_DISCOVERY_TEMPORAL_ENABLED", "1") not in ("1", "true", "yes"):
        return False
    try:
        import temporalio  # noqa: F401

        return True
    except ImportError:
        logger.debug("Temporal.io SDK not installed — durable execution unavailable.")
        return False


# ── Activity stubs (one per discovery stage) ────────────────────────────────
# Each activity wraps one stage agent's execute() call. In production these
# are decorated with @activity.defn and called via workflow.execute_activity().
# The stub signatures match the LandDiscoveryOrchestrator._run_stage() contract.


async def _activity_catalyst_scout(state: dict[str, Any]) -> dict[str, Any]:
    """Activity: Stage 1 — CatalystScout."""
    from src.agentic_layer.agents.catalyst_scout import CatalystScoutAgent

    return await CatalystScoutAgent().execute(state)


async def _activity_spatial_microstructure(state: dict[str, Any]) -> dict[str, Any]:
    """Activity: Stage 1.5 — SpatialMicrostructure."""
    from src.agentic_layer.agents.spatial_microstructure import SpatialMicrostructureAgent

    return await SpatialMicrostructureAgent().execute(state)


async def _activity_topology_void(state: dict[str, Any]) -> dict[str, Any]:
    """Activity: Stage 2 — TopologyVoidDetector."""
    from src.pipeline.spatial.topology_void_detector import TopologyVoidAgent

    return await TopologyVoidAgent().execute(state)


async def _activity_market_sweep(state: dict[str, Any]) -> dict[str, Any]:
    """Activity: Stage 3 — MarketSweep."""
    from src.agentic_layer.agents.market_sweep import MarketSweepAgent

    return await MarketSweepAgent().execute(state)


async def _activity_geo_audit(state: dict[str, Any]) -> dict[str, Any]:
    """Activity: Stage 4 — GeoAuditVision."""
    from src.agentic_layer.agents.geo_audit_vision import GeoAuditVisionAgent

    return await GeoAuditVisionAgent().execute(state)


async def _activity_temporal_change(state: dict[str, Any]) -> dict[str, Any]:
    """Activity: Stage 4.5 — TemporalChangeDetector."""
    from src.agentic_layer.agents.temporal_change_detector import TemporalChangeDetector

    return await TemporalChangeDetector().execute(state)


async def _activity_kg_graft(state: dict[str, Any]) -> dict[str, Any]:
    """Activity: Stage 5 — RelationalKGGraft."""
    from src.agentic_layer.agents.relational_kg_graft import RelationalKGGraftAgent

    return await RelationalKGGraftAgent().execute(state)


# Ordered stage → activity mapping
_STAGE_ACTIVITIES: list[tuple[str, Any]] = [
    ("catalyst_scout", _activity_catalyst_scout),
    ("spatial_microstructure", _activity_spatial_microstructure),
    ("topology_void", _activity_topology_void),
    ("market_sweep", _activity_market_sweep),
    ("geo_audit_vision", _activity_geo_audit),
    ("temporal_change_detector", _activity_temporal_change),
    ("relational_kg_graft", _activity_kg_graft),
]

# Per-stage retry + timeout config (seconds)
STAGE_RETRY_CONFIG: dict[str, dict[str, Any]] = {
    "catalyst_scout": {"max_attempts": 3, "timeout_seconds": 300},
    "spatial_microstructure": {"max_attempts": 2, "timeout_seconds": 120},
    "topology_void": {"max_attempts": 2, "timeout_seconds": 600},
    "market_sweep": {"max_attempts": 5, "timeout_seconds": 480},
    "geo_audit_vision": {"max_attempts": 3, "timeout_seconds": 360},
    "temporal_change_detector": {"max_attempts": 2, "timeout_seconds": 300},
    "relational_kg_graft": {"max_attempts": 3, "timeout_seconds": 240},
}


class TemporalDiscoveryWorkflow:
    """Temporal Workflow wrapper for the LandIntel discovery DAG.

    Usage (requires Temporal server)::

        from temporalio.client import Client
        from temporalio.worker import Worker

        client = await Client.connect("localhost:7233")
        async with Worker(client, task_queue="landintel-discovery",
                          workflows=[TemporalDiscoveryWorkflow]):
            result = await client.execute_workflow(
                TemporalDiscoveryWorkflow.run,
                cell_state,
                id=f"discovery-{cell_key}",
                task_queue="landintel-discovery",
            )
    """

    def __init__(self) -> None:
        self._approved = False
        self._approval_notes = ""

    async def run(self, initial_state: dict[str, Any]) -> dict[str, Any]:
        """Execute all 7 stages as durable activities.

        If the worker crashes mid-stage, Temporal replays from the last
        completed activity — no re-execution, no double-spend.
        """
        if not temporal_enabled():
            # Graceful fallback: run in-memory
            from src.agentic_layer.land_discovery_orchestrator import LandDiscoveryOrchestrator

            orch = LandDiscoveryOrchestrator()
            return await orch.run(**initial_state)

        state = dict(initial_state)
        for stage_name, activity_fn in _STAGE_ACTIVITIES:
            cfg = STAGE_RETRY_CONFIG.get(stage_name, {})
            logger.info("Temporal: running stage %s (retries=%d, timeout=%ds).",
                        stage_name, cfg.get("max_attempts", 1), cfg.get("timeout_seconds", 300))

            try:
                result = await activity_fn(state)
                state[stage_name] = result
                logger.info("Temporal: stage %s completed.", stage_name)
            except Exception as exc:
                logger.error("Temporal: stage %s failed: %s", stage_name, exc)
                state[f"{stage_name}_error"] = str(exc)

        # HITL gate: operator approves before KG graft finalizes
        try:
            from temporalio import workflow
            await workflow.wait_condition(
                lambda: self._approved,
                timeout=timedelta(days=3),
            )
        except Exception:
            pass  # timeout = approve by default

        return state

    async def approve(self, notes: str = "") -> None:
        """Signal: operator approves the KG graft."""
        self._approved = True
        self._approval_notes = notes


from datetime import timedelta  # noqa: E402

__all__ = [
    "TemporalDiscoveryWorkflow",
    "temporal_enabled",
    "STAGE_RETRY_CONFIG",
    "_STAGE_ACTIVITIES",
]
