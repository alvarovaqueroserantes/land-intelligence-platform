"""Phase 0 — LandIntel Discovery Orchestrator.

This is the top-level orchestrator for the discovery phase of the new
:class:`src.workflow.SpatialIntelligenceWorkflow`. It owns the lifecycle
of a single :class:`LandIntelRunner.execute` call, attaches telemetry,
and writes the canonical ``04_agentic/maps_candidate_registry.json``.

Three things this module is responsible for that the runner is *not*:
  * Logging the START/END banners that mark the phase boundary in the
    pipeline log.
  * Surfacing the cognitive-failure verdict so the workflow can decide
    whether to short-circuit the Approval Gate (an LLM-down preflight
    has zero approved candidates, no point in prompting the operator).
  * Emitting the structured ``phase.started`` / ``phase.completed`` /
    ``phase.failed`` events consumed by
    :mod:`src.runtime.workflow_telemetry`.
"""
from __future__ import annotations

import time
from typing import Any

from src.agentic_layer.landintel_runner import DiscoveryResult, DiscoverySpec, LandIntelRunner
from src.config.logger import get_logger
from src.config.runtime import RunContext

logger = get_logger("Phase0_Discovery")


class DiscoveryOrchestrator:
    """Phase 0 — wraps :class:`LandIntelRunner` with phase-level concerns."""

    def __init__(self, run_context: RunContext, spec: DiscoverySpec, *, telemetry: Any | None = None):
        self.run_context = run_context
        self.spec = spec
        self.runner = LandIntelRunner(run_context=run_context)
        self.telemetry = telemetry

    def execute(self) -> DiscoveryResult:
        logger.info("=" * 60)
        logger.info("STARTING PHASE 0: landintel DISCOVERY")
        logger.info(
            "Anchor: (%.5f, %.5f) | Radius: %.1fkm | Tiers: %s | Polyglot: %s | MaxCandidates: %d",
            self.spec.anchor_lat,
            self.spec.anchor_lon,
            self.spec.radius_km,
            list(self.spec.tier_schedule_km),
            list(self.spec.polyglot_languages),
            self.spec.max_candidates,
        )
        logger.info("Country code: %s | Inventory fallback: %s | LLM scoring: %s",
                    self.spec.country_code or "auto",
                    self.spec.allow_inventory_fallback,
                    self.spec.allow_llm_scoring)
        logger.info("=" * 60)

        if self.telemetry is not None:
            self.telemetry.emit(
                "phase.started",
                {"phase": "discovery", "spec_fingerprint": self.spec.fingerprint()},
            )

        t_start = time.time()
        try:
            result = self.runner.execute(self.spec)
        except Exception as exc:  # pragma: no cover — runner already wraps exceptions
            elapsed = time.time() - t_start
            if self.telemetry is not None:
                self.telemetry.emit(
                    "phase.failed",
                    {"phase": "discovery", "elapsed_seconds": elapsed, "error": str(exc)},
                )
            logger.exception("Phase 0 raised unexpectedly: %s", exc)
            raise

        elapsed = time.time() - t_start
        # Always reflect the *phase-level* elapsed time, not just the
        # runner's internal measurement. Cache hits should show a
        # near-zero phase time so the user can see the savings.
        result.elapsed_seconds = elapsed

        logger.info(
            "PHASE 0 COMPLETED in %.2fs | Candidates: %d | Plan: %s | Cognitive failure: %s | Cache hit: %s",
            elapsed,
            result.total_candidates,
            result.discovery_plan_status,
            result.cognitive_failure,
            result.cache_hit,
        )
        logger.info("Registry written to: %s", result.registry_path)

        if self.telemetry is not None:
            self.telemetry.emit(
                "phase.completed",
                {
                    "phase": "discovery",
                    "elapsed_seconds": elapsed,
                    "summary": result.to_summary(),
                },
            )

        return result
