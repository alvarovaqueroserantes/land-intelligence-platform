"""SpatialIntelligenceWorkflow — the single unified entrypoint.

This is the *only* class that orchestrates the full LandIntel →
Approval Gate → Pipeline → Tribunal chain. Both the CLI (``python -m
src.pipeline_orchestrator``) and the API (``POST /api/v1/workflows``
and the legacy ``POST /api/v1/pipeline``) compose a
:class:`WorkflowSpec` and call :meth:`SpatialIntelligenceWorkflow.execute`.

Invariants enforced by this layer:

  * LandIntel is invoked **at most once** per workflow execution. The
    Approval Gate consumes that single registry; ``PoiRegistryBuilder``
    consumes the curated subset via ``REOS_MAPS_CANDIDATE_REGISTRY``.

  * The same workflow can be re-entered to resume from a previous run
    (``use_existing_registry``) without paying the discovery cost
    again.

  * Phase 2 (Tribunal) is opt-in (D3); callers must explicitly pass a
    :class:`src.phase2_tribunal.TribunalSpec`. The default CLI flag is
    ``--enable-tribunal`` (off by default).

  * A ``--dry-run`` flag short-circuits after Phase 0 + Approval Gate
    so cost estimation flows work (D6).

Backwards-compatible: the legacy ``SpatialIntelligencePipeline.main()``
remains importable and continues to work for callers that haven't
migrated. It is wrapped by this workflow when invoked through the new
entrypoint, so its Phase-1-only behaviour is preserved.
"""
from __future__ import annotations

import json
import os
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from src.agentic_layer.approval_gate import ApprovalGate, ApprovalGateError, ApprovalSpec
from src.agentic_layer.landintel_runner import DiscoveryResult, DiscoverySpec
from src.config.logger import get_logger
from src.config.runtime import RunContext, build_run_context
from src.phase0_discovery import DiscoveryOrchestrator
from src.phase2_tribunal import TribunalOrchestrator, TribunalResult, TribunalSpec
from src.runtime.circuit_breaker import CircuitBreakerVerdict
from src.runtime.workflow_telemetry import NullTelemetry, WorkflowTelemetry

logger = get_logger("Workflow")


@dataclass(frozen=True)
class AnchorSite:
    lat: float
    lon: float
    label: str | None = None


@dataclass(frozen=True)
class WorkflowSpec:
    """Fully-typed specification for a single end-to-end workflow run.

    The shape is deliberately verbose so that every decision the caller
    makes is auditable. Construct it via :meth:`from_cli_args`,
    :meth:`from_api_payload`, or by hand.
    """

    # Identifying
    city_slug: str
    anchor_site: AnchorSite
    scenario_id: str | None = None

    # Phase 0 — set to None to skip discovery (and rely on
    # ``use_existing_registry`` instead).
    discovery: DiscoverySpec | None = None
    use_existing_registry: Path | None = None

    # Approval Gate (always required so the curated registry exists).
    approval: ApprovalSpec = field(default_factory=ApprovalSpec)

    # Phase 1
    pipeline_mode: str = "anchored_single_site"
    pipeline_radius_km: float = 50.0
    provider_overrides: dict[str, Any] | None = None
    skip_monte_carlo: bool = False

    # Phase 2
    tribunal: TribunalSpec | None = None

    # Lifecycle knobs
    dry_run: bool = False
    storage_mode: str = "versioned"
    run_id: str | None = None
    metric_crs_override: str | None = None
    cache_policy: str | None = None
    topology_mode: str | None = None
    distance_backend: str | None = None
    thread_profile: str | None = None
    preflight_policy: str | None = None
    benchmark_output: str | None = None
    anchor_poi_id: str | None = None


@dataclass
class WorkflowResult:
    """End-to-end run summary."""

    run_ref: str
    run_dir: Path
    discovery: DiscoveryResult | None = None
    approval_summary: dict[str, Any] | None = None
    circuit_breaker: CircuitBreakerVerdict | None = None
    pipeline_completed: bool = False
    pipeline_summary: dict[str, Any] | None = None
    tribunal: TribunalResult | None = None
    dry_run: bool = False
    total_seconds: float = 0.0
    success: bool = True
    error: str | None = None

    def to_summary(self) -> dict[str, Any]:
        return {
            "run_ref": self.run_ref,
            "run_dir": str(self.run_dir),
            "success": bool(self.success),
            "dry_run": bool(self.dry_run),
            "total_seconds": float(round(self.total_seconds, 3)),
            "discovery": self.discovery.to_summary() if self.discovery else None,
            "approval": self.approval_summary,
            "circuit_breaker": self.circuit_breaker.to_dict() if self.circuit_breaker else None,
            "pipeline_completed": bool(self.pipeline_completed),
            "pipeline_summary": self.pipeline_summary,
            "tribunal": self.tribunal.to_summary() if self.tribunal else None,
            "error": self.error,
        }


# ── Workflow ────────────────────────────────────────────────────────────


class SpatialIntelligenceWorkflow:
    """Compose Phase 0 + Approval Gate + Phase 1 + Phase 2 into one call.

    Lifecycle (each step writes to ``run_dir`` artifacts):

        1. Build / reuse RunContext.
        2. Phase 0 — discover candidates (skippable).
        3. Approval Gate — curate the approved subset.
        4. Phase 1 — spatial intelligence pipeline.
        5. Cognitive Circuit Breaker — between 1.3 and 1.4.
        6. Phase 2 — tribunal deliberation (opt-in).

    Note: ``--dry-run`` returns after step 3.
    """

    def __init__(self, spec: WorkflowSpec):
        self.spec = spec
        self.run_context = self._build_run_context()
        self.telemetry: Any = self._build_telemetry()

    # ── Setup helpers ─────────────────────────────────────────────────

    def _build_run_context(self) -> RunContext:
        rc = build_run_context(
            city_name=self.spec.city_slug,
            storage_mode=self.spec.storage_mode,  # type: ignore[arg-type]
            run_id=self.spec.run_id,
            metric_crs_override=self.spec.metric_crs_override,
            cache_policy=self.spec.cache_policy,
            topology_mode=self.spec.topology_mode,
            distance_backend=self.spec.distance_backend,
            thread_profile=self.spec.thread_profile,
            preflight_policy=self.spec.preflight_policy,
            benchmark_output=self.spec.benchmark_output,
            anchor_site=(
                (self.spec.anchor_site.lat, self.spec.anchor_site.lon)
                if self.spec.anchor_site
                else None
            ),
            anchor_label=self.spec.anchor_site.label if self.spec.anchor_site else None,
            anchor_radius_km=self.spec.pipeline_radius_km,
            anchor_poi_id=self.spec.anchor_poi_id,
            scenario_key=self.spec.scenario_id,
            provider_overrides=self.spec.provider_overrides,
        )
        rc.create_dirs()
        return rc

    def _build_telemetry(self):
        log_path = self.run_context.logs_dir / "workflow.jsonl"
        return WorkflowTelemetry(log_path=log_path, run_ref=self.run_context.run_ref)

    # ── Public entry point ────────────────────────────────────────────

    def execute(self) -> WorkflowResult:
        t_start = time.time()
        result = WorkflowResult(
            run_ref=self.run_context.run_ref,
            run_dir=self.run_context.run_dir,
            dry_run=self.spec.dry_run,
        )
        self.telemetry.emit(
            "workflow.started",
            {
                "city_slug": self.spec.city_slug,
                "anchor": asdict(self.spec.anchor_site),
                "tribunal_enabled": self.spec.tribunal is not None,
                "dry_run": self.spec.dry_run,
            },
        )
        try:
            self._run(result)
            result.success = True
        except Exception as exc:
            logger.exception("Workflow failed: %s", exc)
            result.success = False
            result.error = str(exc)
            self.telemetry.emit(
                "workflow.failed",
                {"error": str(exc), "stage": "execute"},
            )
        finally:
            result.total_seconds = time.time() - t_start
            self.telemetry.emit("workflow.completed", result.to_summary())
        return result

    # ── Implementation ────────────────────────────────────────────────

    def _run(self, result: WorkflowResult) -> None:
        # ── Step 1 · Phase 0 (or skip) ────────────────────────────────
        source_registry = self._run_phase_0(result)

        # ── Step 2 · Approval Gate ────────────────────────────────────
        approval_result = self._run_approval_gate(source_registry)
        result.approval_summary = approval_result.to_summary()

        # Make the approved registry visible to PoiRegistryBuilder.
        # This is a process-level env var so the in-process pipeline
        # subclass sees it; the API spawn injects the same var on the
        # subprocess command line.
        os.environ["REOS_MAPS_CANDIDATE_REGISTRY"] = str(approval_result.approved_registry_path)

        # Cross-run KG accumulation: promote the approved candidates into the
        # persistent knowledge graph so discoveries accumulate across runs (the
        # autonomous swarm's purpose). Deterministic UUID5 MERGEs re-discovered
        # facilities onto existing nodes. Fire-and-forget + flag-gated
        # (REOS_KG_CROSS_RUN_WRITEBACK); never breaks a run.
        try:
            from src.agentic_layer.services.kg_candidate_writeback import (
                promote_registry_to_kg,
                writeback_enabled,
            )

            if writeback_enabled():
                wb = promote_registry_to_kg(
                    approval_result.approved_registry_path,
                    str(self.run_context.run_ref),
                )
                self.telemetry.emit("kg.writeback", wb)
        except Exception as exc:  # noqa: BLE001 — accumulation must never break a run
            logger.warning("Cross-run KG writeback skipped: %s", exc)

        if self.spec.dry_run:
            logger.info(
                "Dry-run: exiting after Approval Gate (%d approved). Pipeline + Tribunal skipped.",
                approval_result.approved_count,
            )
            return

        # ── Step 3 · Phase 1 (pipeline) ───────────────────────────────
        self._run_phase_1(result)

        # ── Step 4 · Phase 2 (tribunal, opt-in) ───────────────────────
        if self.spec.tribunal is not None and result.pipeline_completed:
            self._run_phase_2(result)

    def _run_phase_0(self, result: WorkflowResult) -> Path:
        if self.spec.use_existing_registry is not None:
            existing = Path(self.spec.use_existing_registry)
            if not existing.exists():
                raise FileNotFoundError(
                    f"WorkflowSpec.use_existing_registry points at {existing} but the "
                    "file does not exist."
                )
            logger.info("Skipping Phase 0; using existing registry at %s", existing)
            return existing

        if self.spec.discovery is None:
            raise RuntimeError(
                "WorkflowSpec must provide either `discovery` (to run Phase 0) "
                "or `use_existing_registry` (to skip it)."
            )

        orchestrator = DiscoveryOrchestrator(
            run_context=self.run_context,
            spec=self.spec.discovery,
            telemetry=self.telemetry,
        )
        discovery_result = orchestrator.execute()
        result.discovery = discovery_result

        if discovery_result.cognitive_failure and not self.spec.dry_run:
            logger.critical(
                "Phase 0 returned cognitive_failure=True. Workflow will let the "
                "Approval Gate decide whether to proceed (likely it will refuse)."
            )

        return discovery_result.registry_path

    def _run_approval_gate(self, source_registry: Path):
        gate = ApprovalGate(
            run_context=self.run_context,
            source_registry=source_registry,
            telemetry=self.telemetry,
        )
        try:
            return gate.apply(self.spec.approval)
        except ApprovalGateError:
            raise

    def _run_phase_1(self, result: WorkflowResult) -> None:
        """Run the legacy ``SpatialIntelligencePipeline`` in-process.

        We deliberately import inside the method to avoid a circular
        import (``pipeline_orchestrator`` imports the workflow once we
        rewire its ``main`` function in the next edit).
        """
        from src.pipeline_orchestrator import SpatialIntelligencePipeline

        # Apply the Monte Carlo skip via the config flag the existing
        # pipeline already reads. Keep the previous value so we can
        # restore it after the run.
        from src.config.settings import config

        prior_monte_carlo = bool(config.Runtime.ENABLE_MONTE_CARLO)
        if self.spec.skip_monte_carlo:
            config.Runtime.ENABLE_MONTE_CARLO = False

        self.telemetry.emit("phase.started", {"phase": "pipeline"})
        t_start = time.time()
        try:
            pipeline = SpatialIntelligencePipeline(
                run_context=self.run_context,
                anchor_site=(
                    (self.spec.anchor_site.lat, self.spec.anchor_site.lon)
                    if self.spec.anchor_site
                    else None
                ),
                anchor_poi_id=self.spec.anchor_poi_id,
            )
            pipeline.run_pipeline()
            result.pipeline_completed = True
            result.pipeline_summary = {
                "master_plan": str(
                    self.run_context.processed_dir / "site_selection_master_plan.json"
                ),
                "business_case_projection": str(
                    self.run_context.processed_dir / "business_case_projection.json"
                ),
                "dcf_analysis": str(self.run_context.processed_dir / "dcf_analysis.json"),
                "cache_keys": pipeline.cache_keys,
            }
            self.telemetry.emit(
                "phase.completed",
                {
                    "phase": "pipeline",
                    "elapsed_seconds": time.time() - t_start,
                    **(result.pipeline_summary or {}),
                },
            )
        except Exception as exc:
            self.telemetry.emit(
                "phase.failed",
                {"phase": "pipeline", "elapsed_seconds": time.time() - t_start, "error": str(exc)},
            )
            raise
        finally:
            if self.spec.skip_monte_carlo:
                config.Runtime.ENABLE_MONTE_CARLO = prior_monte_carlo

    def _run_phase_2(self, result: WorkflowResult) -> None:
        assert self.spec.tribunal is not None
        orchestrator = TribunalOrchestrator(
            run_context=self.run_context,
            spec=self.spec.tribunal,
            pipeline_result_summary=result.pipeline_summary or {},
            telemetry=self.telemetry,
        )
        result.tribunal = orchestrator.execute()


# ── Convenience builders for CLI / API integration ──────────────────────


def build_workflow_spec_from_cli(args, *, discovery_plan: dict[str, Any] | None = None) -> WorkflowSpec:
    """Construct a WorkflowSpec from parsed argparse args.

    Centralising this here keeps the CLI ``main`` thin and avoids
    duplicating argument-to-spec mapping in tests.
    """
    from src.agentic_layer.approval_gate import ApprovalMode

    anchor_site = AnchorSite(
        lat=float(args.anchor_site[0]),
        lon=float(args.anchor_site[1]),
        label=args.anchor_label,
    )
    use_existing = Path(args.use_approved_registry).resolve() if getattr(args, "use_approved_registry", None) else None

    discovery_spec: DiscoverySpec | None
    if getattr(args, "skip_discovery", False) or use_existing is not None:
        discovery_spec = None
    else:
        discovery_spec = DiscoverySpec.from_env(
            anchor_lat=anchor_site.lat,
            anchor_lon=anchor_site.lon,
            radius_km=getattr(args, "anchor_radius_km", None),
            discovery_plan=discovery_plan,
        )

    mode = ApprovalMode(getattr(args, "approval_mode", "auto_approve_all"))
    manifest = getattr(args, "approval_manifest", None)
    if mode == ApprovalMode.MANIFEST:
        if not manifest:
            raise ValueError("--approval-manifest is required when --approval-mode=manifest.")
        approval = ApprovalSpec.from_manifest(
            Path(manifest),
            minimum_approved=int(getattr(args, "minimum_approved", 1)),
        )
    elif mode == ApprovalMode.INTERACTIVE_CLI:
        approval = ApprovalSpec.interactive(
            minimum_approved=int(getattr(args, "minimum_approved", 1)),
        )
    elif mode == ApprovalMode.API_CALLBACK:
        approval = ApprovalSpec.api_callback(
            timeout_seconds=int(getattr(args, "approval_callback_timeout", 1800)),
            minimum_approved=int(getattr(args, "minimum_approved", 1)),
        )
    else:
        approval = ApprovalSpec.auto_approve_all(
            minimum_approved=int(getattr(args, "minimum_approved", 1)),
            per_category_quotas=dict(getattr(args, "per_category_quotas", {}) or {}),
            global_safety_ceiling=getattr(args, "global_safety_ceiling", None),
            quota_strategy=getattr(args, "quota_strategy", "fill_down"),
            anchor_poi_id=getattr(args, "anchor_poi_id", None),
        )

    tribunal_spec: TribunalSpec | None = None
    if getattr(args, "enable_tribunal", False):
        tribunal_spec = TribunalSpec(
            specialists=tuple(
                getattr(args, "tribunal_specialists", None)
                or ("regulatory", "environmental", "community", "contract")
            ),
            ensemble_runs=int(getattr(args, "tribunal_ensemble_runs", 5)),
        )

    provider_overrides: dict[str, Any] | None = None
    if getattr(args, "provider_overrides_json", None):
        from src.pipeline_orchestrator import _load_provider_overrides

        provider_overrides = _load_provider_overrides(args.provider_overrides_json)

    return WorkflowSpec(
        city_slug=getattr(args, "city", None) or getattr(args, "city_slug", None) or "anchored_run",
        scenario_id=getattr(args, "scenario_id", None),
        anchor_site=anchor_site,
        discovery=discovery_spec,
        use_existing_registry=use_existing,
        approval=approval,
        pipeline_mode=("anchored_single_site" if anchor_site else "macro_discovery"),
        pipeline_radius_km=float(getattr(args, "anchor_radius_km", None) or 50.0),
        provider_overrides=provider_overrides,
        skip_monte_carlo=bool(getattr(args, "skip_monte_carlo", False)),
        tribunal=tribunal_spec,
        dry_run=bool(getattr(args, "dry_run", False)),
        storage_mode=getattr(args, "storage_mode", "versioned"),
        run_id=getattr(args, "run_id", None),
        metric_crs_override=getattr(args, "metric_crs_override", None),
        cache_policy=getattr(args, "cache_policy", None),
        topology_mode=getattr(args, "topology_mode", None),
        distance_backend=getattr(args, "distance_backend", None),
        thread_profile=getattr(args, "thread_profile", None),
        preflight_policy=getattr(args, "preflight_policy", None),
        benchmark_output=getattr(args, "benchmark_output", None),
        anchor_poi_id=getattr(args, "anchor_poi_id", None),
    )
