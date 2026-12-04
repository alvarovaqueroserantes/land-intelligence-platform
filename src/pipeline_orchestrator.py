"""
Phase 1 master orchestrator with scenario-aware runtime context and CLI.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
import time

from src.business_case.projector import BusinessCaseProjector
from src.config.acceleration import get_acceleration_profile
from src.config.cache_manager import StageCacheManager, write_artifact_manifest
from src.config.logger import RunStatusTracker, get_logger, initialize_run_logging
from src.config.performance import (
    PipelineProgressEstimator,
    StageTelemetryRecorder,
    TerminalProgressRenderer,
    collect_machine_preflight,
    prepare_machine_defaults,
    resolve_stage_thread_budget,
    stage_thread_budget,
    summarize_bottlenecks,
    validate_preflight,
)
from src.config.runtime import RunContext, build_run_context, materialize_legacy_outputs, validate_overwrite_request
from src.config.settings import config
from src.heuristics.site_selector import ALNSSiteSelector
from src.heuristics.monte_carlo_engine import MonteCarloSensitivityEngine
from src.neural_graphs.gat_encoder import SpatialFinancialEncoder
from src.runtime.halo.scheduler import build_pipeline_dag
from src.spatial_metric.graph_extractor import TopologyExtractor
from src.spatial_metric.tensor_projector import SpatialTensorProjector
from src.topology.filtration_engine import WitnessTopologyEngine


logger = get_logger("Phase1_Orchestrator")


def parse_anchor_site(value: str) -> tuple[float, float]:
    parts = [part.strip() for part in value.split(",")]
    if len(parts) != 2:
        raise argparse.ArgumentTypeError("Anchor site must be formatted as 'lat,lon'.")
    try:
        lat = float(parts[0])
        lon = float(parts[1])
    except ValueError as exc:
        raise argparse.ArgumentTypeError("Anchor site coordinates must be numeric.") from exc
    if not (-90.0 <= lat <= 90.0):
        raise argparse.ArgumentTypeError("Anchor latitude must be between -90 and 90.")
    if not (-180.0 <= lon <= 180.0):
        raise argparse.ArgumentTypeError("Anchor longitude must be between -180 and 180.")
    return (lat, lon)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run the Platform LandIntel workflow. By default this executes "
            "Phase 0 (LandIntel Discovery) → Approval Gate (auto-approve-all) → "
            "Phase 1 (Spatial Pipeline). Tribunal deliberation is opt-in via "
            "--enable-tribunal. Use --dry-run to exit after the Approval Gate."
        )
    )
    parser.add_argument("--city", default=None, help="Human-readable city label, e.g. 'Sevilla, Spain'.")
    parser.add_argument(
        "--storage-mode",
        choices=("versioned", "overwrite"),
        default="versioned",
        help="Choose between timestamped runs or overwrite mode.",
    )
    parser.add_argument("--run-id", default=None, help="Optional explicit run identifier for versioned mode.")
    parser.add_argument("--network-type", default=None, help="Override the OSMnx network type.")
    parser.add_argument(
        "--metric-crs-override",
        default=None,
        help="Optional CRS override (e.g. EPSG:32648). If omitted, UTM is auto-resolved.",
    )
    parser.add_argument("--cache-policy", choices=("reuse", "refresh", "off"), default=None)
    parser.add_argument("--topology-mode", choices=("landmark_witness", "dense_legacy"), default=None)
    parser.add_argument("--distance-backend", choices=("mssp_sparse", "dense_legacy"), default=None)
    parser.add_argument("--thread-profile", choices=("auto", "8", "10", "12", "16"), default=None)
    parser.add_argument("--preflight-policy", choices=("warn", "strict", "off"), default=None)
    parser.add_argument("--benchmark-output", default=None, help="Optional path for benchmark metrics JSON.")
    parser.add_argument(
        "--anchor-site",
        type=parse_anchor_site,
        default=None,
        help="Optional exact WGS84 anchor coordinate formatted as 'lat,lon'.",
    )
    parser.add_argument("--anchor-label", default=None, help="Optional operator-facing label for the anchored site.")
    parser.add_argument(
        "--anchor-radius-km",
        type=float,
        default=None,
        help="Optional discovery radius for anchored single-site runs.",
    )
    parser.add_argument("--anchor-poi-id", default=None, help="Optional POI registry source_id to use as the fixed Phase 0 anchor (e.g. uml:PO0000000001).")
    parser.add_argument("--scenario-id", default=None, help="Optional scenario registry key for this run.")
    parser.add_argument(
        "--provider-overrides-json",
        default=None,
        help=(
            "Optional provider overrides. Accepts either an inline JSON object or a path "
            "to a .json file (TD-016). When the value ends in '.json' AND the path exists, "
            "the file is read and parsed; otherwise the value is parsed as inline JSON."
        ),
    )
    # ── New flags for the SpatialIntelligenceWorkflow entrypoint ─────────
    parser.add_argument(
        "--use-approved-registry",
        default=None,
        help=(
            "Path to an existing approved_candidate_registry.json. When provided, "
            "Phase 0 (discovery) is skipped and the curated registry is fed directly "
            "to the Approval Gate. Use this for reproducible audit runs."
        ),
    )
    parser.add_argument(
        "--skip-discovery",
        action="store_true",
        help="Alias for --use-approved-registry semantics (must also supply --use-approved-registry).",
    )
    parser.add_argument(
        "--approval-mode",
        choices=("auto_approve_all", "manifest", "interactive_cli", "api_callback"),
        default="auto_approve_all",
        help=(
            "How candidates from Phase 0 become the approved subset consumed by "
            "Phase 1. Default 'auto_approve_all' preserves the current CLI behaviour."
        ),
    )
    parser.add_argument(
        "--approval-manifest",
        default=None,
        help="Path to {'approved_ids':[...], 'rejected_ids':[...]} JSON (manifest mode).",
    )
    parser.add_argument(
        "--approval-callback-timeout",
        type=int,
        default=1800,
        help="Seconds to wait for a UI finalize callback (api_callback mode).",
    )
    parser.add_argument(
        "--minimum-approved",
        type=int,
        default=1,
        help="Minimum number of approved candidates required to proceed to Phase 1.",
    )
    parser.add_argument(
        "--skip-monte-carlo",
        action="store_true",
        help="Skip Sub-Phase 1.6 (Monte Carlo Sensitivity Frontier).",
    )
    parser.add_argument(
        "--enable-tribunal",
        action="store_true",
        help="Run Phase 2 (Tribunal Deliberation) after a successful pipeline.",
    )
    parser.add_argument(
        "--tribunal-ensemble-runs",
        type=int,
        default=5,
        help="Number of ensemble runs for the Tribunal (default 5).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help=(
            "Exit after Phase 0 + Approval Gate without running Phase 1 or 2. "
            "Useful for cost estimation and quick discovery sanity checks."
        ),
    )
    parser.add_argument(
        "--legacy-pipeline-only",
        action="store_true",
        help=(
            "DEPRECATED. Skip the workflow entrypoint and run only the historical "
            "Phase 1 pipeline. Kept for one release cycle for callers that haven't "
            "migrated. The new default goes through SpatialIntelligenceWorkflow."
        ),
    )
    # ── Production-readiness flags (W3 + W11 + W5) ───────────────────────
    parser.add_argument(
        "--deployment-manifest",
        default=None,
        help=(
            "Path to a deployment-manifest YAML (config/deployments/*.yaml). "
            "Populates anchor radius, per-category quotas, language profile, "
            "financing terms and objective mode. Explicit CLI flags override "
            "manifest values."
        ),
    )
    parser.add_argument(
        "--objective-mode",
        choices=("asset_first", "heat_first", "balanced"),
        default=None,
        help=(
            "Site-selector objective mode. 'asset_first' = today's behaviour "
            "(anchor near asset density); 'heat_first' = anchor near demand "
            "clusters (W11 reversal); 'balanced' (default) = mixed."
        ),
    )
    parser.add_argument(
        "--per-category-quota",
        default=None,
        help=(
            "Per-category candidate quotas in the Approval Gate (W5), e.g. "
            "'industrial_land=60,residential_land=30,commercial_land=40'. "
            "Overrides deployment manifest."
        ),
    )
    parser.add_argument(
        "--exclude-non-anchor-asset",
        action="store_true",
        help=(
            "W19 / operator comment #1a — restrict the supply to the anchor "
            "parcel's primary asset class only; surrounding primary parcels are "
            "routed to supplemental_candidates instead of feeding the optimizer. "
            "Useful when the operator can only acquire one anchor parcel."
        ),
    )
    args = parser.parse_args(argv)
    # Propagate the exclusivity flag to the env so PoiRegistryBuilder picks it up.
    if getattr(args, "exclude_non_anchor_asset", False):
        import os
        os.environ["REOS_EXCLUDE_NON_ANCHOR_ASSET"] = "1"
    return _resolve_manifest_overrides(args)


def _parse_quota_string(raw: str | None) -> dict[str, int]:
    if not raw:
        return {}
    out: dict[str, int] = {}
    for chunk in raw.split(","):
        chunk = chunk.strip()
        if not chunk:
            continue
        if "=" not in chunk:
            raise argparse.ArgumentTypeError(
                f"Invalid --per-category-quota fragment {chunk!r}; expected '<cat>=<int>'."
            )
        key, value = chunk.split("=", 1)
        try:
            out[key.strip()] = int(value.strip())
        except ValueError as exc:
            raise argparse.ArgumentTypeError(
                f"Invalid quota value for {key!r}: {value!r}"
            ) from exc
    return out


def _resolve_manifest_overrides(args: argparse.Namespace) -> argparse.Namespace:
    """Apply deployment-manifest values into the CLI namespace.

    Resolution: explicit CLI flag > manifest value > argparse default.
    Manifest is opt-in (no flag = no change).
    """
    args.per_category_quotas = _parse_quota_string(getattr(args, "per_category_quota", None))
    args.deployment_manifest_obj = None
    manifest_path = getattr(args, "deployment_manifest", None)
    if not manifest_path:
        return args
    from src.config.deployment_manifest import load_manifest, validate_manifest_against_schema
    import yaml
    manifest = load_manifest(manifest_path)
    # Best-effort validation
    try:
        raw = yaml.safe_load(Path(manifest_path).read_text(encoding="utf-8"))
        errors = validate_manifest_against_schema(raw)
        for err in errors:
            if err.startswith("[info]") or err.startswith("[warn]"):
                continue
            raise argparse.ArgumentTypeError(f"deployment manifest validation error: {err}")
    except Exception:
        # Validation is best-effort; parse errors fall through to load_manifest
        pass
    args.deployment_manifest_obj = manifest
    # Apply manifest defaults only where the CLI did not specify
    if args.anchor_radius_km is None:
        args.anchor_radius_km = manifest.anchor_radius_km
    if args.anchor_poi_id is None and manifest.primary_anchor() is not None:
        primary = manifest.primary_anchor()
        if primary.id:
            args.anchor_poi_id = primary.id
        if args.anchor_site is None:
            args.anchor_site = (primary.lat, primary.lon)
    if args.objective_mode is None:
        args.objective_mode = manifest.objective_mode
    if not args.per_category_quotas:
        args.per_category_quotas = dict(manifest.discovery.per_category_quotas)
    # Pull quota_strategy from the manifest (default "fill_down" if absent).
    # The CLI doesn't expose `--quota-strategy` directly today, so the
    # manifest is the single source of truth.
    if not getattr(args, "quota_strategy", None):
        args.quota_strategy = str(getattr(manifest.discovery, "quota_strategy", "fill_down"))
    # P6 — Plumb quotas + strategy into the LandIntel agent via env vars
    # so `_qualify_all_candidates_concurrent` can drop strict-zero-quota
    # candidates BEFORE they consume LLM tokens. Env-var plumbing
    # mirrors the existing REOS_* convention and keeps the constructor
    # signature stable.
    if args.per_category_quotas:
        os.environ["REOS_PER_CATEGORY_QUOTAS_JSON"] = json.dumps(
            args.per_category_quotas, ensure_ascii=True
        )
    if args.quota_strategy:
        os.environ["REOS_QUOTA_STRATEGY"] = str(args.quota_strategy)
    return args


def _load_provider_overrides(value: str | None) -> dict | None:
    """TD-016 — accept either a `.json` file path or an inline JSON string.

    Returns ``None`` when no value was supplied so the caller can keep
    backward-compatible behavior. Raises ``ValueError`` (caught by argparse
    callers as a CLI error) on malformed JSON.
    """
    if not value:
        return None
    candidate = value.strip()
    if candidate.endswith(".json"):
        path = Path(candidate)
        if path.is_file():
            return json.loads(path.read_text(encoding="utf-8"))
    return json.loads(candidate)


class SpatialIntelligencePipeline:
    def __init__(
        self,
        run_context: RunContext,
        *,
        anchor_site: tuple[float, float] | None = None,
        anchor_poi_id: str | None = None,
    ):
        self.run_context = run_context
        self.anchor_site = anchor_site
        self.anchor_poi_id = anchor_poi_id
        self.acceleration_profile = get_acceleration_profile()
        self.cache_manager = StageCacheManager(policy=run_context.cache_policy)
        self.extractor = TopologyExtractor(run_context=run_context, cache_manager=self.cache_manager)
        self.projector = SpatialTensorProjector(run_context=run_context, cache_manager=self.cache_manager)
        self.tda_engine = WitnessTopologyEngine(
            run_context=run_context,
            anchor_poi_id=anchor_poi_id,
            anchor_site=anchor_site,
        )
        self.gnn_encoder = SpatialFinancialEncoder(run_context=run_context)
        self.heuristic_selector = ALNSSiteSelector(
            run_context=run_context,
            num_facilities=9,
            coverage_radius_m=25000.0,
            anchor_site=anchor_site,
            anchor_poi_id=anchor_poi_id,
        )
        self.business_case_projector = BusinessCaseProjector(run_context=run_context)
        self.monte_carlo_engine = MonteCarloSensitivityEngine(
            run_context=run_context,
            simulations=config.Runtime.MONTE_CARLO_SIMULATIONS,
        )
        self.status_tracker = RunStatusTracker(run_context=run_context)
        self.preflight = collect_machine_preflight(run_context.root_dir)
        self.stage_telemetry = StageTelemetryRecorder()
        self.progress_estimator = PipelineProgressEstimator(
            scenario_dir=run_context.scenario_dir,
            current_run_ref=run_context.run_ref,
        )
        self.progress_renderer = TerminalProgressRenderer(estimator=self.progress_estimator)
        self.cache_keys: dict[str, str | None] = {}
        self.materialization_modes: dict[str, str] = {}
        self.status_tracker.extra["accelerator"] = self.acceleration_profile.to_metadata()
        self.status_tracker.extra["preflight"] = self.preflight
        self.status_tracker.extra["distance_backend"] = self.run_context.distance_backend
        if self.anchor_site:
            self.status_tracker.extra["anchor_site"] = {
                "lat": float(self.anchor_site[0]),
                "lon": float(self.anchor_site[1]),
            }
        if self.run_context.anchor_label:
            self.status_tracker.extra["anchor_label"] = self.run_context.anchor_label
        self.status_tracker.extra["anchor_radius_km"] = float(self.run_context.anchor_radius_km)
        if self.run_context.scenario_key:
            self.status_tracker.extra["scenario_id"] = self.run_context.scenario_key
        if self.run_context.provider_overrides:
            self.status_tracker.extra["provider_overrides"] = self.run_context.provider_overrides
        if self.anchor_poi_id:
            self.status_tracker.extra["anchor_poi_id"] = self.anchor_poi_id
        self.current_stage = "Initializing pipeline"
        self.current_progress = 0

    def _sync_runtime_status(self) -> None:
        self.status_tracker.extra.update(self.progress_estimator.status_payload())

    def _mark_stage(self, progress_pct: int, current_stage: str, *, metric_crs: str | None = None) -> None:
        self.current_stage = current_stage
        self.current_progress = progress_pct
        self._sync_runtime_status()
        if self.status_tracker.started_at is None:
            self.status_tracker.start(current_stage=current_stage, progress_pct=progress_pct)
            return
        self.status_tracker.update(
            progress_pct=progress_pct,
            current_stage=current_stage,
            metric_crs=metric_crs,
        )

    def run_pipeline(self) -> None:
        selected_python = os.environ.get("REOS_SELECTED_PYTHON")
        selected_torch_version = os.environ.get("REOS_SELECTED_TORCH_VERSION")
        selected_torch_cuda_version = os.environ.get("REOS_SELECTED_TORCH_CUDA_VERSION")
        selected_cuda_available = os.environ.get("REOS_SELECTED_CUDA_AVAILABLE")
        selected_cuda_device = os.environ.get("REOS_SELECTED_CUDA_DEVICE")
        machine_prep_raw = os.environ.get("REOS_MACHINE_PREP")
        machine_prep = None
        if machine_prep_raw:
            try:
                machine_prep = json.loads(machine_prep_raw)
            except json.JSONDecodeError:
                machine_prep = {"attempted": True, "applied": False, "reason": "invalid_payload"}

        logger.info("=" * 60)
        logger.info("STARTING landintel SPATIAL INTELLIGENCE PIPELINE (PHASE 1)")
        if self.run_context.anchor_site:
            logger.info(
                "Site: %s | Scenario Bucket: %s | Run Ref: %s | Storage: %s",
                self.run_context.anchor_label or "Anchored site",
                self.run_context.city_name,
                self.run_context.run_ref,
                self.run_context.storage_mode,
            )
        else:
            logger.info("City: %s | Run Ref: %s | Storage: %s", self.run_context.city_name, self.run_context.run_ref, self.run_context.storage_mode)
        if selected_python:
            logger.info(
                "Launch runtime probe: python=%s | torch=%s | torch_cuda=%s | probe_cuda=%s | probe_device=%s",
                selected_python,
                selected_torch_version or "unknown",
                selected_torch_cuda_version or "none",
                selected_cuda_available or "0",
                selected_cuda_device or "n/a",
            )
        logger.info("Acceleration profile: %s", self.acceleration_profile.summary())
        if machine_prep:
            logger.info("Machine prep: attempted=%s | applied=%s | reason=%s", machine_prep.get("attempted"), machine_prep.get("applied"), machine_prep.get("reason"))
            self.status_tracker.extra["machine_prep"] = machine_prep
        if self.preflight.get("warnings"):
            logger.warning("Machine preflight warnings: %s", " | ".join(self.preflight["warnings"]))
        logger.info("=" * 60)

        start_time = time.time()
        self.progress_renderer.start()

        try:
            validate_preflight(self.preflight, self.run_context.preflight_policy)
            self.progress_estimator.start_stage("initialization", "Initializing pipeline")
            self._mark_stage(0, "Initializing pipeline")

            logger.info(">>> Sub-Phase 1.1A: Extracting Non-Euclidean Road Topology")
            self.progress_estimator.start_stage("extraction", "Sub-Phase 1.1A: Extracting Non-Euclidean Road Topology")
            self.stage_telemetry.start("extraction", extra={"thread_budget": self.run_context.thread_profile})
            t0 = time.time()
            with stage_thread_budget("extraction", self.run_context.thread_profile) as budget:
                self.extractor.execute()
            self.cache_keys["raw_topology"] = self.extractor.cache_key
            self.stage_telemetry.finish(
                "extraction",
                extra={"cache_hit": self.extractor.cache_hit, "effective_threads": budget},
            )
            self.progress_estimator.complete_stage("extraction")
            self._mark_stage(10, "Sub-Phase 1.1A completed")
            logger.info("Sub-Phase 1.1A Completed in %.2f seconds.\n", time.time() - t0)

            logger.info(">>> Sub-Phase 1.1B: Constructing Metric Distance Space")
            self.progress_estimator.start_stage("projection", "Sub-Phase 1.1B: Constructing Metric Distance Space")
            self.stage_telemetry.start("projection", extra={"thread_budget": self.run_context.thread_profile})
            t0 = time.time()
            with stage_thread_budget("projection", self.run_context.thread_profile) as budget:
                self.projector.execute()
            self.cache_keys["metric_projection"] = self.projector.cache_key
            self.stage_telemetry.finish(
                "projection",
                extra={
                    "cache_hit": self.projector.cache_hit,
                    "effective_threads": budget,
                    "distance_backend": self.run_context.distance_backend,
                    "apsp_block_rows": self.projector.apsp_block_rows,
                    "source_count": self.projector.source_count,
                    "poi_count": self.projector.poi_count,
                    "port_count": self.projector.port_count,
                    "landmark_count": self.projector.landmark_count,
                    "bundle_size_bytes": self.projector.bundle_size_bytes,
                },
            )
            self.progress_estimator.complete_stage("projection")
            metric_crs = getattr(self.projector, "metric_crs", None) or getattr(self.tda_engine, "metric_crs", None)
            self._mark_stage(30, "Sub-Phase 1.1B completed", metric_crs=metric_crs)
            logger.info("Sub-Phase 1.1B Completed in %.2f seconds.\n", time.time() - t0)

            logger.info(">>> Sub-Phase 1.2: TDA & Witness Complexes")
            self.progress_estimator.start_stage("topology", "Sub-Phase 1.2: TDA & Witness Complexes")
            self.stage_telemetry.start("topology", extra={"thread_budget": self.run_context.thread_profile})
            t0 = time.time()
            with stage_thread_budget("topology", self.run_context.thread_profile) as budget:
                self.tda_engine.execute()
            self.stage_telemetry.finish(
                "topology",
                extra={
                    "effective_threads": budget,
                    "topology_mode": self.run_context.topology_mode,
                    "landmark_count": self.tda_engine.execution_backend.get("landmark_count"),
                },
            )
            self.progress_estimator.complete_stage("topology")
            metric_crs = getattr(self.tda_engine, "metric_crs", None) or getattr(self.projector, "metric_crs", None)
            self._mark_stage(55, "Sub-Phase 1.2 completed", metric_crs=metric_crs)
            logger.info("Sub-Phase 1.2 Completed in %.2f seconds.\n", time.time() - t0)

            logger.info(">>> Sub-Phase 1.3: Neural Graph Attention (GATv2)")
            self.progress_estimator.start_stage("gnn", "Sub-Phase 1.3: Neural Graph Attention (GATv2)")
            self.stage_telemetry.start("gnn", extra={"thread_budget": self.run_context.thread_profile})
            t0 = time.time()
            with stage_thread_budget("gnn", self.run_context.thread_profile) as budget:
                self.gnn_encoder.execute()
            self.cache_keys["client_snapping"] = self.gnn_encoder.dataset_builder.cache_key
            self.stage_telemetry.finish(
                "gnn",
                extra={
                    "effective_threads": budget,
                    "cache_hit": self.gnn_encoder.dataset_builder.cache_hit,
                    "accelerator": self.gnn_encoder.execution_metadata,
                },
            )
            self.progress_estimator.complete_stage("gnn")
            metric_crs = getattr(self.tda_engine, "metric_crs", None) or getattr(self.projector, "metric_crs", None)
            self._mark_stage(75, "Sub-Phase 1.3 completed", metric_crs=metric_crs)
            logger.info("Sub-Phase 1.3 Completed in %.2f seconds.\n", time.time() - t0)

            # ── Cognitive Circuit Breaker gate (extended coverage) ────────────────
            # Refactored into src.runtime.circuit_breaker so the abort conditions
            # are individually testable and the abort path is observable from the
            # workflow telemetry stream. See ``CognitiveCircuitBreaker.evaluate``
            # for the per-check semantics.
            from src.runtime.circuit_breaker import CircuitBreakerInput, CognitiveCircuitBreaker

            breaker = CognitiveCircuitBreaker()
            breaker_inputs = CircuitBreakerInput(
                approved_registry=self.run_context.run_dir / "04_agentic" / "approved_candidate_registry.json",
                poi_registry=self.run_context.interim_dir / "poi_registry.json",
                business_context_registry=self.run_context.interim_dir / "business_context_registry.json",
                dynamic_poi_registry=self.run_context.interim_dir / "dynamic_poi_registry.json",
                llm_health_log=self.run_context.logs_dir / "llm_health.json",
            )
            # If the new approved registry doesn't exist (legacy / strict-mode-off
            # callers), fall back to the pre-Phase-0 sentinel for backward compat.
            if not breaker_inputs.approved_registry.exists():
                breaker_inputs = CircuitBreakerInput(
                    approved_registry=self.run_context.run_dir / "04_agentic" / "maps_candidate_registry.json",
                    poi_registry=breaker_inputs.poi_registry,
                    business_context_registry=breaker_inputs.business_context_registry,
                    dynamic_poi_registry=breaker_inputs.dynamic_poi_registry,
                    llm_health_log=breaker_inputs.llm_health_log,
                )
            verdict = breaker.evaluate(breaker_inputs)
            self.status_tracker.extra["circuit_breaker"] = verdict.to_dict()
            if verdict.reasons:
                logger.critical("COGNITIVE CIRCUIT BREAKER fired (severity=%s):", verdict.severity)
                for reason in verdict.reasons:
                    logger.critical("  - %s", reason)
            if verdict.abort:
                self.status_tracker.fail(
                    error_message="; ".join(verdict.reasons),
                    progress_pct=self.current_progress,
                    current_stage="Cognitive Circuit Breaker",
                )
                return
            elif verdict.reasons:
                logger.critical(
                    "Circuit breaker DISABLED via REOS_CIRCUIT_BREAKER_DISABLE=1. "
                    "Downstream artifacts may contain hallucinated data."
                )
            # ─────────────────────────────────────────────────────────────────────

            logger.info(">>> Sub-Phase 1.4: ALNS Meta-Heuristic Convergence")
            self.progress_estimator.start_stage("heuristics", "Sub-Phase 1.4: ALNS Meta-Heuristic Convergence")
            self.stage_telemetry.start("heuristics", extra={"thread_budget": self.run_context.thread_profile})
            t0 = time.time()
            with stage_thread_budget("heuristics", self.run_context.thread_profile) as budget:
                self.heuristic_selector.execute()
            self.stage_telemetry.finish(
                "heuristics",
                extra={"effective_threads": budget, "accelerator": self.heuristic_selector.execution_backend},
            )
            self.progress_estimator.complete_stage("heuristics")
            logger.info("Sub-Phase 1.4 Completed in %.2f seconds.\n", time.time() - t0)

            logger.info(">>> Sub-Phase 1.5: Financial Validation Projection")
            self.progress_estimator.start_stage("business_case", "Sub-Phase 1.5: Financial Validation Projection")
            self.stage_telemetry.start("business_case", extra={"thread_budget": self.run_context.thread_profile})
            t0 = time.time()
            with stage_thread_budget("business_case", self.run_context.thread_profile) as budget:
                self.business_case_projector.execute()
            self.stage_telemetry.finish(
                "business_case",
                extra={"effective_threads": budget},
            )
            self.progress_estimator.complete_stage("business_case")
            self._mark_stage(90, "Sub-Phase 1.5 completed", metric_crs=metric_crs)
            logger.info("Sub-Phase 1.5 Completed in %.2f seconds.\n", time.time() - t0)

            if config.Runtime.ENABLE_MONTE_CARLO:
                logger.info(">>> Sub-Phase 1.6: Monte Carlo Sensitivity Frontier")
                self.progress_estimator.start_stage("monte_carlo", "Sub-Phase 1.6: Monte Carlo Sensitivity Frontier")
                self.stage_telemetry.start("monte_carlo", extra={"thread_budget": self.run_context.thread_profile})
                t0 = time.time()
                with stage_thread_budget("heuristics", self.run_context.thread_profile) as budget:
                    self.monte_carlo_engine.execute()
                self.stage_telemetry.finish(
                    "monte_carlo",
                    extra={
                        "effective_threads": budget,
                        "simulations": config.Runtime.MONTE_CARLO_SIMULATIONS,
                    },
                )
                self.progress_estimator.complete_stage("monte_carlo")
                # Rebuild the canonical business-case projection so the sensitivity
                # frontier is persisted in the production backend artefacts.
                self.business_case_projector.execute()
                self._mark_stage(95, "Sub-Phase 1.6 completed", metric_crs=metric_crs)
                logger.info("Sub-Phase 1.6 Completed in %.2f seconds.\n", time.time() - t0)

            self.materialization_modes = materialize_legacy_outputs(self.run_context)
            self.status_tracker.extra["telemetry"] = self.stage_telemetry.as_dict()
            self.status_tracker.extra["cache_keys"] = self.cache_keys
            self.status_tracker.extra["materialization_modes"] = self.materialization_modes
            self.status_tracker.extra["bottleneck_summary"] = summarize_bottlenecks(self.stage_telemetry.as_dict())
            produced_files = {
                "raw_topology": self.run_context.raw_dir / "raw_topology.graphml",
                "metric_topology": self.run_context.interim_dir / "metric_topology.graphml",
                "node_index_mapping": self.run_context.interim_dir / "node_index_mapping.json",
                "poi_registry": self.run_context.interim_dir / "poi_registry.json",
                "business_context_registry": self.run_context.interim_dir / "business_context_registry.json",
                "asset_input_registry": self.run_context.interim_dir / "asset_input_registry.json",
                "topological_insights": self.run_context.processed_dir / "topological_insights.json",
                "node_financial_scores": self.run_context.processed_dir / "node_financial_scores.pt",
                "site_selection_master_plan": self.run_context.processed_dir / "site_selection_master_plan.json",
                "business_case_projection": self.run_context.processed_dir / "business_case_projection.json",
            }
            if self.run_context.distance_backend == "dense_legacy":
                produced_files["apsp_distance_matrix"] = self.run_context.interim_dir / "apsp_distance_matrix.npy"
            else:
                produced_files["network_distance_bundle"] = self.run_context.interim_dir / "network_distance_bundle.npz"
            if config.Runtime.ENABLE_MONTE_CARLO:
                produced_files["sensitivity_pareto"] = self.run_context.processed_dir / "sensitivity_pareto.json"
            write_artifact_manifest(
                self.run_context.artifact_manifest_path,
                produced_files=produced_files,
                materialization_modes=self.materialization_modes,
                cache_keys=self.cache_keys,
                stage_telemetry=self.stage_telemetry.as_dict(),
                preflight=self.preflight,
                accelerator=self.acceleration_profile.to_metadata(),
                bottleneck_summary=self.status_tracker.extra["bottleneck_summary"],
                dag_manifest=build_pipeline_dag().to_manifest(),
            )
            self.status_tracker.extra["artifact_manifest"] = str(self.run_context.artifact_manifest_path)
            total_time = time.time() - start_time
            self.progress_estimator.complete_pipeline()
            self._sync_runtime_status()
            self.status_tracker.complete(current_stage="Pipeline completed", progress_pct=100)
            # TD-015 — emit a focused timing/threading/bottleneck summary rather
            # than a verbatim copy of the artifact manifest. The artifact
            # manifest remains the canonical record (written above via
            # `write_artifact_manifest`); this file is now genuinely a
            # benchmark report.
            benchmark_output = self.run_context.benchmark_metrics_path
            benchmark_output.parent.mkdir(parents=True, exist_ok=True)
            stage_telemetry = self.stage_telemetry.as_dict()
            benchmark_payload = {
                "runRef": self.run_context.run_ref,
                "scenarioId": getattr(self.run_context, "scenario_key", None),
                "totalSeconds": round(total_time, 3),
                "stageTelemetry": stage_telemetry,
                "preflight": self.preflight,
                "accelerator": self.acceleration_profile.to_metadata(),
                "bottleneckSummary": self.status_tracker.extra.get("bottleneck_summary", {}),
                "distanceBackend": self.run_context.distance_backend,
                "topologyMode": getattr(self.run_context, "topology_mode", None),
                "threadProfile": getattr(self.run_context, "thread_profile", None),
                "threadBudgets": {
                    stage: resolve_stage_thread_budget(stage, self.run_context.thread_profile)
                    for stage in stage_telemetry
                },
            }
            benchmark_output.write_text(
                json.dumps(benchmark_payload, indent=2, default=str),
                encoding="utf-8",
            )
            self.progress_renderer.stop(success=True, current_stage="Pipeline completed")
            logger.info("=" * 60)
            logger.info("PHASE 1 SUCCESSFULLY COMPLETED IN %.2f SECONDS.", total_time)
            logger.info("Master Plan generated at: %s", self.run_context.processed_dir / "site_selection_master_plan.json")
            logger.info("=" * 60)

        except Exception as exc:
            self._sync_runtime_status()
            self.status_tracker.fail(
                str(exc),
                progress_pct=self.current_progress,
                current_stage=self.current_stage,
            )
            self.progress_renderer.stop(success=False, current_stage=self.current_stage)
            logger.error("=" * 60)
            logger.error("CRITICAL PIPELINE FAILURE: %s", str(exc))
            logger.error("=" * 60)
            raise


def _legacy_main(args) -> int:
    """The pre-workflow Phase-1-only entrypoint.

    Retained for one release cycle behind ``--legacy-pipeline-only`` so
    callers (especially tests and external schedulers) can keep using
    the historical CLI shape while they migrate to the new workflow
    entrypoint. Emits a one-time deprecation banner.
    """
    import warnings as _warnings

    _warnings.warn(
        "Invoking pipeline_orchestrator with --legacy-pipeline-only runs the "
        "Phase-1-only path that predates SpatialIntelligenceWorkflow. This path "
        "will be removed in v2.0; migrate to "
        "`python -m src.pipeline_orchestrator --anchor-site ... "
        "--approval-mode auto_approve_all` (with optional --enable-tribunal).",
        DeprecationWarning,
        stacklevel=2,
    )
    provider_overrides = _load_provider_overrides(args.provider_overrides_json)
    run_context = build_run_context(
        city_name=args.city,
        storage_mode=args.storage_mode,
        run_id=args.run_id,
        network_type=args.network_type,
        metric_crs_override=args.metric_crs_override,
        cache_policy=args.cache_policy,
        topology_mode=args.topology_mode,
        distance_backend=args.distance_backend,
        thread_profile=args.thread_profile,
        preflight_policy=args.preflight_policy,
        benchmark_output=args.benchmark_output,
        anchor_site=args.anchor_site,
        anchor_label=args.anchor_label,
        anchor_radius_km=args.anchor_radius_km,
        anchor_poi_id=args.anchor_poi_id,
        scenario_key=args.scenario_id,
        provider_overrides=provider_overrides,
    )
    if "REOS_MACHINE_PREP" not in os.environ:
        os.environ["REOS_MACHINE_PREP"] = json.dumps(prepare_machine_defaults(run_context.root_dir))
    if os.environ.get("REOS_SKIP_OVERWRITE_VALIDATION") != "1":
        validate_overwrite_request(run_context)
    initialize_run_logging(run_context)

    try:
        pipeline = SpatialIntelligencePipeline(
            run_context=run_context,
            anchor_site=args.anchor_site,
            anchor_poi_id=args.anchor_poi_id,
        )
        pipeline.run_pipeline()
        return 0
    except Exception:
        return 1


def main(argv: list[str] | None = None) -> int:
    """Default CLI entrypoint — runs the full SpatialIntelligenceWorkflow.

    Routes to ``_legacy_main`` only when ``--legacy-pipeline-only`` is
    set. Everything else goes through the new
    :class:`src.workflow.SpatialIntelligenceWorkflow`, which composes
    Phase 0 (discovery) + Approval Gate + Phase 1 (pipeline) + Phase 2
    (tribunal, opt-in).
    """
    args = parse_args(argv)

    if args.legacy_pipeline_only:
        return _legacy_main(args)

    if args.anchor_site is None:
        logger.error(
            "--anchor-site is required for the SpatialIntelligenceWorkflow entrypoint. "
            "Provide 'lat,lon' or use --legacy-pipeline-only for the macro-discovery path."
        )
        return 2

    # Build the workflow spec from CLI args, run, print summary.
    from src.workflow import SpatialIntelligenceWorkflow, build_workflow_spec_from_cli

    spec = build_workflow_spec_from_cli(args)
    # Validate the destination run dir doesn't collide.
    if os.environ.get("REOS_SKIP_OVERWRITE_VALIDATION") != "1":
        # build_run_context inside the workflow will set storage_mode;
        # we rebuild a transient context here just for the validation
        # without paying for full directory creation.
        try:
            transient_ctx = build_run_context(
                city_name=args.city,
                storage_mode=args.storage_mode,
                run_id=args.run_id,
                anchor_site=args.anchor_site,
                anchor_label=args.anchor_label,
                anchor_radius_km=args.anchor_radius_km,
            )
            validate_overwrite_request(transient_ctx)
        except Exception as exc:
            logger.error("Run validation failed: %s", exc)
            return 2

    if "REOS_MACHINE_PREP" not in os.environ:
        from src.config.runtime import build_run_context as _bc

        _ctx_for_prep = _bc(
            city_name=args.city,
            storage_mode=args.storage_mode,
            anchor_site=args.anchor_site,
        )
        os.environ["REOS_MACHINE_PREP"] = json.dumps(prepare_machine_defaults(_ctx_for_prep.root_dir))

    workflow = SpatialIntelligenceWorkflow(spec)
    initialize_run_logging(workflow.run_context)
    result = workflow.execute()

    # Persist the workflow summary into the run manifests directory and
    # print it to stdout so the operator can pipe it into jq.
    summary_path = workflow.run_context.manifests_dir / "workflow_summary.json"
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(result.to_summary(), indent=2, default=str), encoding="utf-8")
    print(json.dumps(result.to_summary(), indent=2, default=str))

    return 0 if result.success else 1


if __name__ == "__main__":
    sys.exit(main())
