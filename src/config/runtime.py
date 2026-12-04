"""Scenario runtime helpers layered on top of the current macro-region settings."""
from __future__ import annotations

import logging
import os
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from src.config.cache_manager import materialize_file
from src.config.settings import (
    StorageMode,
    bbox_center,
    config,
    read_json_file,
    resolve_metric_crs,
    resolve_metric_crs_for_bbox,
    resolve_target_bbox,
    slugify_city_name,
    utc_now_iso,
    write_json_file,
)

_logger = logging.getLogger(__name__)


# TD-009 — legacy flat mirror deprecation
# ---------------------------------------------------------------------------
# `data/01_raw`, `data/02_interim`, `data/03_processed` is a write-only
# mirror maintained by `materialize_legacy_outputs()` for backward
# compatibility with external tooling that pre-dates the scenario-aware
# `data/scenarios/<slug>/runs/<ref>/` layout. Internal callers all read
# from the canonical run-native paths.
#
# The mirror is now opt-out via `REOS_DISABLE_LEGACY_MIRROR=1`. When the
# flag is set, the materialize helper short-circuits and never writes
# to the flat directories. When the flag is unset (the default during
# the deprecation window), a one-time DeprecationWarning is emitted on
# the first write so operators see the deprecation in their logs.
_LEGACY_MIRROR_FLAG_VAR = "REOS_DISABLE_LEGACY_MIRROR"
_LEGACY_MIRROR_DEPRECATION_EMITTED = False


def legacy_mirror_disabled() -> bool:
    """Whether the operator has opted out of the legacy flat mirror."""
    return (
        os.getenv(_LEGACY_MIRROR_FLAG_VAR, "0").strip().lower()
        in {"1", "true", "yes", "on", "enabled"}
    )


def _emit_legacy_mirror_deprecation_once() -> None:
    """Emit a one-time deprecation warning on the first write."""
    global _LEGACY_MIRROR_DEPRECATION_EMITTED
    if _LEGACY_MIRROR_DEPRECATION_EMITTED:
        return
    _LEGACY_MIRROR_DEPRECATION_EMITTED = True
    warnings.warn(
        (
            "TD-009: The legacy flat data mirror (`data/01_raw`, "
            "`data/02_interim`, `data/03_processed`) is deprecated. "
            "Internal callers already read from the canonical "
            "`data/scenarios/<slug>/runs/<ref>/` layout. Set "
            f"`{_LEGACY_MIRROR_FLAG_VAR}=1` to skip these writes. "
            "The flag's default will flip to `1` in a future release."
        ),
        DeprecationWarning,
        stacklevel=3,
    )


def _reset_legacy_mirror_deprecation_flag() -> None:
    """Test hook — re-arm the one-time warning between tests."""
    global _LEGACY_MIRROR_DEPRECATION_EMITTED
    _LEGACY_MIRROR_DEPRECATION_EMITTED = False


@dataclass(frozen=True)
class RunContext:
    root_dir: Path
    city_name: str
    city_slug: str
    storage_mode: StorageMode
    run_id: str
    run_ref: str
    base_crs: str
    metric_crs_override: str | None
    network_type: str | None
    scenario_dir: Path
    run_dir: Path
    raw_dir: Path
    interim_dir: Path
    processed_dir: Path
    logs_dir: Path
    manifests_dir: Path
    city_manifest_path: Path
    run_manifest_path: Path
    run_status_path: Path
    pipeline_log_path: Path
    artifact_manifest_path: Path
    benchmark_metrics_path: Path
    cache_policy: str = "reuse"
    topology_mode: str = "landmark_witness"
    distance_backend: str = "mssp_sparse"
    thread_profile: str = "auto"
    preflight_policy: str = "warn"
    target_bbox: dict[str, float] | None = None
    anchor_site: tuple[float, float] | None = None
    anchor_label: str | None = None
    anchor_radius_km: float = config.Spatial.ANCHORED_TARGET_RADIUS_KM
    anchor_poi_id: str | None = None
    scenario_key: str | None = None
    provider_overrides: dict[str, Any] | None = None
    is_legacy: bool = False

    @property
    def scenario_id(self) -> str:
        return self.run_ref

    @property
    def resolved_bbox(self) -> dict[str, float]:
        if self.target_bbox:
            return {key: float(value) for key, value in self.target_bbox.items()}
        return {key: float(value) for key, value in config.Spatial.TARGET_BBOX.items()}

    @property
    def metric_crs(self) -> str:
        if self.metric_crs_override:
            return self.metric_crs_override
        return resolve_metric_crs_for_bbox(self.resolved_bbox)

    def create_dirs(self) -> None:
        for path in (
            self.scenario_dir,
            self.run_dir,
            self.raw_dir,
            self.interim_dir,
            self.processed_dir,
            self.logs_dir,
            self.manifests_dir,
            config.Paths.CACHE_DIR,
        ):
            path.mkdir(parents=True, exist_ok=True)


def _default_run_id() -> str:
    # The timestamp prefix keeps run-ids lexicographically sortable (newest last).
    # The short random suffix guarantees uniqueness when several pipelines start in
    # the same second: the autonomous swarm spawns many concurrent discovery runs,
    # which without this collided on a shared run directory and overwrote each
    # other's candidate registries (silent data loss). Nothing parses a run-ref
    # back into a strict timestamp, so the suffix is safe.
    import secrets

    return f"{utc_now_iso().replace('-', '').replace(':', '')}-{secrets.token_hex(3)}"


def _scenario_root() -> Path:
    return config.Paths.SCENARIOS_DIR


def build_run_context(
    *,
    city_name: str | None = None,
    storage_mode: StorageMode = "versioned",
    run_id: str | None = None,
    network_type: str | None = None,
    metric_crs_override: str | None = None,
    cache_policy: str | None = None,
    topology_mode: str | None = None,
    distance_backend: str | None = None,
    thread_profile: str | None = None,
    preflight_policy: str | None = None,
    benchmark_output: str | None = None,
    anchor_site: tuple[float, float] | None = None,
    anchor_label: str | None = None,
    anchor_radius_km: float | None = None,
    anchor_poi_id: str | None = None,
    scenario_key: str | None = None,
    provider_overrides: dict[str, Any] | None = None,
) -> RunContext:
    resolved_city = str(city_name or config.Spatial.REGION_NAME)
    city_slug = slugify_city_name(resolved_city)
    resolved_run_id = str(run_id or _default_run_id())
    run_ref = "current" if storage_mode == "overwrite" else resolved_run_id
    resolved_anchor_radius_km = float(anchor_radius_km or config.Spatial.ANCHORED_TARGET_RADIUS_KM)
    target_bbox = resolve_target_bbox(
        anchor_site,
        default_bbox=config.Spatial.TARGET_BBOX,
        anchor_radius_km=resolved_anchor_radius_km,
    )

    scenario_dir = _scenario_root() / city_slug
    run_dir = scenario_dir / "current" if storage_mode == "overwrite" else scenario_dir / "runs" / run_ref
    manifests_dir = run_dir / "manifests"
    logs_dir = run_dir / "logs"

    return RunContext(
        root_dir=config.Paths.BASE_DIR,
        city_name=resolved_city,
        city_slug=city_slug,
        storage_mode=storage_mode,
        run_id=resolved_run_id,
        run_ref=run_ref,
        base_crs=config.Spatial.BASE_CRS,
        metric_crs_override=metric_crs_override,
        network_type=network_type,
        scenario_dir=scenario_dir,
        run_dir=run_dir,
        raw_dir=run_dir / "01_raw",
        interim_dir=run_dir / "02_interim",
        processed_dir=run_dir / "03_processed",
        logs_dir=logs_dir,
        manifests_dir=manifests_dir,
        city_manifest_path=scenario_dir / "city_manifest.json",
        run_manifest_path=manifests_dir / "run_manifest.json",
        run_status_path=manifests_dir / "run_status.json",
        pipeline_log_path=logs_dir / "pipeline.log",
        artifact_manifest_path=manifests_dir / "artifact_manifest.json",
        benchmark_metrics_path=Path(benchmark_output) if benchmark_output else manifests_dir / "benchmark_metrics.json",
        cache_policy=str(cache_policy or config.Runtime.CACHE_POLICY),
        topology_mode=str(topology_mode or config.Runtime.TOPOLOGY_MODE),
        distance_backend=str(distance_backend or config.Runtime.DISTANCE_BACKEND),
        thread_profile=str(thread_profile or config.Runtime.THREAD_PROFILE),
        preflight_policy=str(preflight_policy or config.Runtime.PREFLIGHT_POLICY),
        target_bbox=target_bbox,
        anchor_site=anchor_site,
        anchor_label=anchor_label,
        anchor_radius_km=resolved_anchor_radius_km,
        anchor_poi_id=anchor_poi_id,
        scenario_key=scenario_key,
        provider_overrides=dict(provider_overrides or {}),
    )


def build_legacy_run_context() -> RunContext:
    legacy_logs_dir = config.Paths.LOGS_DIR / "legacy"
    return RunContext(
        root_dir=config.Paths.BASE_DIR,
        city_name=config.Spatial.REGION_NAME,
        city_slug=slugify_city_name(config.Spatial.REGION_NAME),
        storage_mode="overwrite",
        run_id="legacy",
        run_ref="legacy",
        base_crs=config.Spatial.BASE_CRS,
        metric_crs_override=None,
        network_type=None,
        scenario_dir=config.Paths.BASE_DIR / "data",
        run_dir=config.Paths.BASE_DIR / "data",
        raw_dir=config.Paths.DATA_RAW,
        interim_dir=config.Paths.DATA_INTERIM,
        processed_dir=config.Paths.DATA_PROCESSED,
        logs_dir=legacy_logs_dir,
        manifests_dir=legacy_logs_dir,
        city_manifest_path=config.Paths.BASE_DIR / "data" / "legacy_city_manifest.json",
        run_manifest_path=legacy_logs_dir / "run_manifest.json",
        run_status_path=legacy_logs_dir / "run_status.json",
        pipeline_log_path=legacy_logs_dir / "pipeline.log",
        artifact_manifest_path=legacy_logs_dir / "artifact_manifest.json",
        benchmark_metrics_path=legacy_logs_dir / "benchmark_metrics.json",
        cache_policy=str(config.Runtime.CACHE_POLICY),
        topology_mode=str(config.Runtime.TOPOLOGY_MODE),
        distance_backend=str(config.Runtime.DISTANCE_BACKEND),
        thread_profile=str(config.Runtime.THREAD_PROFILE),
        preflight_policy=str(config.Runtime.PREFLIGHT_POLICY),
        target_bbox={key: float(value) for key, value in config.Spatial.TARGET_BBOX.items()},
        anchor_site=None,
        anchor_label=None,
        anchor_radius_km=float(config.Spatial.ANCHORED_TARGET_RADIUS_KM),
        anchor_poi_id=None,
        scenario_key=None,
        provider_overrides={},
        is_legacy=True,
    )


def _relative_to_root(path: Path, root_dir: Path) -> str:
    try:
        return str(path.relative_to(root_dir))
    except ValueError:
        return str(path)


def _derive_metric_crs(run_context: RunContext) -> str:
    return run_context.metric_crs


def upsert_run_manifest(
    run_context: RunContext,
    *,
    status: str,
    progress_pct: int,
    current_stage: str,
    error_message: str | None = None,
    metric_crs: str | None = None,
    process_id: int | None = None,
    started_at: str | None = None,
    finished_at: str | None = None,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    if run_context.is_legacy:
        return {}

    run_context.create_dirs()
    now = utc_now_iso()
    existing_run_manifest = read_json_file(run_context.run_manifest_path, default={})
    created_at = existing_run_manifest.get("created_at", now)
    resolved_metric_crs = metric_crs or existing_run_manifest.get("metric_crs") or _derive_metric_crs(run_context)

    run_manifest = {
        "city_name": run_context.city_name,
        "city_slug": run_context.city_slug,
        "run_id": run_context.run_id,
        "run_ref": run_context.run_ref,
        "storage_mode": run_context.storage_mode,
        "status": status,
        "progress_pct": int(progress_pct),
        "current_stage": current_stage,
        "base_crs": run_context.base_crs,
        "metric_crs": resolved_metric_crs,
        "target_bbox": run_context.resolved_bbox,
        "network_type": run_context.network_type,
        "metric_crs_override": run_context.metric_crs_override,
        "cache_policy": run_context.cache_policy,
        "topology_mode": run_context.topology_mode,
        "distance_backend": run_context.distance_backend,
        "thread_profile": run_context.thread_profile,
        "preflight_policy": run_context.preflight_policy,
        "anchor_site": {
            "lat": float(run_context.anchor_site[0]),
            "lon": float(run_context.anchor_site[1]),
        } if run_context.anchor_site else None,
        "anchor_label": run_context.anchor_label,
        "anchor_radius_km": float(run_context.anchor_radius_km),
        "target_bbox_center": {
            "lat": bbox_center(run_context.resolved_bbox)[0],
            "lon": bbox_center(run_context.resolved_bbox)[1],
        },
        "anchor_poi_id": run_context.anchor_poi_id,
        "scenario_id": run_context.scenario_key,
        "provider_overrides": run_context.provider_overrides or {},
        "process_id": process_id,
        "error_message": error_message,
        "created_at": created_at,
        "updated_at": now,
        "started_at": started_at,
        "finished_at": finished_at,
        "paths": {
            "run_dir": _relative_to_root(run_context.run_dir, run_context.root_dir),
            "raw_dir": _relative_to_root(run_context.raw_dir, run_context.root_dir),
            "interim_dir": _relative_to_root(run_context.interim_dir, run_context.root_dir),
            "processed_dir": _relative_to_root(run_context.processed_dir, run_context.root_dir),
            "logs_dir": _relative_to_root(run_context.logs_dir, run_context.root_dir),
            "manifests_dir": _relative_to_root(run_context.manifests_dir, run_context.root_dir),
            "pipeline_log": _relative_to_root(run_context.pipeline_log_path, run_context.root_dir),
            "run_status": _relative_to_root(run_context.run_status_path, run_context.root_dir),
            "artifact_manifest": _relative_to_root(run_context.artifact_manifest_path, run_context.root_dir),
            "benchmark_metrics": _relative_to_root(run_context.benchmark_metrics_path, run_context.root_dir),
        },
    }
    if extra:
        run_manifest.update(extra)
    write_json_file(run_context.run_manifest_path, run_manifest)

    existing_city_manifest = read_json_file(run_context.city_manifest_path, default={})
    active_runs = [
        str(value)
        for value in existing_city_manifest.get("active_runs", [])
        if str(value) != run_context.run_ref
    ]
    if status in {"queued", "running"}:
        active_runs.append(run_context.run_ref)

    available_runs = [
        entry
        for entry in existing_city_manifest.get("available_runs", [])
        if str(entry.get("run_ref")) != run_context.run_ref
    ]
    available_runs.append(
        {
            "run_ref": run_context.run_ref,
            "run_id": run_context.run_id,
            "storage_mode": run_context.storage_mode,
            "status": status,
            "created_at": created_at,
            "updated_at": now,
            "paths": run_manifest["paths"],
        }
    )
    available_runs.sort(key=lambda item: (str(item.get("updated_at", "")), str(item.get("run_ref", ""))))

    active_run_ref = existing_city_manifest.get("active_run_ref")
    latest_successful_run_ref = existing_city_manifest.get("latest_successful_run_ref")
    if status in {"queued", "running"}:
        active_run_ref = run_context.run_ref
    elif active_run_ref == run_context.run_ref:
        active_run_ref = active_runs[-1] if active_runs else latest_successful_run_ref
    if status == "completed":
        latest_successful_run_ref = run_context.run_ref
        active_run_ref = run_context.run_ref

    city_manifest = {
        "city_name": run_context.city_name,
        "city_slug": run_context.city_slug,
        "active_run_ref": active_run_ref,
        "active_runs": active_runs,
        "latest_successful_run_ref": latest_successful_run_ref,
        "available_runs": available_runs,
        "created_at": existing_city_manifest.get("created_at", now),
        "updated_at": now,
    }
    write_json_file(run_context.city_manifest_path, city_manifest)
    return run_manifest


def validate_overwrite_request(run_context: RunContext) -> None:
    if run_context.is_legacy or run_context.storage_mode != "overwrite":
        return

    city_manifest = read_json_file(run_context.city_manifest_path, default={})
    active_runs = [
        str(value)
        for value in city_manifest.get("active_runs", [])
        if str(value) != run_context.run_ref
    ]
    if active_runs:
        raise RuntimeError(f"Cannot overwrite while other runs are active: {active_runs}")


def materialize_legacy_outputs(run_context: RunContext) -> dict[str, str]:
    """Mirror scenario-aware run artifacts into the legacy flat data-lake layout.

    TD-009 — short-circuits when ``REOS_DISABLE_LEGACY_MIRROR=1`` so the
    flat mirror is no longer dual-written. Emits a one-time
    DeprecationWarning on the first call when the flag is unset, so
    operators see the deprecation before the default flips.

    Returns an empty dict when the flat mirror is disabled or the run
    is already in legacy layout (preserving the no-op contract callers
    rely on).
    """
    if run_context.is_legacy:
        return {}

    if legacy_mirror_disabled():
        _logger.debug(
            "TD-009: skipping legacy flat-mirror materialization "
            "(`REOS_DISABLE_LEGACY_MIRROR=1`)."
        )
        return {}

    _emit_legacy_mirror_deprecation_once()

    run_context.create_dirs()
    mappings = (
        (run_context.raw_dir, config.Paths.DATA_RAW),
        (run_context.interim_dir, config.Paths.DATA_INTERIM),
        (run_context.processed_dir, config.Paths.DATA_PROCESSED),
    )
    materialization_modes: dict[str, str] = {}
    for source_dir, target_dir in mappings:
        if not source_dir.exists():
            continue
        target_dir.mkdir(parents=True, exist_ok=True)
        for source_path in source_dir.iterdir():
            if source_path.is_dir():
                continue
            materialization_modes[str(target_dir / source_path.name)] = materialize_file(
                source_path,
                target_dir / source_path.name,
            )
    return materialization_modes


def snapshot_legacy_outputs(run_context: RunContext) -> None:
    """Backward-compatible helper for older call sites and tests.

    TD-009 — also honours ``REOS_DISABLE_LEGACY_MIRROR=1``: when the
    flag is set, the seed-from-flat path is skipped (no reads from the
    deprecated flat directories) and ``materialize_legacy_outputs``
    becomes a no-op. The function still creates the run-native
    directories so the rest of the pipeline finds them.
    """
    if run_context.is_legacy:
        return

    if legacy_mirror_disabled():
        run_context.create_dirs()
        return

    run_has_artifacts = any(path.exists() and any(path.iterdir()) for path in (run_context.raw_dir, run_context.interim_dir, run_context.processed_dir))
    if run_has_artifacts:
        materialize_legacy_outputs(run_context)
        return

    run_context.create_dirs()
    mappings = (
        (config.Paths.DATA_RAW, run_context.raw_dir),
        (config.Paths.DATA_INTERIM, run_context.interim_dir),
        (config.Paths.DATA_PROCESSED, run_context.processed_dir),
    )
    for source_dir, target_dir in mappings:
        if not source_dir.exists():
            continue
        target_dir.mkdir(parents=True, exist_ok=True)
        for source_path in source_dir.iterdir():
            if source_path.is_dir():
                continue
            materialize_file(source_path, target_dir / source_path.name)
