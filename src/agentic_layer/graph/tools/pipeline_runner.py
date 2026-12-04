"""Pipeline execution/attach helper for the agentic workflow."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import os
import subprocess
import sys
from typing import Any

from src.config.runtime import RunContext, build_run_context


@dataclass(frozen=True)
class PipelineRunResult:
    status: str
    run_ref: str
    run_context: RunContext
    return_code: int
    attached: bool
    command: list[str]
    artifact_paths: dict[str, str]
    missing_artifacts: list[str]


def _artifact_paths(run_context: RunContext) -> dict[str, str]:
    return {
        "topological_insights_json": str((run_context.processed_dir / "topological_insights.json").resolve()),
        "site_selection_master_plan_json": str((run_context.processed_dir / "site_selection_master_plan.json").resolve()),
        "business_case_projection_json": str((run_context.processed_dir / "business_case_projection.json").resolve()),
        "sensitivity_pareto_json": str((run_context.processed_dir / "sensitivity_pareto.json").resolve()),
        "metric_topology_graphml": str((run_context.interim_dir / "metric_topology.graphml").resolve()),
        "asset_input_registry_json": str((run_context.interim_dir / "asset_input_registry.json").resolve()),
        "business_context_registry_json": str((run_context.interim_dir / "business_context_registry.json").resolve()),
        "pipeline_log": str(run_context.pipeline_log_path.resolve()),
    }


def _missing_artifacts(run_context: RunContext) -> list[str]:
    missing = []
    for key, raw_path in _artifact_paths(run_context).items():
        if not Path(raw_path).exists():
            missing.append(key)
    return missing


def _activate_run(run_context: RunContext) -> None:
    os.environ["REOS_ACTIVE_RUN_DIR"] = str(run_context.run_dir.resolve())
    os.environ["REOS_ACTIVE_RUN_REF"] = run_context.run_ref


def pipeline_run_result_to_dict(result: PipelineRunResult) -> dict[str, Any]:
    return {
        "status": result.status,
        "run_ref": result.run_ref,
        "return_code": result.return_code,
        "attached": result.attached,
        "command": list(result.command),
        "artifact_paths": dict(result.artifact_paths),
        "missing_artifacts": list(result.missing_artifacts),
    }


class PipelineRunner:
    def __init__(self, project_root: Path | None = None):
        self.project_root = Path(project_root or Path(__file__).resolve().parents[4])

    def _find_requested_run(self, run_ref: str, city: str | None, storage_mode: str) -> RunContext | None:
        if city:
            candidate = build_run_context(city_name=city, storage_mode=storage_mode, run_id=run_ref)
            if candidate.run_dir.exists():
                return candidate
        for run_dir in self.project_root.glob(f"data/scenarios/*/runs/{run_ref}"):
            city_slug = run_dir.parents[1].name
            city_name = city_slug.replace("_", " ").title()
            candidate = build_run_context(city_name=city_name, storage_mode="versioned", run_id=run_ref)
            if candidate.run_dir.exists():
                return candidate
        return None

    def run(self, request: dict[str, Any], *, requested_run_ref: str | None = None) -> PipelineRunResult:
        city = str(request.get("city") or request.get("scenario_city") or "Region A-CountryC Regional Link")
        storage_mode = str(request.get("storage_mode") or "versioned")

        if requested_run_ref:
            existing = self._find_requested_run(requested_run_ref, city, storage_mode)
            if existing is not None and not _missing_artifacts(existing):
                _activate_run(existing)
                return PipelineRunResult(
                    status="attached",
                    run_ref=existing.run_ref,
                    run_context=existing,
                    return_code=0,
                    attached=True,
                    command=[],
                    artifact_paths=_artifact_paths(existing),
                    missing_artifacts=[],
                )

        run_context = build_run_context(
            city_name=city,
            storage_mode=storage_mode,  # type: ignore[arg-type]
            run_id=requested_run_ref or None,
            network_type=request.get("network_type"),
            metric_crs_override=request.get("metric_crs_override"),
            cache_policy=request.get("cache_policy"),
            topology_mode=request.get("topology_mode"),
            distance_backend=request.get("distance_backend"),
            thread_profile=request.get("thread_profile"),
            preflight_policy=request.get("preflight_policy"),
        )

        command = [
            sys.executable,
            "-m",
            "src.pipeline_orchestrator",
            "--city",
            city,
            "--storage-mode",
            storage_mode,
            "--run-id",
            run_context.run_id,
        ]
        optional_args = {
            "--network-type": request.get("network_type"),
            "--metric-crs-override": request.get("metric_crs_override"),
            "--cache-policy": request.get("cache_policy"),
            "--topology-mode": request.get("topology_mode"),
            "--distance-backend": request.get("distance_backend"),
            "--thread-profile": request.get("thread_profile"),
            "--preflight-policy": request.get("preflight_policy"),
        }
        for flag, value in optional_args.items():
            if value:
                command.extend([flag, str(value)])

        env = os.environ.copy()
        env.setdefault("PYTHONDONTWRITEBYTECODE", "1")

        completed = subprocess.run(  # noqa: S603
            command,
            cwd=str(self.project_root),
            env=env,
            check=False,
        )

        missing = _missing_artifacts(run_context)
        status = "completed" if completed.returncode == 0 and not missing else "failed"
        _activate_run(run_context)
        return PipelineRunResult(
            status=status,
            run_ref=run_context.run_ref,
            run_context=run_context,
            return_code=int(completed.returncode),
            attached=False,
            command=command,
            artifact_paths=_artifact_paths(run_context),
            missing_artifacts=missing,
        )
