"""Shared FastAPI service helpers for the LandIntel operator frontend."""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any

from fastapi import HTTPException

from src.agentic_layer.claude_provider import (
    build_provider_status_payload,
    is_openai_fallback_enabled,
    openai_fallback_unavailable_message,
    resolve_claude_api_key,
    resolve_openai_api_key,
)
from src.config.runtime import build_run_context
from src.config.settings import build_anchor_bbox, config, slugify_city_name
from src.runtime.academy.job_bus import build_job_bus
from src.runtime.academy.schemas import RunJob
from src.runtime.runs.repository import RunRepository
from src.spatial_metric.graph_extractor import build_graph_preflight_report

from .scenario_registry import (
    get_scenario_definition,
    list_scenarios,
    resolve_site_operating_profile,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_ROOT = Path(os.getenv("DATA_ROOT", str(PROJECT_ROOT / "data"))).resolve()
SCENARIOS_DIR = DATA_ROOT / "scenarios"

_RUN_REF_RE = re.compile(r"^[0-9A-Za-z._-]+$")


def validate_run_ref(run_ref: str) -> str:
    """Reject path-traversal / separator characters in a run reference (D-009).

    `run_ref` flows from query params straight into filesystem paths (and, for
    `delete_run`, into `shutil.rmtree`). Only a strict allowlist of run-id
    characters is permitted; anything with separators or `..` is a 400.
    """
    ref = str(run_ref or "").strip()
    if not ref or ".." in ref or not _RUN_REF_RE.match(ref):
        raise HTTPException(status_code=400, detail="Invalid runRef")
    return ref
PIPELINE_LOG_PATH = DATA_ROOT / ".pipeline_last_run.log"
TRIBUNAL_LOG_PATH = DATA_ROOT / ".tribunal_last_run.log"
LANDINTEL_LOG_PATH = DATA_ROOT / ".landintel_last_run.log"

DEFAULT_SCENARIO = get_scenario_definition(None)
DEFAULT_ANCHOR_SITE = dict(DEFAULT_SCENARIO.default_anchor_site or {})
DEFAULT_SCENARIO_ID = DEFAULT_SCENARIO.scenario_id
CANONICAL_CITY_NAME = DEFAULT_SCENARIO.city_name
CANONICAL_CITY_SLUG = slugify_city_name(CANONICAL_CITY_NAME)
LEGACY_CITY_SLUG = "region_a_countryc_regional_link"
RUN_REPOSITORY = RunRepository(
    data_root=DATA_ROOT,
    canonical_city_name=CANONICAL_CITY_NAME,
    legacy_city_slug=LEGACY_CITY_SLUG,
)
JOB_BUS = build_job_bus(data_root=DATA_ROOT)

STAGE_LABELS: dict[str, str] = {
    "Initializing pipeline": "Initializing",
    "Sub-Phase 1.1A completed": "Topology Extraction",
    "Sub-Phase 1.1B completed": "Tensor Projection",
    "Sub-Phase 1.2 completed": "TDA Filtration",
    "Sub-Phase 1.3 completed": "Neural Encoder",
    "Sub-Phase 1.4: ALNS Meta-Heuristic Convergence": "ALNS Optimisation",
    "Sub-Phase 1.5 completed": "Business Case",
    "Sub-Phase 1.6 completed": "Monte Carlo",
    "Pipeline completed": "Complete",
}


def _read_json(path: Path) -> Any:
    with open(path, encoding="utf-8") as file_obj:
        return json.load(file_obj)


def _candidate_city_slugs(city_slug: str) -> list[str]:
    return RUN_REPOSITORY.candidate_city_slugs(city_slug)


def resolve_existing_city_slug(city_slug: str) -> str:
    return RUN_REPOSITORY.resolve_existing_city_slug(city_slug)


def read_artifact(path: Path) -> Any:
    return RUN_REPOSITORY.read_json(path)


def read_text(path: Path) -> str | None:
    return RUN_REPOSITORY.read_text(path)


def read_base64(path: Path) -> str | None:
    return RUN_REPOSITORY.read_base64(path)


def resolve_run_paths(city_slug: str, run_ref: str | None = None) -> dict[str, Any]:
    if run_ref is not None:
        run_ref = validate_run_ref(run_ref)
    return RUN_REPOSITORY.resolve_run_paths(city_slug, run_ref).to_service_dict()


def serialize_paths(paths: dict[str, Any]) -> dict[str, str]:
    serialized: dict[str, str] = {}
    for key, value in paths.items():
        if isinstance(value, Path):
            serialized[key] = str(value)
        elif isinstance(value, str):
            serialized[key] = value
    return serialized


def get_scenario_catalog() -> dict[str, Any]:
    return {
        "defaultScenarioId": DEFAULT_SCENARIO_ID,
        "scenarios": list_scenarios(),
    }


def get_provider_health_payload() -> dict[str, Any]:
    return {
        "providers": _build_provider_health({}, {}, build_provider_status_payload()),
        "generatedAt": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }


def _resolve_log_path(paths: dict[str, Any], log_type: str) -> Path:
    run_specific = {
        "pipeline": paths["runDir"] / "logs" / "pipeline.log",
        "tribunal": paths["runDir"] / "logs" / "tribunal.log",
        "landintel": paths["runDir"] / "logs" / "landintel.log",
    }
    fallback = {
        "pipeline": PIPELINE_LOG_PATH,
        "tribunal": TRIBUNAL_LOG_PATH,
        "landintel": LANDINTEL_LOG_PATH,
    }
    return run_specific.get(log_type, fallback[log_type]) if run_specific.get(log_type, Path()).exists() else fallback[log_type]


def _build_run_trace(
    paths: dict[str, Any],
    run_manifest: dict[str, Any] | None,
    run_status: dict[str, Any] | None,
    artifact_manifest: dict[str, Any] | None,
    maps_candidate_registry: dict[str, Any] | None,
    investment_verdict: dict[str, Any] | None,
) -> dict[str, Any]:
    run_manifest = run_manifest or {}
    run_status = run_status or {}
    artifact_manifest = artifact_manifest or {}
    maps_candidate_registry = maps_candidate_registry or {}
    investment_verdict = investment_verdict or {}
    telemetry = artifact_manifest.get("stage_telemetry", {}) if isinstance(artifact_manifest, dict) else {}
    stages = []
    for stage_id, label in (
        ("extraction", "Topology Extraction"),
        ("projection", "Tensor Projection"),
        ("topology", "TDA Filtration"),
        ("gnn", "Neural Encoder"),
        ("heuristics", "ALNS Optimisation"),
        ("business_case", "Business Case"),
        ("monte_carlo", "Monte Carlo"),
    ):
        record = telemetry.get(stage_id, {}) if isinstance(telemetry, dict) else {}
        if not record and stage_id == "monte_carlo" and not config.Runtime.ENABLE_MONTE_CARLO:
            continue
        stages.append(
            {
                "stageId": stage_id,
                "label": label,
                "status": record.get("status", "idle"),
                "startedAt": record.get("started_at"),
                "finishedAt": record.get("finished_at"),
                "durationSeconds": record.get("duration_seconds"),
                "details": record.get("extra", {}),
            }
        )
    return {
        "runRef": paths["runRef"],
        "state": run_status.get("state") or run_manifest.get("status") or "unknown",
        "currentStage": STAGE_LABELS.get(str(run_status.get("current_stage", "")), str(run_status.get("current_stage", ""))),
        "progress": run_status.get("progress_pct"),
        "startedAt": run_status.get("started_at") or run_manifest.get("started_at") or run_manifest.get("created_at"),
        "updatedAt": run_status.get("updated_at") or run_manifest.get("updated_at"),
        "finishedAt": run_status.get("finished_at") or run_manifest.get("finished_at"),
        "scenarioId": run_manifest.get("scenario_id") or DEFAULT_SCENARIO_ID,
        "mode": "anchored_single_site" if run_manifest.get("anchor_site") else "macro_discovery",
        "anchorRadiusKm": run_manifest.get("anchor_radius_km"),
        "candidateRegistryStatus": maps_candidate_registry.get("status"),
        "candidateCount": maps_candidate_registry.get("counts", {}).get("total_candidates", 0) if isinstance(maps_candidate_registry, dict) else 0,
        "tribunalStatus": "completed" if investment_verdict else "ready",
        "stages": stages,
        "paths": {
            "pipelineLog": str(_resolve_log_path(paths, "pipeline")),
            "tribunalLog": str(_resolve_log_path(paths, "tribunal")),
            "landintelLog": str(_resolve_log_path(paths, "landintel")),
        },
    }


def _build_provider_health(
    poi_registry: dict[str, Any] | None,
    maps_candidate_registry: dict[str, Any] | None,
    llm_status: dict[str, Any],
) -> list[dict[str, Any]]:
    discovery = (poi_registry or {}).get("land_intel_discovery", {}) if isinstance(poi_registry, dict) else {}
    provider = discovery.get("provider", {}) if isinstance(discovery, dict) else {}
    web_search = discovery.get("web_search", {}) if isinstance(discovery, dict) else {}
    primary_availability = web_search.get("primary_availability", {}) if isinstance(web_search, dict) else {}
    candidate_provider = (maps_candidate_registry or {}).get("provider", {}) if isinstance(maps_candidate_registry, dict) else {}
    return [
        {
            "provider": "Google Places",
            "status": provider.get("status", "idle"),
            "configured": bool(provider.get("configured", False)),
            "message": provider.get("message", "Google Places status unavailable."),
        },
        {
            "provider": "Brave Search",
            "status": web_search.get("status", primary_availability.get("status", "idle")),
            "configured": bool(primary_availability.get("configured", False)),
            "message": web_search.get("message", primary_availability.get("message", "Brave Search status unavailable.")),
        },
        {
            "provider": "Bright Data Maps",
            "status": candidate_provider.get("status", "idle"),
            "configured": bool(candidate_provider.get("configured", False)),
            "message": candidate_provider.get("message", "Bright Data status unavailable."),
        },
        {
            "provider": "LLM provider",
            "status": llm_status.get("status", "idle"),
            "configured": llm_status.get("activeProvider", "none") != "none",
            "message": llm_status.get("message", "LLM status unavailable."),
        },
    ]


def get_dashboard_raw(city_slug: str, run_ref: str | None = None) -> dict[str, Any]:
    paths = resolve_run_paths(city_slug, run_ref)
    run_manifest = read_artifact(paths["runManifest"])
    run_status = read_artifact(paths["runStatus"])
    poi_registry = read_artifact(paths["poiRegistry"])
    business_context = read_artifact(paths["businessContext"])
    master_plan = read_artifact(paths["masterPlan"])
    business_case_projection = read_artifact(paths["businessCaseProjection"])
    sensitivity_pareto = read_artifact(paths["sensitivityPareto"])
    topological_insights = read_artifact(paths["topologicalInsights"])
    artifact_manifest = read_artifact(paths["artifactManifest"])
    agent_reports = read_artifact(paths["agentReports"])
    investment_verdict = read_artifact(paths["investmentVerdict"])
    debate_transcript = read_artifact(paths["debateTranscript"])
    maps_candidate_registry = read_artifact(paths["mapsCandidateRegistry"])
    semantic_audit = read_artifact(paths.get("semanticAudit")) if paths.get("semanticAudit") else None
    policy_decisions = read_artifact(paths.get("policyDecisions")) if paths.get("policyDecisions") else None
    final_memo = read_text(paths["finalMemo"])
    llm_status = build_provider_status_payload()
    scenario = get_scenario_definition((run_manifest or {}).get("scenario_id"))
    run_trace = _build_run_trace(
        paths,
        run_manifest if isinstance(run_manifest, dict) else {},
        run_status if isinstance(run_status, dict) else {},
        artifact_manifest if isinstance(artifact_manifest, dict) else {},
        maps_candidate_registry if isinstance(maps_candidate_registry, dict) else {},
        investment_verdict if isinstance(investment_verdict, dict) else {},
    )
    return {
        "run_ref": paths["runRef"],
        "city_name": paths["cityName"],
        "city_slug": paths["citySlug"],
        "paths": serialize_paths(paths),
        "scenario": scenario.to_dict(),
        "poi_registry": poi_registry,
        "business_context": business_context,
        "master_plan": master_plan,
        "business_case_projection": business_case_projection,
        "sensitivity_pareto": sensitivity_pareto,
        "topological_insights": topological_insights,
        "run_manifest": run_manifest,
        "run_status": run_status,
        "artifact_manifest": artifact_manifest,
        "agent_reports": agent_reports,
        "investment_verdict": investment_verdict,
        "debate_transcript": debate_transcript,
        "maps_candidate_registry": maps_candidate_registry,
        "semantic_audit": semantic_audit,
        "policy_decisions": policy_decisions,
        "final_memo": final_memo,
        "llm_status": llm_status,
        "site": {
            "mode": run_trace["mode"],
            "scenarioId": scenario.scenario_id,
            "anchorInput": (run_manifest or {}).get("anchor_site") or scenario.default_anchor_site,
            "anchorLabel": (run_manifest or {}).get("anchor_label") or scenario.default_anchor_label,
            "searchRadiusKm": (run_manifest or {}).get("anchor_radius_km") or scenario.default_search_radius_km,
            "bbox": (run_manifest or {}).get("target_bbox"),
        },
        "discovery": {
            "dynamicPoiRegistryPath": str(paths["runDir"] / "02_interim" / "dynamic_poi_registry.json"),
            "candidateRegistryPath": str(paths["mapsCandidateRegistry"]),
            "providerHealth": (
                maps_candidate_registry.get("provider_health")
                if isinstance(maps_candidate_registry, dict) and maps_candidate_registry.get("provider_health")
                else _build_provider_health(
                    poi_registry if isinstance(poi_registry, dict) else {},
                    maps_candidate_registry if isinstance(maps_candidate_registry, dict) else {},
                    llm_status,
                )
            ),
            "graphPreflight": (run_manifest or {}).get("graph_preflight", {}),
        },
        "provenance": {
            "artifacts": serialize_paths(paths),
            "providerOverrides": (run_manifest or {}).get("provider_overrides", {}),
            "graphPreflight": (run_manifest or {}).get("graph_preflight", {}),
            "topologyBackendExpected": ((run_manifest or {}).get("graph_preflight") or {}).get("expectedBackend"),
        },
        "optimizer": {
            "executionMode": (master_plan or {}).get("execution_mode"),
            "selectedSite": (master_plan or {}).get("selected_site"),
            "financialProjection": (master_plan or {}).get("financial_projection"),
        },
        "tribunal": {
            "recommendation": (investment_verdict or {}).get("recommendation") if isinstance(investment_verdict, dict) else None,
            "roundsCompleted": (investment_verdict or {}).get("rounds_completed") if isinstance(investment_verdict, dict) else None,
            "memoAvailable": bool(final_memo),
            "semanticAuditStatus": (semantic_audit or {}).get("status") if isinstance(semantic_audit, dict) else None,
        },
        "runTrace": run_trace,
        "devex_excel_base64": read_base64(paths["devexExcelPath"]),
        "upgrading_csv_text": read_text(paths["upgradingCsvPath"]),
    }


def list_runs(city_slug: str) -> dict[str, Any]:
    manifest_path = SCENARIOS_DIR / resolve_existing_city_slug(city_slug) / "city_manifest.json"
    try:
        manifest = _read_json(manifest_path)
    except (FileNotFoundError, json.JSONDecodeError, OSError):
        return {"runs": [], "latestRunRef": None}
    runs = []
    for run in reversed(manifest.get("available_runs", [])):
        run_ref = run.get("run_ref") if isinstance(run, dict) else str(run)
        run_manifest = read_artifact(SCENARIOS_DIR / resolve_existing_city_slug(city_slug) / "runs" / str(run_ref) / "manifests" / "run_manifest.json") or {}
        runs.append(
            {
                "runRef": run_ref,
                "status": run.get("status") if isinstance(run, dict) else run_manifest.get("status", "unknown"),
                "createdAt": run.get("created_at") if isinstance(run, dict) else run_manifest.get("created_at"),
                "isLatest": run_ref == manifest.get("latest_successful_run_ref"),
                "scenarioId": run_manifest.get("scenario_id", DEFAULT_SCENARIO_ID),
                "mode": "anchored_single_site" if run_manifest.get("anchor_site") else "macro_discovery",
                "anchorLabel": run_manifest.get("anchor_label"),
                "anchorRadiusKm": run_manifest.get("anchor_radius_km"),
            }
        )
    return {"runs": runs, "latestRunRef": manifest.get("latest_successful_run_ref")}


def get_run_summary(city_slug: str, run_ref: str) -> dict[str, Any]:
    paths = resolve_run_paths(city_slug, run_ref)
    run_manifest = read_artifact(paths["runManifest"]) or {}
    run_status = read_artifact(paths["runStatus"]) or {}
    return {
        "runRef": paths["runRef"],
        "cityName": paths["cityName"],
        "citySlug": paths["citySlug"],
        "scenarioId": run_manifest.get("scenario_id", DEFAULT_SCENARIO_ID),
        "mode": "anchored_single_site" if run_manifest.get("anchor_site") else "macro_discovery",
        "status": run_status.get("state") or run_manifest.get("status"),
        "currentStage": STAGE_LABELS.get(str(run_status.get("current_stage", "")), str(run_status.get("current_stage", ""))),
        "createdAt": run_manifest.get("created_at"),
        "updatedAt": run_manifest.get("updated_at"),
        "anchorInput": run_manifest.get("anchor_site"),
        "anchorLabel": run_manifest.get("anchor_label"),
        "anchorRadiusKm": run_manifest.get("anchor_radius_km"),
    }


def get_run_trace(city_slug: str, run_ref: str) -> dict[str, Any]:
    paths = resolve_run_paths(city_slug, run_ref)
    return _build_run_trace(
        paths,
        read_artifact(paths["runManifest"]) or {},
        read_artifact(paths["runStatus"]) or {},
        read_artifact(paths["artifactManifest"]) or {},
        read_artifact(paths["mapsCandidateRegistry"]) or {},
        read_artifact(paths["investmentVerdict"]) or {},
    )


def delete_run(city_slug: str, run_ref: str) -> dict[str, Any]:
    run_ref = validate_run_ref(run_ref)
    resolved_city_slug = resolve_existing_city_slug(city_slug)
    run_dir = SCENARIOS_DIR / resolved_city_slug / "runs" / run_ref
    # Defence in depth: confirm the resolved path stays under the runs/ root.
    runs_root = (SCENARIOS_DIR / resolved_city_slug / "runs").resolve()
    if not str(run_dir.resolve()).startswith(str(runs_root)):
        raise HTTPException(status_code=400, detail="Invalid runRef")
    shutil.rmtree(run_dir, ignore_errors=True)

    manifest_path = SCENARIOS_DIR / resolved_city_slug / "city_manifest.json"
    manifest = _read_json(manifest_path)
    manifest["available_runs"] = [
        run for run in manifest.get("available_runs", []) if str(run.get("run_ref")) != run_ref
    ]
    if manifest.get("latest_successful_run_ref") == run_ref:
        completed_runs = [run for run in manifest["available_runs"] if run.get("status") == "completed"]
        manifest["latest_successful_run_ref"] = completed_runs[-1]["run_ref"] if completed_runs else None
    if manifest.get("active_run_ref") == run_ref:
        manifest["active_run_ref"] = manifest.get("latest_successful_run_ref")

    manifest_path.write_text(json.dumps(manifest, indent=4), encoding="utf-8")
    return {"deleted": True}


def get_pipeline_status(city_slug: str) -> dict[str, Any]:
    resolved_city_slug = resolve_existing_city_slug(city_slug)
    manifest_path = SCENARIOS_DIR / resolved_city_slug / "city_manifest.json"
    try:
        manifest = _read_json(manifest_path)
    except (FileNotFoundError, json.JSONDecodeError, OSError):
        return {"stage": None, "state": "idle"}
    target_ref = manifest.get("active_run_ref")
    if not target_ref:
        return {"stage": None, "state": "idle"}
    status_path = SCENARIOS_DIR / resolved_city_slug / "runs" / target_ref / "manifests" / "run_status.json"
    status = _read_json(status_path)
    raw_stage = str(status.get("current_stage", ""))
    return {
        "state": status.get("state") or status.get("status") or "running",
        "stage": STAGE_LABELS.get(raw_stage, raw_stage),
        "progress": status.get("progress_pct"),
    }


def resolve_python_path() -> Path:
    return PROJECT_ROOT / ".venv" / "Scripts" / "python.exe" if os.name == "nt" else PROJECT_ROOT / ".venv" / "bin" / "python"


def _open_log(path: Path) -> Any:
    path.parent.mkdir(parents=True, exist_ok=True)
    return open(path, "w", encoding="utf-8")


def _spawn_process(args: list[str], *, env: dict[str, str], log_path: Path, detached: bool = True) -> subprocess.Popen[str]:
    python = resolve_python_path()
    if not python.exists():
        raise FileNotFoundError(f"Python not found at: {python}")
    log_file = _open_log(log_path)
    creationflags = subprocess.DETACHED_PROCESS | subprocess.CREATE_NEW_PROCESS_GROUP if detached and os.name == "nt" else 0
    return subprocess.Popen(
        [str(python), *args],
        cwd=PROJECT_ROOT,
        env=env,
        stdin=subprocess.DEVNULL,
        stdout=log_file,
        stderr=log_file,
        text=True,
        creationflags=creationflags,
        start_new_session=detached and os.name != "nt",
    )


def _shared_env(*, testing_mode: bool = False) -> dict[str, str]:
    claude_key = resolve_claude_api_key() or ""
    openai_key = (resolve_openai_api_key() if is_openai_fallback_enabled() else None) or ""
    # Subprocess env dict requires all values to be strings — filter out any
    # None values that may come from os.environ on unusual platforms.
    base_env: dict[str, str] = {k: v for k, v in os.environ.items() if isinstance(v, str)}
    env = {
        **base_env,
        "PYTHONIOENCODING": "utf-8",
        "PYTHONUTF8": "1",
        "CLAUDE_API_KEY": claude_key,
        "ANTHROPIC_API_KEY": claude_key,
        "OPENAI_API_KEY": openai_key,
        "OPEN_AI_API_KEY": openai_key,
        # Disable LangSmith telemetry in all subprocesses regardless of what
        # the parent process environment inherited at server startup.
        "LANGCHAIN_TRACING_V2": "false",
        "LANGCHAIN_TRACING": "false",
    }
    if testing_mode:
        env["REOS_TESTING_MODE"] = "1"
    return env


def _approved_candidate_registry(city_slug: str, source_run_ref: str | None) -> tuple[str, int]:
    if not source_run_ref:
        return "", 0
    paths = resolve_run_paths(city_slug, source_run_ref)
    payload = read_artifact(paths["mapsCandidateRegistry"]) or {}
    staged = payload.get("candidates", []) if isinstance(payload, dict) else []
    approved_count = sum(
        1
        for candidate in staged
        if isinstance(candidate, dict)
        and str(candidate.get("approval_state", "")).strip().lower() == "approved"
        and bool(candidate.get("promote_to_optimizer", True))
    )
    return (str(paths["mapsCandidateRegistry"]) if approved_count > 0 else "", approved_count)


def execution_backend() -> str:
    return os.getenv("REOS_EXECUTION_BACKEND", "local_subprocess").strip().lower()


def _submit_academy_job(job: RunJob, *, message: str) -> dict[str, Any]:
    submitted = JOB_BUS.submit(job)
    return {
        "started": True,
        "queued": True,
        "message": message,
        "jobId": submitted.job_id,
        "job": submitted.to_dict(),
    }


def start_pipeline(
    city_slug: str,
    *,
    mode: str = "macro_discovery",
    scenario_id: str | None = None,
    source_run_ref: str | None = None,
    anchor_site: dict[str, float] | None = None,
    anchor_label: str | None = None,
    search_radius_km: float | None = None,
    provider_overrides: dict[str, Any] | None = None,
) -> dict[str, Any]:
    requested_anchored = mode in {"anchored_single_site", "anchored"}
    if requested_anchored:
        if not source_run_ref:
            raise RuntimeError(
                "Anchored pipeline launch requires sourceRunRef from a completed LandIntel discovery preflight."
            )
        if anchor_site is not None:
            source_anchor, _ = resolve_anchor(city_slug, source_run_ref)
            if (
                abs(float(anchor_site.get("lat", source_anchor["lat"])) - float(source_anchor["lat"])) > 1e-6
                or abs(float(anchor_site.get("lon", source_anchor["lon"])) - float(source_anchor["lon"])) > 1e-6
            ):
                raise RuntimeError(
                    "Anchored pipeline launch anchor does not match the approved discovery run. "
                    "Re-run LandIntel for the current coordinates, or relaunch from the matching sourceRunRef."
                )
        _approved_registry, approved_count = _approved_candidate_registry(city_slug, source_run_ref)
        if approved_count <= 0:
            raise RuntimeError(
                "Anchored pipeline launch requires at least one approved LandIntel candidate promoted from sourceRunRef."
            )
    if execution_backend() in {"academy", "redis_worker", "worker"}:
        scenario = get_scenario_definition(scenario_id)
        resolved_mode = "anchored_single_site" if mode in {"anchored_single_site", "anchored"} else "macro_discovery"
        resolved_radius_km = float(search_radius_km or scenario.default_search_radius_km)
        job = RunJob(
            job_type="pipeline",
            scenario_id=scenario.scenario_id,
            source_run_ref=source_run_ref,
            run_ref=None,
            priority="normal",
            idempotency_key=(
                f"pipeline:{scenario.scenario_id}:{resolved_mode}:"
                f"{json.dumps(anchor_site or {}, sort_keys=True)}:{resolved_radius_km}:"
                f"{json.dumps(provider_overrides or {}, sort_keys=True, default=str)}:{source_run_ref or ''}"
            ),
            payload={
                "citySlug": city_slug,
                "mode": resolved_mode,
                "scenarioId": scenario.scenario_id,
                "sourceRunRef": source_run_ref,
                "anchorSite": anchor_site,
                "anchorLabel": anchor_label,
                "searchRadiusKm": resolved_radius_km,
                "providerOverrides": provider_overrides or {},
            },
        )
        return _submit_academy_job(job, message="Pipeline job queued for Academy worker execution.")
    return _start_pipeline_local(
        city_slug,
        mode=mode,
        scenario_id=scenario_id,
        source_run_ref=source_run_ref,
        anchor_site=anchor_site,
        anchor_label=anchor_label,
        search_radius_km=search_radius_km,
        provider_overrides=provider_overrides,
    )


def _quota_env_from_overrides(provider_overrides: dict[str, Any] | None) -> dict[str, str]:
    """Bridge per-asset-class scoping from ``providerOverrides`` into the quota
    env the orchestrator already reads (the W5 ``_categories_to_emit``
    mechanism: ``REOS_PER_CATEGORY_QUOTAS_JSON`` + ``REOS_QUOTA_STRATEGY``).

    Used by the Autonomous Land Swarm so an Academy ``pipeline`` job can
    run exactly one asset-class category end-to-end through the real discovery
    pipeline, without a CLI flag. Returns an empty dict when no quotas are
    supplied (so normal runs are unchanged).
    """
    overrides = provider_overrides or {}
    quotas = overrides.get("perCategoryQuotas")
    if not isinstance(quotas, dict) or not quotas:
        return {}
    coerced: dict[str, int] = {}
    for key, value in quotas.items():
        try:
            coerced[str(key)] = int(value)
        except (TypeError, ValueError):
            continue
    if not coerced:
        return {}
    strategy = str(overrides.get("quotaStrategy") or "strict").strip().lower()
    return {
        "REOS_PER_CATEGORY_QUOTAS_JSON": json.dumps(coerced),
        "REOS_QUOTA_STRATEGY": strategy,
    }


def _start_pipeline_local(
    city_slug: str,
    *,
    mode: str = "macro_discovery",
    scenario_id: str | None = None,
    source_run_ref: str | None = None,
    anchor_site: dict[str, float] | None = None,
    anchor_label: str | None = None,
    search_radius_km: float | None = None,
    provider_overrides: dict[str, Any] | None = None,
) -> dict[str, Any]:
    scenario = get_scenario_definition(scenario_id)
    resolved_mode = "anchored_single_site" if mode in {"anchored_single_site", "anchored"} else "macro_discovery"
    resolved_city_name = scenario.city_name or CANONICAL_CITY_NAME
    args = [
        "-u",
        "-m",
        "src.pipeline_orchestrator",
        "--city",
        resolved_city_name,
        "--storage-mode",
        "versioned",
        "--cache-policy",
        "reuse",
        "--topology-mode",
        "landmark_witness",
        "--distance-backend",
        "mssp_sparse",
        "--thread-profile",
        "auto",
        "--scenario-id",
        scenario.scenario_id,
    ]
    if source_run_ref:
        args.extend(["--run-id", source_run_ref])
    resolved_anchor = anchor_site or scenario.default_anchor_site or DEFAULT_ANCHOR_SITE
    resolved_radius_km = float(search_radius_km or scenario.default_search_radius_km)
    operating_profile = resolve_site_operating_profile(scenario.scenario_id, resolved_anchor if isinstance(resolved_anchor, dict) else None)
    resolved_provider_overrides = dict(provider_overrides or {})
    if resolved_mode == "anchored_single_site":
        resolved_provider_overrides = {
            **resolved_provider_overrides,
            "site": {
                "label": str(anchor_label or scenario.default_anchor_label or "Anchored site"),
                "lat": float(resolved_anchor["lat"]),
                "lon": float(resolved_anchor["lon"]),
                "source_type": str(resolved_provider_overrides.get("source_type", "manual_coordinates")),
                "source_value": str(resolved_provider_overrides.get("source_value", "")),
            },
            "operatingProfile": operating_profile,
        }
    # The SpatialIntelligenceWorkflow entrypoint requires --anchor-site for BOTH
    # modes: anchored-single-site analyses the fixed site, while macro-discovery
    # runs Phase 0 discovery *around* the anchor within the radius. The swarm
    # always supplies a region anchor; without passing it the orchestrator aborts
    # immediately with "--anchor-site is required …" and the detached run produces
    # nothing (no run dir, no candidates, no KG writes).
    args.append(f"--anchor-site={float(resolved_anchor['lat'])},{float(resolved_anchor['lon'])}")
    args.append(f"--anchor-radius-km={resolved_radius_km}")
    _resolved_anchor_label = anchor_label or scenario.default_anchor_label
    if _resolved_anchor_label:
        args.append(f"--anchor-label={str(_resolved_anchor_label)}")
    if resolved_provider_overrides:
        args.extend(["--provider-overrides-json", json.dumps(resolved_provider_overrides)])

    approved_candidate_registry, approved_candidate_count = _approved_candidate_registry(city_slug, source_run_ref)
    synthetic_market_context = str(operating_profile.get("syntheticMarketContextPath", "")).strip()
    synthetic_market_context = str((PROJECT_ROOT / synthetic_market_context).resolve()) if synthetic_market_context else ""
    env = {
        **_shared_env(),
        "REOS_ENABLE_MONTE_CARLO": "1",
        "REOS_MONTE_CARLO_SIMULATIONS": "500",
        "REOS_MAPS_CANDIDATE_REGISTRY": approved_candidate_registry,
        "REOS_SYNTHETIC_MARKET_CONTEXT": synthetic_market_context,
        "REOS_HEURISTIC_LAND_PLAN_JSON": json.dumps(resolved_provider_overrides.get("discoveryPlan", {})),
        "REOS_SITE_OPERATING_PROFILE_JSON": json.dumps(operating_profile),
        "REOS_ASSET_KNOWLEDGE_MODE": str(operating_profile.get("knowledgeMode", "transferred_knowledge")),
        "REOS_ALLOW_INVENTORY_FALLBACK": "1" if bool(operating_profile.get("supportsInventoryFallback", False)) else "0",
        # Per-asset-class scoping bridge (W5 quota mechanism). Lets a caller —
        # notably the Autonomous Land Swarm — constrain a discovery run to
        # specific categories via providerOverrides instead of a CLI flag.
        **_quota_env_from_overrides(resolved_provider_overrides),
    }
    process = _spawn_process(args, env=env, log_path=PIPELINE_LOG_PATH, detached=True)
    time.sleep(0.4)
    process.poll()
    if process.returncode not in (None, 0):
        raise RuntimeError("Spatial pipeline failed to start.")
    # TD-003 — register the pipeline PID against its run_dir when one exists
    # (anchored mode supplies `source_run_ref`). Full-discovery runs do not
    # have a run_dir until the first stage materializes one, so they cannot
    # be registered here; cancellation in that mode falls back to the
    # cooperative mailbox flag exactly as before.
    if source_run_ref:
        try:
            paths_for_pid = resolve_run_paths(city_slug, source_run_ref)
            from src.agentic_layer.services.subprocess_tracker import get_default_tracker
            get_default_tracker().register(
                run_dir=paths_for_pid["runDir"],
                run_ref=str(paths_for_pid["runRef"]),
                pid=int(process.pid),
                kind="pipeline",
                spawn_command="src.pipeline_orchestrator",
            )
        except Exception as exc:
            import logging as _logging
            _logging.getLogger(__name__).warning(
                "TD-003 SubprocessTracker.register failed for pipeline run_ref=%s pid=%s: %s",
                source_run_ref, getattr(process, "pid", None), exc,
            )
    if resolved_mode == "anchored_single_site":
        message = (
            f"Anchored pipeline started with {approved_candidate_count} approved staged discoveries promoted into optimizer inputs. Poll /api/runs for completion."
            if approved_candidate_count > 0
            else "Anchored pipeline started at the requested anchor site. Poll /api/runs for completion."
        )
    else:
        message = "Full Discovery spatial pipeline started. Poll /api/runs for completion."
    return {
        "started": True,
        "message": message,
        "mode": resolved_mode,
        "runRef": source_run_ref,
        "scenarioId": scenario.scenario_id,
        "searchRadiusKm": resolved_radius_km if resolved_mode == "anchored_single_site" else None,
    }


def start_workflow(
    *,
    city_slug: str,
    scenario_id: str | None,
    anchor_site: dict[str, Any],
    discovery: dict[str, Any] | None,
    use_existing_registry: str | None,
    approval: dict[str, Any],
    tribunal: dict[str, Any] | None,
    pipeline_mode: str,
    pipeline_radius_km: float,
    skip_monte_carlo: bool,
    dry_run: bool,
    provider_overrides: dict[str, Any] | None = None,
    testing_mode: bool = False,
) -> dict[str, Any]:
    """Spawn the unified SpatialIntelligenceWorkflow as a subprocess.

    Mirrors the shape of :func:`_start_pipeline_local` but uses the new
    CLI flags that route through :class:`src.workflow.SpatialIntelligenceWorkflow`.
    The subprocess produces:

      * ``logs/pipeline.log`` — standard run log (unchanged contract)
      * ``logs/workflow.jsonl`` — new structured-event sidecar
      * ``manifests/workflow_summary.json`` — terminal summary

    Returns a small JSON dictionary the cockpit can poll for progress.
    """
    scenario = get_scenario_definition(scenario_id)
    resolved_city_name = scenario.city_name or CANONICAL_CITY_NAME
    args = [
        "-u",
        "-m",
        "src.pipeline_orchestrator",
        "--city",
        resolved_city_name,
        "--storage-mode",
        "versioned",
        "--cache-policy",
        "reuse",
        "--topology-mode",
        "landmark_witness",
        "--distance-backend",
        "mssp_sparse",
        "--thread-profile",
        "auto",
        "--scenario-id",
        scenario.scenario_id,
        "--anchor-site",
        f"{float(anchor_site['lat'])},{float(anchor_site['lon'])}",
        "--anchor-radius-km",
        str(pipeline_radius_km),
        "--approval-mode",
        str(approval.get("mode", "auto_approve_all")),
        "--minimum-approved",
        str(int(approval.get("minimumApproved", 1))),
    ]
    label = anchor_site.get("label") if isinstance(anchor_site, dict) else None
    if label:
        args.extend(["--anchor-label", str(label)])
    if approval.get("manifestPath"):
        args.extend(["--approval-manifest", str(approval["manifestPath"])])
    if approval.get("callbackTimeoutSeconds"):
        args.extend(["--approval-callback-timeout", str(int(approval["callbackTimeoutSeconds"]))])
    if use_existing_registry:
        args.append("--skip-discovery")
        args.extend(["--use-approved-registry", str(use_existing_registry)])
    if skip_monte_carlo:
        args.append("--skip-monte-carlo")
    if tribunal:
        args.append("--enable-tribunal")
        args.extend(["--tribunal-ensemble-runs", str(int(tribunal.get("ensembleRuns", 5)))])
    if dry_run:
        args.append("--dry-run")
    if provider_overrides:
        args.extend(["--provider-overrides-json", json.dumps(provider_overrides)])

    # Environment: same as the legacy pipeline launch, plus the strict
    # registry flag so the new strict mode is enabled when the workflow
    # owns the run end-to-end.
    env = {
        **_shared_env(testing_mode=testing_mode),
        "REOS_ENABLE_MONTE_CARLO": "0" if skip_monte_carlo else "1",
        "REOS_REQUIRE_APPROVED_REGISTRY": "1",
    }
    if discovery:
        if isinstance(discovery.get("tierScheduleKm"), list):
            env["REOS_LANDINTEL_TIER_SCHEDULE_KM"] = ",".join(
                str(float(km)) for km in discovery["tierScheduleKm"]
            )
        if isinstance(discovery.get("polyglotLanguages"), list):
            env["REOS_LANDINTEL_POLYGLOT_LANGUAGES"] = ",".join(discovery["polyglotLanguages"])
        if discovery.get("maxCandidates") is not None:
            env["REOS_LANDINTEL_MAX_CANDIDATES"] = str(int(discovery["maxCandidates"]))
        if discovery.get("allowInventoryFallback") is not None:
            env["REOS_LANDINTEL_ALLOW_INVENTORY_FALLBACK"] = (
                "1" if discovery["allowInventoryFallback"] else "0"
            )
        if discovery.get("allowLlmScoring") is not None:
            env["REOS_LANDINTEL_ALLOW_LLM_SCORING"] = "1" if discovery["allowLlmScoring"] else "0"
        if discovery.get("countryCode"):
            env["REOS_LANDINTEL_COUNTRY_CODE"] = str(discovery["countryCode"])

    process = _spawn_process(args, env=env, log_path=PIPELINE_LOG_PATH, detached=True)
    time.sleep(0.4)
    process.poll()
    if process.returncode not in (None, 0):
        raise RuntimeError("SpatialIntelligenceWorkflow failed to start.")

    return {
        "started": True,
        "message": (
            f"Workflow started ({approval.get('mode', 'auto_approve_all')} approval, "
            f"tribunal={'enabled' if tribunal else 'disabled'}, dry_run={dry_run})."
        ),
        "mode": pipeline_mode,
        "scenarioId": scenario.scenario_id,
        "pipelineRadiusKm": float(pipeline_radius_km),
        "tribunalEnabled": tribunal is not None,
        "dryRun": dry_run,
    }


def start_agentic(*, city_slug: str, run_ref: str | None = None, testing_mode: bool = False) -> dict[str, Any]:
    if execution_backend() in {"academy", "redis_worker", "worker"}:
        job = RunJob(
            job_type="tribunal",
            run_ref=run_ref,
            priority="normal",
            idempotency_key=f"tribunal:{city_slug}:{run_ref or 'latest'}",
            payload={"citySlug": city_slug, "runRef": run_ref},
        )
        return _submit_academy_job(job, message="Tribunal job queued for Academy worker execution.")
    return _start_agentic_local(city_slug=city_slug, run_ref=run_ref, testing_mode=testing_mode)


def _start_agentic_local(*, city_slug: str, run_ref: str | None = None, testing_mode: bool = False) -> dict[str, Any]:
    if not (resolve_claude_api_key() or (is_openai_fallback_enabled() and resolve_openai_api_key())):
        raise RuntimeError(
            "Tribunal cannot start because Claude is unavailable (missing CLAUDE_API_KEY / ANTHROPIC_API_KEY) "
            f"and {openai_fallback_unavailable_message()}"
        )
    run_summary = get_run_summary(city_slug, run_ref) if run_ref else {}
    anchor_label = run_summary.get("anchorLabel") or "the requested anchored site"
    prompt = (
        f"Evaluate the anchored land portfolio around {anchor_label}. "
        "Explicitly assess whether the anchor is justified, whether discovered nearby sources support the project, "
        "whether satellite timing is prudent, and whether evidence quality is sufficient for action. "
        "Produce a full investment verdict with debate tribunal."
    )
    run_ref_arg = f', run_ref="{run_ref}"' if run_ref else ""
    log_path = TRIBUNAL_LOG_PATH
    if run_ref:
        log_path = resolve_run_paths(city_slug, run_ref)["runDir"] / "logs" / "tribunal.log"
    script = "\n".join(
        [
            "from dotenv import load_dotenv; load_dotenv()",
            "from src.agentic_layer.graph.workflow import run_agentic_workflow",
            f'result = run_agentic_workflow({json.dumps(prompt)}, city={json.dumps(city_slug)}{run_ref_arg})',
            'print("Tribunal complete:", result.get("workflow_mode", "unknown"))',
        ]
    )
    process = _spawn_process(["-u", "-c", script], env=_shared_env(testing_mode=testing_mode), log_path=log_path, detached=True)
    time.sleep(0.5)
    process.poll()
    if process.returncode not in (None, 0):
        raise RuntimeError("Tribunal failed to start.")
    # TD-003 — register the tribunal PID so cancel_run can terminate it.
    if run_ref:
        try:
            paths_for_pid = resolve_run_paths(city_slug, run_ref)
            from src.agentic_layer.services.subprocess_tracker import get_default_tracker
            get_default_tracker().register(
                run_dir=paths_for_pid["runDir"],
                run_ref=str(paths_for_pid["runRef"]),
                pid=int(process.pid),
                kind="tribunal",
                spawn_command="src.agentic_layer.graph.workflow.run_agentic_workflow",
            )
        except Exception as exc:
            import logging as _logging
            _logging.getLogger(__name__).warning(
                "TD-003 SubprocessTracker.register failed for tribunal run_ref=%s pid=%s: %s",
                run_ref, getattr(process, "pid", None), exc,
            )
    return {"started": True, "runRef": run_ref}


def resolve_anchor(city_slug: str, run_ref: str | None = None) -> tuple[dict[str, float], dict[str, Any]]:
    paths = resolve_run_paths(city_slug, run_ref)
    master_plan = read_artifact(paths["masterPlan"]) or {}
    run_manifest = read_artifact(paths["runManifest"]) or {}
    scenario = get_scenario_definition(run_manifest.get("scenario_id"))
    selected_site = master_plan.get("selected_site", {}) if isinstance(master_plan, dict) else {}
    manifest_anchor = run_manifest.get("anchor_site", {}) if isinstance(run_manifest, dict) else {}
    return (
        {
            "lat": float(selected_site.get("input_wgs84_lat", manifest_anchor.get("lat", (scenario.default_anchor_site or DEFAULT_ANCHOR_SITE)["lat"]))),
            "lon": float(selected_site.get("input_wgs84_lon", manifest_anchor.get("lon", (scenario.default_anchor_site or DEFAULT_ANCHOR_SITE)["lon"]))),
        },
        paths,
    )


def run_maps_sweep(city_slug: str, run_ref: str | None = None, *, testing_mode: bool = False) -> dict[str, Any]:
    if execution_backend() in {"academy", "redis_worker", "worker"}:
        job = RunJob(
            job_type="landintel",
            run_ref=run_ref,
            priority="normal",
            idempotency_key=f"landintel:{city_slug}:{run_ref or 'latest'}",
            payload={"citySlug": city_slug, "runRef": run_ref},
        )
        return _submit_academy_job(job, message="LandIntel job queued for Academy worker execution.")
    return _run_maps_sweep_local(city_slug, run_ref, testing_mode=testing_mode)


def _run_maps_sweep_local(city_slug: str, run_ref: str | None = None, *, testing_mode: bool = False) -> dict[str, Any]:
    anchor_site, paths = resolve_anchor(city_slug, run_ref)
    run_manifest = read_artifact(paths["runManifest"]) or {}
    radius_km = float(run_manifest.get("anchor_radius_km", get_scenario_definition(run_manifest.get("scenario_id")).default_search_radius_km))
    provider_overrides = dict(run_manifest.get("provider_overrides", {})) if isinstance(run_manifest, dict) else {}
    provider_toggles = dict(provider_overrides.get("providers", {}))
    operating_profile = dict(provider_overrides.get("operatingProfile", {})) if isinstance(provider_overrides.get("operatingProfile", {}), dict) else {}
    discovery_plan = dict(provider_overrides.get("discoveryPlan", {})) if isinstance(provider_overrides.get("discoveryPlan", {}), dict) else {}
    fallback_override = os.getenv("REOS_LANDINTEL_ALLOW_INVENTORY_FALLBACK")
    if fallback_override is None:
        allow_inventory_fallback = bool(operating_profile.get("supportsInventoryFallback", False))
    else:
        allow_inventory_fallback = str(fallback_override or "").strip().lower() in {"1", "true", "yes", "on"}
    allow_llm_scoring = bool(provider_toggles.get("llm", True)) and not testing_mode
    pending_payload = {
        "status": "running",
        "run_ref": str(paths["runRef"]),
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "anchor_site": {"lat": float(anchor_site["lat"]), "lon": float(anchor_site["lon"])},
        "target_bbox": build_anchor_bbox((float(anchor_site["lat"]), float(anchor_site["lon"])), radius_km=radius_km),
        "provider": {
            "provider": "land_intel_agent",
            "configured": True,
            "status": "running",
            "message": "LandIntel sweep is running for the selected anchored site.",
        },
        "message": "LandIntel sweep started.",
        "discovery_plan": discovery_plan,
        "counts": {
            "total_candidates": 0,
            "provider_candidates": 0,
            "inventory_candidates": 0,
            "approved": 0,
            "rejected": 0,
            "needs_review": 0,
            "pending_review": 0,
        },
        "candidates": [],
    }
    Path(paths["mapsCandidateRegistry"]).parent.mkdir(parents=True, exist_ok=True)
    Path(paths["mapsCandidateRegistry"]).write_text(json.dumps(pending_payload, indent=2), encoding="utf-8")

    def _mark_landintel_failed(message: str) -> dict[str, Any]:
        failed_payload = {
            **pending_payload,
            "status": "failed",
            "message": message,
            "provider": {
                **pending_payload["provider"],
                "status": "failed",
                "message": message,
            },
        }
        Path(paths["mapsCandidateRegistry"]).write_text(json.dumps(failed_payload, indent=2), encoding="utf-8")
        status_path = Path(paths["runStatus"])
        run_status = read_artifact(status_path) or {}
        if not isinstance(run_status, dict):
            run_status = {}
        run_status.update(
            {
                "status": "discovery_failed",
                "state": "discovery_failed",
                "workflow_state": "draft_discovery",
                "progress_pct": max(5, int(run_status.get("progress_pct", 5) or 5)),
                "current_stage": "LandIntel discovery failed",
                "error": message,
                "updated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            }
        )
        status_path.parent.mkdir(parents=True, exist_ok=True)
        status_path.write_text(json.dumps(run_status, indent=2), encoding="utf-8")
        return {
            "started": False,
            "generated": False,
            "status": "failed",
            "runRef": paths["runRef"],
            "message": message,
            "data": failed_payload,
        }

    script = "\n".join(
        [
            "from dotenv import load_dotenv; load_dotenv()",
            "import json",
            "from pathlib import Path",
            "from src.agentic_layer.land_intel_agent import LandIntelAgent",
            f"LandIntelAgent().build_maps_candidate_registry(run_dir=Path({json.dumps(str(paths['runDir']))}), run_ref={json.dumps(paths['runRef'])}, anchor_lat={anchor_site['lat']}, anchor_lon={anchor_site['lon']}, radius_km={radius_km}, discovery_plan=json.loads({json.dumps(json.dumps(discovery_plan))}), allow_inventory_fallback={str(allow_inventory_fallback)}, allow_llm_scoring={str(allow_llm_scoring)})",
        ]
    )
    try:
        process = _spawn_process(["-u", "-c", script], env=_shared_env(testing_mode=testing_mode), log_path=paths["runDir"] / "logs" / "landintel.log", detached=True)
    except Exception as exc:
        return _mark_landintel_failed(f"LandIntel maps sweep could not be spawned: {exc}")
    time.sleep(0.4)
    process.poll()
    if process.returncode not in (None, 0):
        return _mark_landintel_failed("LandIntel maps sweep exited during startup. Inspect logs/landintel.log for details.")
    # Phase 10 (G-16 / TD-003) — register the spawned PID so a later cancel
    # can SIGTERM (and SIGKILL after a 10s grace) the running subprocess.
    try:
        from src.agentic_layer.services.subprocess_tracker import get_default_tracker
        get_default_tracker().register(
            run_dir=paths["runDir"],
            run_ref=str(paths["runRef"]),
            pid=int(process.pid),
            kind="landintel",
            spawn_command="LandIntelAgent.build_maps_candidate_registry",
        )
    except Exception as exc:
        # Never fail the sweep on a registration hiccup.
        import logging as _logging
        _logging.getLogger(__name__).warning(
            "Phase-10 SubprocessTracker.register failed for run_ref=%s pid=%s: %s",
            paths.get("runRef"), getattr(process, "pid", None), exc,
        )
    return {
        "started": True,
        "generated": False,
        "status": "running",
        "runRef": paths["runRef"],
        "data": pending_payload,
    }


def initialize_draft_run(
    city_slug: str,
    *,
    scenario_id: str | None,
    site: dict[str, Any],
    search_radius_km: float,
    provider_overrides: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Create the run-local filesystem contract used before math artifacts exist."""
    scenario = get_scenario_definition(scenario_id)
    resolved_city_slug = str(city_slug or CANONICAL_CITY_SLUG)
    scenario_dir = SCENARIOS_DIR / resolved_city_slug
    runs_dir = scenario_dir / "runs"
    base_ref = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    run_ref = base_ref
    suffix = 1
    while (runs_dir / run_ref).exists():
        suffix += 1
        run_ref = f"{base_ref}-{suffix}"

    run_dir = runs_dir / run_ref
    for path in (run_dir / "04_agentic", run_dir / "logs", run_dir / "manifests", run_dir / "02_interim", run_dir / "03_processed"):
        path.mkdir(parents=True, exist_ok=True)

    anchor_site = {
        "lat": float(site["lat"]),
        "lon": float(site["lon"]),
    }
    anchor_label = str(site.get("label") or scenario.default_anchor_label or "Anchored site")
    overrides = dict(provider_overrides or {})
    operating_profile = resolve_site_operating_profile(scenario.scenario_id, anchor_site)
    overrides["site"] = {
        "label": anchor_label,
        "lat": anchor_site["lat"],
        "lon": anchor_site["lon"],
        "source_type": str(site.get("source_type", overrides.get("source_type", "manual_coordinates"))),
        "source_value": str(site.get("source_value", overrides.get("source_value", ""))),
    }
    overrides["operatingProfile"] = operating_profile

    now = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    city_manifest_path = scenario_dir / "city_manifest.json"
    existing_manifest = read_artifact(city_manifest_path) or {}
    available_runs = list(existing_manifest.get("available_runs", [])) if isinstance(existing_manifest, dict) else []
    # Normalize for checking existence
    refs = [r.get("run_ref") if isinstance(r, dict) else str(r) for r in available_runs]
    if run_ref not in refs:
        available_runs.insert(0, {
            "run_ref": run_ref,
            "status": "discovery_preflight",
            "created_at": now
        })
    active_runs = list(existing_manifest.get("active_runs", [])) if isinstance(existing_manifest, dict) else []
    if run_ref not in active_runs:
        active_runs.insert(0, run_ref)
    graph_preflight = build_graph_preflight_report(
        build_run_context(
            city_name=scenario.city_name or CANONICAL_CITY_NAME,
            storage_mode="versioned",
            run_id=run_ref,
            anchor_site=(anchor_site["lat"], anchor_site["lon"]),
            anchor_label=anchor_label,
            anchor_radius_km=float(search_radius_km),
            scenario_key=scenario.scenario_id,
            provider_overrides=overrides,
        )
    )
    overrides["graphPreflight"] = graph_preflight
    city_manifest = {
        **(existing_manifest if isinstance(existing_manifest, dict) else {}),
        "city_name": scenario.city_name or CANONICAL_CITY_NAME,
        "city_slug": resolved_city_slug,
        "active_run_ref": run_ref,
        "active_runs": active_runs,
        "available_runs": available_runs,
        "created_at": existing_manifest.get("created_at", now) if isinstance(existing_manifest, dict) else now,
        "updated_at": now,
    }
    city_manifest_path.parent.mkdir(parents=True, exist_ok=True)
    city_manifest_path.write_text(json.dumps(city_manifest, indent=2), encoding="utf-8")

    target_bbox = build_anchor_bbox((anchor_site["lat"], anchor_site["lon"]), radius_km=float(search_radius_km))
    run_manifest = {
        "run_ref": run_ref,
        "run_id": run_ref,
        "city_name": scenario.city_name or CANONICAL_CITY_NAME,
        "city_slug": resolved_city_slug,
        "status": "discovery_preflight",
        "progress_pct": 5,
        "current_stage": "LandIntel discovery preflight",
        "scenario_id": scenario.scenario_id,
        "anchor_site": anchor_site,
        "anchor_label": anchor_label,
        "anchor_radius_km": float(search_radius_km),
        "target_bbox": target_bbox,
        "target_bbox_center": {"lat": anchor_site["lat"], "lon": anchor_site["lon"]},
        "graph_preflight": graph_preflight,
        "provider_overrides": overrides,
        "created_at": now,
        "updated_at": now,
    }
    run_status = {
        "status": "discovery_preflight",
        "state": "discovery_preflight",
        "progress_pct": 5,
        "current_stage": "LandIntel discovery preflight",
        "run_ref": run_ref,
        "workflow_state": "draft_discovery",
        "graph_preflight": run_manifest["graph_preflight"],
        "updated_at": now,
    }
    run_manifest["workflow_state"] = "draft_discovery"
    (run_dir / "manifests" / "run_manifest.json").write_text(json.dumps(run_manifest, indent=2), encoding="utf-8")
    (run_dir / "manifests" / "run_status.json").write_text(json.dumps(run_status, indent=2), encoding="utf-8")

    return {
        "citySlug": resolved_city_slug,
        "runRef": run_ref,
        "runDir": run_dir,
        "scenarioId": scenario.scenario_id,
        "searchRadiusKm": float(search_radius_km),
        "runManifest": run_manifest,
        "runStatus": run_status,
    }


def run_maps_sweep_for_site(
    city_slug: str,
    *,
    scenario_id: str | None,
    site: dict[str, Any],
    search_radius_km: float,
    provider_overrides: dict[str, Any] | None = None,
    testing_mode: bool = False,
) -> dict[str, Any]:
    """Create a discovery-preflight run and start LandIntel before the math pipeline."""

    draft = initialize_draft_run(
        city_slug,
        scenario_id=scenario_id,
        site=site,
        search_radius_km=search_radius_km,
        provider_overrides=provider_overrides,
    )
    result = _run_maps_sweep_local(str(draft["citySlug"]), str(draft["runRef"]), testing_mode=testing_mode)
    if not result.get("runRef"):
        result["runRef"] = draft["runRef"]
    return {
        **result,
        "mode": "discovery_preflight",
        "scenarioId": draft["scenarioId"],
        "searchRadiusKm": float(search_radius_km),
        "message": result.get("message") or "LandIntel discovery preflight started. Approve candidates before launching the anchored pipeline with sourceRunRef.",
    }


def update_candidate_reviews(city_slug: str, run_ref: str | None, updates: list[dict[str, str]]) -> dict[str, Any]:
    _anchor, paths = resolve_anchor(city_slug, run_ref)
    raw = read_artifact(paths["mapsCandidateRegistry"])
    if not isinstance(raw, dict):
        raise RuntimeError("Maps candidate registry does not exist for this run yet.")
    candidates = raw.get("candidates", [])
    if not isinstance(candidates, list):
        candidates = []
    update_map = {str(item["candidateId"]): str(item["approvalState"]) for item in updates}
    next_candidates = []
    for candidate in candidates:
        if not isinstance(candidate, dict):
            next_candidates.append(candidate)
            continue
        candidate_id = str(candidate.get("candidate_id", ""))
        approval_state = update_map.get(candidate_id)
        if approval_state:
            next_candidates.append(
                {
                    **candidate,
                    "approval_state": approval_state,
                    "promote_to_optimizer": approval_state == "approved",
                }
            )
        else:
            next_candidates.append(candidate)
    counts = {
        "total_candidates": len(next_candidates),
        "provider_candidates": sum(1 for candidate in next_candidates if isinstance(candidate, dict) and "brightdata" in str(candidate.get("provider", ""))),
        "inventory_candidates": sum(1 for candidate in next_candidates if isinstance(candidate, dict) and str(candidate.get("provider", "")) == "reference_inventory"),
        "approved": sum(1 for candidate in next_candidates if isinstance(candidate, dict) and candidate.get("approval_state") == "approved"),
        "rejected": sum(1 for candidate in next_candidates if isinstance(candidate, dict) and candidate.get("approval_state") == "rejected"),
        "needs_review": sum(1 for candidate in next_candidates if isinstance(candidate, dict) and candidate.get("approval_state") == "needs_review"),
        "pending_review": sum(1 for candidate in next_candidates if isinstance(candidate, dict) and candidate.get("approval_state") == "pending_review"),
    }
    next_payload = {
        **raw,
        "counts": counts,
        "candidates": next_candidates,
    }
    Path(paths["mapsCandidateRegistry"]).write_text(json.dumps(next_payload, indent=2), encoding="utf-8")
    return {"started": False, "updated": True, "data": next_payload}


def get_logs(log_type: str, lines: int = 50, run_ref: str | None = None, city_slug: str | None = None) -> dict[str, Any]:
    log_files = {
        "pipeline": PIPELINE_LOG_PATH,
        "tribunal": TRIBUNAL_LOG_PATH,
        "landintel": LANDINTEL_LOG_PATH,
    }
    log_path = log_files.get(log_type)
    if log_path is None:
        raise ValueError(f"Unknown log type: {log_type}")
    if run_ref and city_slug:
        try:
            paths = resolve_run_paths(city_slug, run_ref)
            log_path = _resolve_log_path(paths, log_type)
        except FileNotFoundError:
            pass
    content = read_text(log_path) or ""
    all_lines = content.splitlines()
    return {
        "type": log_type,
        "runRef": run_ref,
        "lines": "\n".join(all_lines[-lines:]),
        "totalLines": len(all_lines),
        "exists": log_path.exists(),
        "path": str(log_path),
    }
