"""FastAPI backend for Platform LandIntel."""
from __future__ import annotations

import asyncio
import json
import os
from collections.abc import AsyncGenerator
from typing import Any, Literal

import anthropic
import httpx
from fastapi import Depends, FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field
from sse_starlette.sse import EventSourceResponse

from src.agentic_layer.claude_provider import (
    _write_provider_status,
    build_provider_status_payload,
    is_openai_fallback_enabled,
    openai_fallback_unavailable_message,
    resolve_claude_api_key,
    resolve_openai_api_key,
)
from src.config.settings import slugify_city_name
from src.runtime.academy.job_bus import build_job_bus
from src.runtime.academy.mailbox import mailbox_for_run
from src.runtime.academy.schemas import RunJob
from src.runtime.graphectory import GraphectoryAuditor
from src.runtime.policy import PolicyEngine
from src.runtime.security.auth import (
    AuthContext,
    assert_secure_auth,
    auth_enforced,
    require_role,
    resolve_auth_context,
)

# TD-001 — RBAC scopes. The dev/off mode short-circuits to a pass-through
# context with all four roles, so these declarations are inert until the
# operator sets `REOS_AUTH_MODE=api_key` or `REOS_AUTH_MODE=oidc`.
RBAC_OPERATOR = Depends(require_role("operator", "admin"))
RBAC_ANALYST = Depends(require_role("analyst", "operator", "admin"))
RBAC_ADMIN = Depends(require_role("admin"))
from .portfolio_service import (
    EfficientFrontierRequest,
    PortfolioOptimizationRequest,
    compute_efficient_frontier,
    run_portfolio_optimization,
)
from .service import (
    CANONICAL_CITY_NAME,
    DATA_ROOT,
    DEFAULT_ANCHOR_SITE,
    RUN_REPOSITORY,
    delete_run,
    get_dashboard_raw,
    get_logs,
    get_pipeline_status,
    get_provider_health_payload,
    get_run_summary,
    get_run_trace,
    get_scenario_catalog,
    list_runs,
    read_artifact,
    read_text,
    resolve_run_paths,
    run_maps_sweep,
    run_maps_sweep_for_site,
    serialize_paths,
    start_agentic,
    start_pipeline,
    update_candidate_reviews,
)
from .site_service import (
    build_site_dashboard_response,
    build_site_preview_response,
    simulate_site_what_if,
)

CITY_SLUG = slugify_city_name(CANONICAL_CITY_NAME)
JOB_BUS = build_job_bus(data_root=DATA_ROOT)
POLICY_ENGINE = PolicyEngine()
GRAPHECTORY_AUDITOR = GraphectoryAuditor()

# Discovery launched via the API shares the deep async/provider stack; give it
# recursion headroom so it doesn't tip past CPython's default 1000-frame limit
# (see src/runtime/recursion.py for the full rationale).
from src.runtime.recursion import ensure_recursion_headroom  # noqa: E402

ensure_recursion_headroom()

app = FastAPI(title="Platform LandIntel API", version="0.2.0")

# CORS origins are env-driven (D-010). Default to the local cockpit ports; set
# REOS_CORS_ORIGINS (comma-separated) to the real origin(s) in production.
_CORS_ORIGINS = [
    origin.strip()
    for origin in os.getenv(
        "REOS_CORS_ORIGINS", "http://localhost:3077,http://localhost:3000"
    ).split(",")
    if origin.strip()
]

app.add_middleware(
    CORSMiddleware,
    allow_origins=_CORS_ORIGINS,
    allow_methods=["GET", "POST", "DELETE"],
    allow_headers=["*"],
)


@app.on_event("startup")
async def _enforce_secure_auth() -> None:
    # Fail-closed: refuse to boot an open auth posture in production (D-002),
    # and validate the rest of the security/infra config at boot (D-057).
    assert_secure_auth()
    from src.config.typed_settings import get_settings

    get_settings().validate_startup()


@app.middleware("http")
async def optional_auth_middleware(request, call_next):
    if auth_enforced():
        request.state.auth = resolve_auth_context(request)
    return await call_next(request)


# MCP API-key guard: enforced only when REOS_MCP_API_KEY is set
_MCP_RATE_WINDOW: dict[str, list[float]] = {}

@app.middleware("http")
async def mcp_auth_and_rate_middleware(request, call_next):
    if not request.url.path.startswith("/api/v1/mcp"):
        return await call_next(request)
    required_key = os.getenv("REOS_MCP_API_KEY", "")
    if required_key:
        if request.headers.get("x-api-key", "") != required_key:
            from fastapi.responses import JSONResponse
            return JSONResponse(status_code=401, content={"detail": "Invalid or missing X-Api-Key"})
    # Simple per-IP sliding-window rate limit: 10 req/min.
    # Bounded memory (D-008): drop IPs whose window has emptied, and cap the
    # number of tracked IPs so a spray of distinct source IPs cannot grow the
    # dict without limit.
    import time
    client_ip = request.client.host if request.client else "unknown"
    now = time.monotonic()
    window = [t for t in _MCP_RATE_WINDOW.get(client_ip, []) if now - t < 60.0]
    if len(window) >= 10:
        from fastapi.responses import JSONResponse
        return JSONResponse(status_code=429, content={"detail": "MCP rate limit exceeded (10 req/min)"})
    window.append(now)
    _MCP_RATE_WINDOW[client_ip] = window
    # Evict any other IPs whose windows have fully expired.
    if len(_MCP_RATE_WINDOW) > 1024:
        for ip in [k for k, v in _MCP_RATE_WINDOW.items()
                   if k != client_ip and (not v or now - v[-1] >= 60.0)]:
            _MCP_RATE_WINDOW.pop(ip, None)
    return await call_next(request)


class AnchorSiteRequest(BaseModel):
    lat: float = Field(..., ge=-90.0, le=90.0)
    lon: float = Field(..., ge=-180.0, le=180.0)
    label: str | None = None


class SiteContractRequest(BaseModel):
    label: str | None = None
    lat: float = Field(..., ge=-90.0, le=90.0)
    lon: float = Field(..., ge=-180.0, le=180.0)
    source_type: str = "manual_coordinates"
    source_value: str = ""


class ScenarioRequest(BaseModel):
    mode: Literal["macro_discovery", "anchored_single_site"] = "macro_discovery"
    scenarioId: str | None = None
    sourceRunRef: str | None = None
    anchorSite: AnchorSiteRequest | None = None
    searchRadiusKm: float | None = Field(default=None, gt=0.0, le=250.0)
    providerOverrides: dict[str, Any] = Field(default_factory=dict)
    testingMode: bool = False


class SiteProviderOptions(BaseModel):
    maps: bool = True
    web: bool = True
    rag: bool = True
    llm: bool = True


class SiteExecutionOptions(BaseModel):
    runLandIntel: bool = True
    runAsset: bool = True
    runTribunal: bool = True
    runMonteCarlo: bool = True


class AnchoredRunRequest(BaseModel):
    mode: Literal["anchored_single_site"] = "anchored_single_site"
    scenarioId: str | None = None
    sourceRunRef: str | None = None
    site: SiteContractRequest
    searchRadiusKm: float = Field(..., gt=0.0, le=250.0)
    providers: SiteProviderOptions = Field(default_factory=SiteProviderOptions)
    options: SiteExecutionOptions = Field(default_factory=SiteExecutionOptions)
    testingMode: bool = False


class SitePreviewRequest(BaseModel):
    scenarioId: str | None = None
    site: SiteContractRequest
    searchRadiusKm: float = Field(..., gt=0.0, le=250.0)
    providers: SiteProviderOptions = Field(default_factory=SiteProviderOptions)


class WhatIfSimulationRequest(BaseModel):
    servicing_cost_delta_eur_sqm: float | None = None
    capex_delta_pct: float | None = None
    electricity_price_delta_eur_mwh: float | None = None
    carbon_price_delta_eur_ton: float | None = None
    asset_availability_delta_pct: float | None = None
    prompt: str | None = None
    # TD-012 — when true, the endpoint queues a full pipeline rerun as
    # an Academy job and returns the queued job id instead of running
    # the deterministic micro-simulation. The deltas (servicing cost, CAPEX,
    # electricity, carbon, asset availability) are propagated to the job payload
    # as provider overrides so the full rerun reflects the operator's
    # scenario change.
    fullRerun: bool = False


class AgenticRequest(BaseModel):
    runRef: str | None = None
    testingMode: bool = False


class ReviewUpdate(BaseModel):
    candidateId: str
    approvalState: Literal["pending_review", "approved", "rejected", "needs_review"]


class WorkflowDiscoveryRequest(BaseModel):
    radiusKm: float = Field(default=50.0, gt=0.0, le=250.0)
    tierScheduleKm: list[float] = Field(default_factory=lambda: [25.0, 50.0, 75.0, 100.0])
    polyglotLanguages: list[str] = Field(default_factory=lambda: ["en"])
    maxCandidates: int = Field(default=200, gt=0, le=2000)
    allowInventoryFallback: bool = False
    allowLlmScoring: bool = True
    countryCode: str | None = None


class WorkflowApprovalRequest(BaseModel):
    mode: Literal["auto_approve_all", "manifest", "interactive_cli", "api_callback"] = "auto_approve_all"
    manifestPath: str | None = None
    callbackTimeoutSeconds: int = Field(default=1800, gt=0, le=86400)
    minimumApproved: int = Field(default=1, ge=0)


class WorkflowTribunalRequest(BaseModel):
    specialists: list[str] = Field(
        default_factory=lambda: ["regulatory", "environmental", "community", "contract"]
    )
    ensembleRuns: int = Field(default=5, gt=0, le=15)
    allowWebEnrichment: bool = False


class WorkflowRequest(BaseModel):
    """Top-level request body for the new POST /api/v1/workflows endpoint.

    Composes Phase 0 (discovery) + Approval Gate + Phase 1 (pipeline) +
    Phase 2 (tribunal, opt-in) into a single API call. The shape is the
    successor to the legacy ``ScenarioRequest``/``AnchoredRunRequest``
    bodies; both of those endpoints remain available during the v1.x
    deprecation window (D7).
    """

    citySlug: str | None = None
    scenarioId: str | None = None
    anchorSite: AnchorSiteRequest
    discovery: WorkflowDiscoveryRequest | None = None
    useExistingRegistry: str | None = None
    approval: WorkflowApprovalRequest = Field(default_factory=WorkflowApprovalRequest)
    tribunal: WorkflowTribunalRequest | None = None
    pipelineMode: Literal["macro_discovery", "anchored_single_site"] = "anchored_single_site"
    pipelineRadiusKm: float = Field(default=50.0, gt=0.0, le=250.0)
    skipMonteCarlo: bool = False
    dryRun: bool = False
    providerOverrides: dict[str, Any] = Field(default_factory=dict)


class LandIntelRequest(BaseModel):
    action: Literal["maps_sweep", "update_reviews"] = "maps_sweep"
    runRef: str | None = None
    scenarioId: str | None = None
    site: SiteContractRequest | None = None
    searchRadiusKm: float | None = Field(default=None, gt=0.0, le=250.0)
    providers: SiteProviderOptions = Field(default_factory=SiteProviderOptions)
    updates: list[ReviewUpdate] = Field(default_factory=list)
    testingMode: bool = False
    # Phase 12 (G-20 / G-25) — operator-supplied budget cap + run profile.
    # Both are optional; omit to preserve legacy unbounded behavior.
    budgetUnits: int | None = Field(default=None, gt=0)
    providerStrategy: str | None = None
    allowInventoryFallback: bool | None = None
    runProfile: Literal["development", "staging", "production"] | None = None


class ChatRequest(BaseModel):
    question: str
    runRef: str | None = None


class EntityOverrideRequest(BaseModel):
    """Phase 15 (G-22) — operator-supplied entity merge directive.

    The Decision Room calls this when an analyst spots two KG entities
    that the deterministic + embedding layer left split. The override is
    persisted to disk and consulted *first* by the resolver on every
    subsequent run, so the merge sticks across runs without rewriting
    the existing KG (the next upsert of the override's source name lands
    on the override's target id).
    """

    countryIso2: str = Field(min_length=2, max_length=2)
    queryName: str = Field(min_length=1)
    targetEntityId: str = Field(min_length=1)
    operator: str = Field(min_length=1)
    reason: str = Field(default="")


class EntityOverrideRemoveRequest(BaseModel):
    countryIso2: str = Field(min_length=2, max_length=2)
    queryName: str = Field(min_length=1)


class LlmStatusEventRequest(BaseModel):
    status: str
    provider: str
    stage: str
    message: str
    fallback_provider: str | None = None


class JobSubmitRequest(BaseModel):
    jobType: Literal["pipeline", "landintel", "tribunal", "what_if", "meta_tool"]
    scenarioId: str | None = None
    runRef: str | None = None
    sourceRunRef: str | None = None
    payload: dict[str, Any] = Field(default_factory=dict)
    priority: Literal["low", "normal", "high"] = "normal"
    idempotencyKey: str | None = None
    testingMode: bool = False


class FieldFeedbackRequest(BaseModel):
    run_ref: str
    task_index: int
    target: str
    coordinates: str
    verified: bool
    actual_gdv_local: float | None = None
    notes: str = ""
    submitted_by: str = "analyst"


class FieldFeedbackResponse(BaseModel):
    feedback_id: int | None
    run_ref: str
    task_index: int
    reward_signal: float
    stored: bool
    # RLAIF → KG: optional flag indicating whether the human correction
    # was injected into FAISS for future runs. Additive; omitted callers
    # won't notice it's there.
    rag_injected: bool = False


@app.get("/api/v1/dashboard")
async def get_dashboard(runRef: str | None = Query(default=None)) -> dict[str, Any]:
    try:
        return get_dashboard_raw(CITY_SLUG, runRef)
    except FileNotFoundError:
        return {
            "run_ref": None,
            "city_name": CANONICAL_CITY_NAME,
            "city_slug": CITY_SLUG,
            "status": "empty",
            "message": "No active scenario run found. Please initialize a run from the Decision Room.",
        }
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.get("/api/v1/dashboard/typed")
async def get_dashboard_typed(runRef: str | None = Query(default=None)) -> dict[str, Any]:
    """TD-005 — return the typed `DashboardPayload` (camelCase, Pydantic).

    This endpoint formalizes the contract between the FastAPI backend and
    the Next.js frontend. Phase-1 fields are fully populated by the
    backend (meta, financial, pricing, landintel, tribunalSummary,
    provenance, candidateRegistry, anchoredSummary, qualitySignals,
    cognitive, runStages). Phase-2 fields (mapPoints, mapArcs,
    temporalPhases, devex) are emitted as empty/default so the BFF can
    keep populating them from the legacy ``transformers.ts`` until those
    transformations are ported. ``partial=True`` flags the rollout
    window.
    """
    from src.api.dashboard_dto import build_dashboard_payload_dto

    try:
        bundle = get_dashboard_raw(CITY_SLUG, runRef)
    except FileNotFoundError:
        return {
            "runRef": None,
            "status": "empty",
            "message": (
                "No active scenario run found. Please initialize a run from the Decision Room."
            ),
            "partial": True,
        }
    if bundle.get("status") == "empty":
        return {
            "runRef": None,
            "status": "empty",
            "message": bundle.get("message"),
            "partial": True,
        }
    try:
        payload = build_dashboard_payload_dto(bundle=bundle)
    except Exception as exc:  # noqa: BLE001 — surface the error to the caller
        raise HTTPException(status_code=500, detail=f"Dashboard DTO build failed: {exc}") from exc
    return payload.model_dump(by_alias=True, exclude_none=False)


@app.post("/api/v1/jobs")
async def submit_job(req: JobSubmitRequest, _: Any = RBAC_OPERATOR) -> dict[str, Any]:
    job = RunJob(
        job_type=req.jobType,
        scenario_id=req.scenarioId,
        run_ref=req.runRef,
        source_run_ref=req.sourceRunRef,
        payload=req.payload,
        priority=req.priority,
        idempotency_key=req.idempotencyKey,
    )
    submitted = JOB_BUS.submit(job)
    # Ensure background processes know if it's testing mode
    if req.testingMode:
        os.environ["REOS_TESTING_MODE"] = "1"
    return {"job": submitted.to_dict(), "events": JOB_BUS.events(submitted.job_id)}


@app.get("/api/v1/jobs/{job_id}")
async def get_job(job_id: str) -> dict[str, Any]:
    job = JOB_BUS.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Job not found")
    return {"job": job.to_dict()}


@app.get("/api/v1/jobs/{job_id}/events")
async def get_job_events(job_id: str) -> dict[str, Any]:
    if JOB_BUS.get(job_id) is None:
        raise HTTPException(status_code=404, detail="Job not found")
    return {"jobId": job_id, "events": JOB_BUS.events(job_id)}


@app.get("/api/v1/jobs/{job_id}/stream")
async def stream_job_events(job_id: str) -> EventSourceResponse:
    """Server-Sent Events stream for real-time job event updates."""
    if JOB_BUS.get(job_id) is None:
        raise HTTPException(status_code=404, detail="Job not found")

    _terminal = {"completed", "failed", "cancelled"}

    async def event_generator() -> AsyncGenerator[dict[str, Any]]:
        seen_count = 0
        while True:
            events = JOB_BUS.events(job_id)
            new_events = events[seen_count:]
            for ev in new_events:
                yield {"event": ev.get("eventType", "message"), "data": json.dumps(ev)}
                if ev.get("eventType") in _terminal:
                    return
            seen_count = len(events)
            await asyncio.sleep(0.5)

    return EventSourceResponse(event_generator())


@app.get("/api/v1/runs/stage-history")
async def get_stage_history(limit: int = Query(default=5, ge=1, le=20)) -> dict[str, Any]:
    """Return per-stage duration history across the last N completed runs."""

    from .service import SCENARIOS_DIR, resolve_existing_city_slug

    city_slug = resolve_existing_city_slug(CITY_SLUG)
    runs_dir = SCENARIOS_DIR / city_slug / "runs"
    history: dict[str, list[dict[str, Any]]] = {}

    if not runs_dir.exists():
        return {"stageHistory": history}

    run_refs = sorted(
        [d.name for d in runs_dir.iterdir() if d.is_dir()],
        reverse=True,
    )[:limit]

    for run_ref in run_refs:
        manifest_path = runs_dir / run_ref / "manifests" / "artifact_manifest.json"
        try:
            import json as _json
            raw = manifest_path.read_text(encoding="utf-8")
            manifest = _json.loads(raw)
        except (FileNotFoundError, ValueError, OSError):
            continue
        telemetry = manifest.get("stage_telemetry", {}) if isinstance(manifest, dict) else {}
        for stage_id, record in (telemetry.items() if isinstance(telemetry, dict) else []):
            duration = record.get("duration_seconds") if isinstance(record, dict) else None
            if duration is not None:
                history.setdefault(stage_id, []).append({
                    "runRef": run_ref,
                    "durationSeconds": duration,
                    "completedAt": record.get("finished_at") if isinstance(record, dict) else None,
                })

    return {"stageHistory": history}


@app.post("/api/v1/jobs/{job_id}/cancel")
async def cancel_job(job_id: str, _: Any = RBAC_OPERATOR) -> dict[str, Any]:
    job = JOB_BUS.cancel(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Job not found")

    # TD-003 — terminate every tracked subprocess for this job's run_ref
    # (landintel, pipeline, tribunal). SIGTERM first, SIGKILL after a
    # 10-second grace. `kind=None` instructs the tracker to terminate
    # every kind that was registered for this run.
    terminations: list[dict[str, Any]] = []
    if job.run_ref:
        try:
            from src.agentic_layer.services.subprocess_tracker import (
                terminate_run_subprocess,
            )
            from src.api.service import CITY_SLUG as _CITY_SLUG
            from src.api.service import resolve_run_paths
            paths = resolve_run_paths(_CITY_SLUG, job.run_ref)
            terminations = terminate_run_subprocess(
                run_dir=paths["runDir"], kind=None, grace_seconds=10.0
            )
        except FileNotFoundError:
            terminations = []
        except Exception as exc:
            terminations = [{"error": str(exc)}]
    return {"cancelled": True, "job": job.to_dict(), "terminations": terminations}


@app.get("/api/v1/runs/{run_ref}/mailbox")
async def get_run_mailbox(run_ref: str) -> dict[str, Any]:
    mailbox = mailbox_for_run(DATA_ROOT / "runtime" / "academy", run_ref)
    return {"runRef": run_ref, "messages": mailbox.read()}


@app.post("/api/v1/runs/{run_ref}/cancel")
async def cancel_run(run_ref: str, _: Any = RBAC_OPERATOR) -> dict[str, Any]:
    mailbox = mailbox_for_run(DATA_ROOT / "runtime" / "academy", run_ref)
    message = mailbox.append("cancel_requested", {"runRef": run_ref})
    cancelled_jobs = JOB_BUS.cancel_run(run_ref)
    # TD-003 — terminate every tracked subprocess for this run_ref so
    # cancellation actually halts the work, not just leaves a cooperative
    # flag in the mailbox. `kind=None` covers pipeline + tribunal +
    # landintel; the previous landintel-only filter would let pipeline
    # and tribunal subprocesses continue consuming resources.
    terminations: list[dict[str, Any]] = []
    try:
        from src.agentic_layer.services.subprocess_tracker import (
            terminate_run_subprocess,
        )
        from src.api.service import CITY_SLUG as _CITY_SLUG
        from src.api.service import resolve_run_paths
        paths = resolve_run_paths(_CITY_SLUG, run_ref)
        terminations = terminate_run_subprocess(
            run_dir=paths["runDir"], kind=None, grace_seconds=10.0
        )
    except FileNotFoundError:
        terminations = []
    except Exception as exc:
        terminations = [{"error": str(exc)}]
    return {
        "runRef": run_ref,
        "cancelRequested": True,
        "message": message,
        "cancelledJobs": [job.to_dict() for job in cancelled_jobs],
        "terminations": terminations,
    }


@app.get("/api/v1/scenarios")
async def get_scenarios() -> dict[str, Any]:
    return get_scenario_catalog()


@app.get("/api/v1/presets")
async def get_presets() -> dict[str, Any]:
    return get_scenario_catalog()


@app.get("/api/v1/runs")
async def get_runs() -> dict[str, Any]:
    return list_runs(CITY_SLUG)


@app.get("/api/v1/swarm/insights")
async def get_swarm_insights_route(
    limit: int = Query(default=50, ge=1, le=200),
) -> dict[str, Any]:
    """Autonomous Land Swarm telemetry for the cockpit panel (P4).

    Reads the `swarm.jsonl` sidecar + current swarm posture. Safe when the
    swarm has never run (empty `cycles`).
    """
    from src.runtime.swarm.insights import swarm_insights

    return swarm_insights(limit=limit)


@app.get("/api/v1/swarm/telemetry")
async def get_swarm_telemetry_route(
    limit: int = Query(default=50, ge=1, le=200),
) -> dict[str, Any]:
    """Mission Control (M5) — spend, model mix, throughput, and the live
    agent-tree for the autonomous swarm cockpit. Read-only; safe when the swarm
    has never run (zeros)."""
    from src.runtime.swarm.mission_control import swarm_telemetry

    return swarm_telemetry(limit=limit)


@app.get("/api/v1/swarm/candidates")
async def get_swarm_candidates_route(
    asset_class: str | None = Query(default=None),
    country: str | None = Query(default=None),
    limit: int = Query(default=5000, ge=1, le=20000),
) -> dict[str, Any]:
    """Flow-1 candidate map (B): GeoJSON FeatureCollection of geocoded KG
    entities, optionally filtered by asset class / country."""
    from src.runtime.swarm.candidate_map import candidate_geojson

    return candidate_geojson(
        asset_class=asset_class, country_iso2=country, limit=limit
    )


@app.get("/api/v1/swarm/voids")
async def get_swarm_voids_route() -> dict[str, Any]:
    """LandIntel topological void polygons (probable vacant land) from the most
    recent land-discovery run, as a GeoJSON FeatureCollection. Read-only and
    defensive — an empty, valid collection when no land run has produced voids
    yet (so the cockpit Map's Voids overlay renders nothing offline)."""
    from src.runtime.swarm.voids import voids_geojson

    return voids_geojson()


class SwarmRunRequest(BaseModel):
    """Cockpit launch request (Phase C): focus the autonomous walk on chosen
    countries with chosen provider families."""

    model_config = {"populate_by_name": True}  # accept both snake_case and camelCase

    countries: list[str] = Field(min_length=1, description="ISO-3166-1 alpha-2 codes to focus the walk on")
    provider: Literal["claude", "deepseek"] = "deepseek"
    geo_provider: Literal["google", "free"] = Field(default="free", alias="geoProvider")
    # Ordered list of web search providers — first available wins, then falls through.
    # e.g. ["tavily", "brave", "deepseek_ddg"] means: try Tavily first, then Brave, then DDG.
    web_search_providers: list[str] = Field(
        default=["tavily", "deepseek_ddg"],
        alias="webSearchProviders",
        description="Ordered web search providers (first available wins, falls through)",
    )
    mode: Literal["shadow", "live"] = "live"
    workers: int = Field(default=1, ge=1, le=8)
    # Wall-clock stop in hours. 0 = unlimited (run until Stop or, if
    # stop_when_exhausted, until the discovery walk is exhausted).
    hours: float = Field(default=12.0, ge=0, le=72)
    # Autonomy: when True the daemon stops itself once the discovery walk is
    # exhausted (no new regions/candidates for a few cycles). Combinable with a
    # max-time — whichever fires first.
    stop_when_exhausted: bool = Field(default=False, alias="stopWhenExhausted")
    # Default False → the durable H3 walk resumes across runs. Set True to
    # deliberately restart the global walk from scratch.
    reset_regions: bool = Field(default=False, alias="resetRegions")
    # Discovery depth — H3 region resolution. Higher = smaller cells = MORE
    # territory covered per country = richer data, but scales cost. 2 ≈ ~365km
    # (coarse, ~1-2 cells/country), 3 ≈ ~140km, 4 ≈ ~50km (deep, many cells).
    region_resolution: int = Field(default=2, ge=2, le=6, alias="regionResolution")
    # Per-run money fuse (USD). 0 = uncapped. The daemon pauses the day cleanly
    # if spend hits this ceiling. Defaults to the profile's protective value.
    usd_ceiling: float = Field(default=50.0, ge=0, le=10000, alias="usdCeiling")


@app.post("/api/v1/swarm/run")
async def start_swarm_run_route(req: SwarmRunRequest, _: Any = RBAC_OPERATOR) -> dict[str, Any]:
    """Start a country-scoped, model-chosen autonomous swarm run (daemon +
    worker), detached so it outlives this process. 409 if one is already active."""
    from src.api.swarm_service import start_swarm_run

    try:
        return start_swarm_run(
            countries=req.countries,
            provider=req.provider,
            geo_provider=req.geo_provider,
            web_search_providers=req.web_search_providers,
            mode=req.mode,
            workers=req.workers,
            hours=req.hours,
            stop_when_exhausted=req.stop_when_exhausted,
            reset_regions=req.reset_regions,
            region_resolution=req.region_resolution,
            usd_ceiling=req.usd_ceiling,
        )
    except ValueError as exc:
        # "already active" → 409 Conflict; bad input → 400.
        status = 409 if "already active" in str(exc) else 400
        raise HTTPException(status_code=status, detail=str(exc)) from exc


@app.post("/api/v1/swarm/stop")
async def stop_swarm_run_route(_: Any = RBAC_OPERATOR) -> dict[str, Any]:
    """Stop the active swarm run (SIGTERM the daemon + worker). Budget + KG
    persist, so a later run resumes the walk cleanly."""
    from src.api.swarm_service import stop_swarm_run

    return stop_swarm_run()


@app.get("/api/v1/swarm/run-status")
async def swarm_run_status_route() -> dict[str, Any]:
    """Whether a swarm run is active (daemon + worker liveness) plus the latest
    cycle posture. Read-only; safe when nothing has ever run."""
    from src.api.swarm_service import swarm_run_status

    return swarm_run_status()


@app.get("/api/v1/swarm/web-search-status")
async def web_search_status_route() -> dict[str, Any]:
    """Live health of web search providers from the running daemon's log.

    Parses the latest swarm log for WebSearch lines and returns per-provider
    success/failure counts + last error. The frontend Monitor tab polls this
    to explain why searches are failing."""
    import glob, re

    logs_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(__file__))), "logs")
    log_pattern = os.path.join(logs_dir, "swarm_*.log")
    logs = sorted(glob.glob(log_pattern), reverse=True)
    if not logs:
        return {"providers": {}, "summary": "no logs yet"}

    health: dict[str, dict[str, Any]] = {}
    total_searches = 0
    with open(logs[0], "r") as fh:
        # Read last ~500KB of log (recent enough for live status)
        fh.seek(0, 2)
        size = fh.tell()
        fh.seek(max(0, size - 512_000))
        for line in fh:
            if "WebSearch:" not in line:
                continue
            total_searches += 1
            # Parse: "WebSearch: serper returned 5 results in 2.3s"
            m = re.search(r"WebSearch:\s+(\w+)\s+(returned \d+ results|returned 0 results|FAILED)", line)
            if not m:
                continue
            provider = m.group(1)
            outcome = m.group(2)
            entry = health.setdefault(provider, {"success": 0, "failure": 0, "lastError": ""})
            if "FAILED" in outcome:
                entry["failure"] += 1
                err_m = re.search(r"FAILED.*?:\s+(.*?)\s+—", line)
                if err_m:
                    entry["lastError"] = err_m.group(1)[:120]
            elif "returned 0 results" in outcome:
                entry["failure"] += 1
            else:
                entry["success"] += 1

    # Check if any provider has a dead key (403/422/401 in last error)
    for p, h in health.items():
        last = h.get("lastError", "")
        if any(code in last for code in ("403", "401", "422", "Unauthorized", "invalid token")):
            h["keyDead"] = True

    return {
        "providers": health,
        "totalSearches": total_searches,
        "lastLog": os.path.basename(logs[0]),
    }


@app.get("/api/v1/swarm/sessions")
async def get_swarm_sessions_route(
    limit: int = Query(default=50, ge=1, le=200),
) -> dict[str, Any]:
    """Monitor · History — past + active run sessions (newest first) with derived
    outcomes (duration, cycles, regions, USD spent, candidates discovered). The
    newest still-open session reports `running` only when the daemon/worker is
    actually alive. Read-only; safe when nothing has ever run."""
    from src.api.swarm_service import is_running
    from src.runtime.swarm.sessions import swarm_sessions

    return swarm_sessions(limit=limit, daemon_alive=is_running())


# ── Tier-2 Trace Observability ──────────────────────────────────────────────


@app.get("/api/v1/swarm/traces")
async def get_traces_route(
    limit: int = Query(default=20, ge=1, le=100),
) -> dict[str, Any]:
    """Return recent trace summaries from the in-memory ring buffer.

    Each summary includes trace_id, span count, ok/error breakdown, services
    involved, total latency, and timestamps. Safe when tracing is disabled or
    no traces have been recorded (returns an empty list)."""
    from src.runtime.trace_observability import recent_traces, _TRACE_ENABLED

    if not _TRACE_ENABLED:
        return {"traces": [], "traceEnabled": False}
    return {"traces": recent_traces(limit=limit), "traceEnabled": True}


@app.get("/api/v1/swarm/traces/{trace_id}")
async def get_trace_tree_route(trace_id: str) -> dict[str, Any]:
    """Return the full nested span tree for a completed trace.

    Returns ``{trace_id, span_count, root_spans: [{..., children: [...]}]}``
    with parent-child nesting. Each span carries name, service, status, latency,
    and metadata (model, provider, tokens, cost, region, asset class, …).
    Returns 404 when the trace is not found."""
    from src.runtime.trace_observability import export_trace_tree, _TRACE_ENABLED

    if not _TRACE_ENABLED:
        raise HTTPException(status_code=404, detail="Trace observability is disabled")
    tree = export_trace_tree(trace_id)
    if tree is None:
        raise HTTPException(status_code=404, detail=f"Trace '{trace_id}' not found")
    return tree


# ── LLM Wiki (Self-Improving Memory / Drift layer) ────────────────────────────


@app.get("/api/v1/swarm/wiki")
async def get_swarm_wiki_index(_: Any = RBAC_ANALYST) -> dict[str, Any]:
    """Return the index of compiled LLM-Wiki entries: a list of all section /
    name pairs currently on disk.  Read-only; safe when no consolidation has
    ever run (returns an empty list)."""
    from src.runtime.swarm.consolidation_daemon import LLMWikiStore

    store = LLMWikiStore()
    entries: list[dict[str, str]] = []
    if store.wiki_dir.is_dir():
        for path in sorted(store.wiki_dir.glob("**/*.md")):
            rel = path.relative_to(store.wiki_dir)
            entries.append(
                {
                    "section": str(rel.parent) if rel.parent != rel.parent.parent else "root",
                    "name": rel.stem,
                    "path": str(rel),
                    "sizeBytes": str(path.stat().st_size),
                    "modifiedAt": path.stat().st_mtime.__format__(""),
                }
            )
    return {"entries": entries, "count": len(entries)}


@app.get("/api/v1/swarm/wiki/{section}/{name}")
async def get_swarm_wiki_section(
    section: str, name: str, _: Any = RBAC_ANALYST
) -> dict[str, Any]:
    """Fetch the Markdown content of a specific LLM-Wiki entry by its
    ``section`` directory and ``name`` (without extension).  Returns 404
    when the entry does not exist yet."""
    from src.runtime.swarm.consolidation_daemon import LLMWikiStore

    store = LLMWikiStore()
    content = store.get_section(section, name)
    if content is None:
        raise HTTPException(
            status_code=404,
            detail=f"Wiki entry '{section}/{name}' does not exist yet. Run a consolidation cycle first.",
        )
    return {"section": section, "name": name, "content": content}


@app.post("/api/v1/swarm/wiki/consolidate")
async def trigger_consolidation_route(
    force: bool = Query(default=False),
    _: Any = RBAC_OPERATOR,
) -> dict[str, Any]:
    """Manually trigger the overnight consolidation daemon (Drift layer).
    Set ``force=true`` to synthesize even when no new logs exist.
    Returns a summary of the consolidation run.  Safe to call multiple times —
    the daemon is idempotent."""
    from src.runtime.swarm.consolidation_daemon import ConsolidationDaemon

    daemon = ConsolidationDaemon()
    return daemon.run_consolidation(force=force)


# ── Land Discovery Run Store ──────────────────────────────────────────────────


@app.get("/api/v1/swarm/land-runs")
async def list_land_runs_route(
    limit: int = Query(default=50, ge=1, le=500),
    country: str | None = Query(default=None),
    asset_class: str | None = Query(default=None),
    _: Any = RBAC_ANALYST,
) -> dict[str, Any]:
    """List recent land discovery runs (LandDiscoveryOrchestrator) with
    per-run summary: candidates, portfolio sites, clusters, top arbitrage
    spread, macro regime, and fast-track eligible count.

    Filters: ``country`` (ISO-2) and ``asset_class`` narrow the result.
    Returns newest-first; safe when no land run has completed yet.
    """
    from src.runtime.swarm.land_run_store import list_land_runs, land_runs_summary

    runs = list_land_runs(limit=limit, country_iso2=country, asset_class=asset_class)
    summary = land_runs_summary(limit=min(limit, 20))
    return {"runs": runs, "total": len(runs), "summary": summary}


@app.get("/api/v1/swarm/land-runs/latest")
async def get_latest_land_run_route(
    country: str | None = Query(default=None),
    asset_class: str | None = Query(default=None),
    _: Any = RBAC_ANALYST,
) -> dict[str, Any]:
    """Return the index entry for the most-recent land discovery run
    (optionally scoped by country and asset_class). Returns an empty dict
    when no run has completed yet."""
    from src.runtime.swarm.land_run_store import latest_land_run

    entry = latest_land_run(country_iso2=country, asset_class=asset_class)
    return entry or {}


@app.get("/api/v1/swarm/land-runs/{run_ref}")
async def get_land_run_route(
    run_ref: str,
    _: Any = RBAC_ANALYST,
) -> dict[str, Any]:
    """Return the FULL result dict for a specific land discovery run —
    all 24 stage outputs including land_candidates (with per-candidate
    fast_track_profile, title_profile, utility_access_bundle, street_view_audit,
    arbitrage_tier), optimal_portfolio, clusters, arbitrage_matrix,
    macro_regime, demand_profile, kg_graft_summary, and stage_status.

    Returns 404 when the run_ref is not found in the store.
    """
    from fastapi import HTTPException

    from src.runtime.swarm.land_run_store import read_land_run

    result = read_land_run(run_ref)
    if result is None:
        raise HTTPException(status_code=404, detail=f"Land run {run_ref!r} not found")
    return result


@app.get("/api/v1/swarm/land-runs/{run_ref}/portfolio")
async def get_land_run_portfolio_route(
    run_ref: str,
    _: Any = RBAC_ANALYST,
) -> dict[str, Any]:
    """Return only the portfolio and arbitrage sections from a land run —
    lighter payload for cockpit portfolio panels."""
    from fastapi import HTTPException

    from src.runtime.swarm.land_run_store import read_land_run

    result = read_land_run(run_ref)
    if result is None:
        raise HTTPException(status_code=404, detail=f"Land run {run_ref!r} not found")
    return {
        "runRef": result.get("run_ref"),
        "countryIso2": result.get("country_iso2"),
        "regionLabel": result.get("region_label"),
        "assetClass": result.get("asset_class"),
        "optimalPortfolio": result.get("optimal_portfolio") or [],
        "portfolioSummary": result.get("portfolio_summary") or {},
        "clusters": result.get("clusters") or [],
        "arbitrageMatrix": result.get("arbitrage_matrix") or [],
        "macroRegime": result.get("macro_regime") or {},
        "demandProfile": result.get("demand_profile") or {},
        "counts": result.get("counts") or {},
    }


@app.get("/api/v1/swarm/land-runs/{run_ref}/candidates")
async def get_land_run_candidates_route(
    run_ref: str,
    limit: int = Query(default=100, ge=1, le=2000),
    fast_track_only: bool = Query(default=False, alias="fastTrackOnly"),
    min_arbitrage_tier: str | None = Query(default=None, alias="minArbitrageTier"),
    _: Any = RBAC_ANALYST,
) -> dict[str, Any]:
    """Return enriched land candidates for a run, with all 24-stage
    per-parcel fields: fast_track_profile, title_profile,
    utility_access_bundle, street_view_audit, arbitrage_tier, tod_premium,
    financing_scenarios, and owner_network."""
    from fastapi import HTTPException

    from src.runtime.swarm.land_run_store import read_land_run

    result = read_land_run(run_ref)
    if result is None:
        raise HTTPException(status_code=404, detail=f"Land run {run_ref!r} not found")

    candidates = list(result.get("land_candidates") or [])
    if fast_track_only:
        candidates = [c for c in candidates if (c.get("fast_track_profile") or {}).get("fast_track_eligible")]
    tier_order = {"A+": 0, "A": 1, "B": 2, "C": 3, "D": 4, "unranked": 5}
    if min_arbitrage_tier:
        min_idx = tier_order.get(min_arbitrage_tier, 5)
        candidates = [c for c in candidates if tier_order.get(c.get("arbitrage_tier", "unranked"), 5) <= min_idx]

    return {
        "runRef": result.get("run_ref"),
        "countryIso2": result.get("country_iso2"),
        "total": len(candidates),
        "candidates": candidates[:limit],
    }


@app.get("/api/v1/kg/graph")
async def get_kg_graph_route(
    country: str | None = Query(default=None),
    asset_class: str | None = Query(default=None),
    predicates: str | None = Query(default=None),
    min_confidence: float = Query(default=0.0, ge=0.0, le=1.0),
    since_run: str | None = Query(default=None),
    limit: int = Query(default=1500, ge=1, le=20000),
    focus: str | None = Query(default=None),
    depth: int = Query(default=1, ge=1, le=3),
    _: Any = RBAC_ANALYST,
) -> dict[str, Any]:
    """Flow-1 Graph tab — the cross-run Knowledge Graph as ``{nodes, links}`` for
    react-force-graph. Filters (country / asset class / predicates / min_confidence
    / since_run) are applied server-side; ``limit`` caps the node count (ranked by
    degree) with a ``truncated`` flag. ``focus`` (an entity id) switches to ego/
    expand mode — that node + its neighbours within ``depth`` hops, uncapped — for
    click-to-expand. Read-only; safe on an empty KG."""
    from src.api.kg_service import kg_graph

    return kg_graph(
        country=country,
        asset_class=asset_class,
        predicates=predicates,
        min_confidence=min_confidence,
        since_run=since_run,
        limit=limit,
        focus=focus,
        depth=depth,
    )


@app.get("/api/v1/kg/stats")
async def get_kg_stats_route(_: Any = RBAC_ANALYST) -> dict[str, Any]:
    """Flow-1 Graph tab headline stats — counts by asset class / country /
    predicate / entity-type + a cumulative growth series (so the cockpit can show
    the KG growing). Read-only; safe on an empty KG."""
    from src.api.kg_service import kg_stats

    return kg_stats()


@app.get("/api/v1/runs/{run_ref}")
async def get_run(run_ref: str) -> dict[str, Any]:
    try:
        return get_run_summary(CITY_SLUG, run_ref)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.get("/api/v1/runs/{run_ref}/trace")
async def get_run_trace_route(run_ref: str) -> dict[str, Any]:
    try:
        return get_run_trace(CITY_SLUG, run_ref)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.get("/api/v1/runs/{run_ref}/logs")
async def get_run_logs_route(
    run_ref: str,
    type: Literal["pipeline", "tribunal", "landintel"] = Query(default="pipeline"),
    lines: int = Query(default=80, ge=1, le=1000),
) -> dict[str, Any]:
    try:
        return get_logs(type, lines, run_ref=run_ref, city_slug=CITY_SLUG)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.delete("/api/v1/runs")
async def delete_runs(runRef: str = Query(...), _: Any = RBAC_OPERATOR) -> dict[str, Any]:
    try:
        return delete_run(CITY_SLUG, runRef)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.get("/api/v1/pipeline/status")
async def pipeline_status() -> dict[str, Any]:
    return get_pipeline_status(CITY_SLUG)


# Terminal pipeline states — the SSE stream emits one final snapshot for
# any of these and then closes. "running" / None / unknown states keep
# the stream open so the browser sees progress in real time.
_PIPELINE_TERMINAL_STATES: set[str] = {"idle", "completed", "failed", "cancelled"}

# Stream tunables. Kept module-level so tests can monkeypatch them to
# short values without redefining the endpoint.
_PIPELINE_STREAM_POLL_INTERVAL_SECONDS: float = 1.0
_PIPELINE_STREAM_HEARTBEAT_EVERY: int = 10  # heartbeat once every N polls
_PIPELINE_STREAM_MAX_DURATION_SECONDS: float = 60 * 30  # safety cap


def _pipeline_snapshot_key(snapshot: dict[str, Any]) -> tuple[Any, Any, Any]:
    """De-dup key for status snapshots. Two snapshots are 'the same'
    iff their (state, stage, progress) triple is identical — that's the
    minimum the UI rebinds on, so anything finer would be a wasted
    network event."""
    return (snapshot.get("state"), snapshot.get("stage"), snapshot.get("progress"))


@app.get("/api/v1/pipeline/stream")
async def stream_pipeline_status() -> EventSourceResponse:
    """Roadmap 5.1 (Step 16) — Server-Sent Events for pipeline status.

    Replaces the 3-second polling loop the dashboard used to run against
    ``/api/v1/pipeline/status``. The stream:

      • Emits an immediate ``status`` event on connect (so the UI has
        the current snapshot without waiting for the first state change).
      • Emits a ``status`` event whenever the ``(state, stage, progress)``
        triple changes — that's the minimum the dashboard rebinds on.
      • Emits a ``heartbeat`` event every ``_PIPELINE_STREAM_HEARTBEAT_EVERY``
        polls so reverse proxies don't close the connection on idle.
      • Closes after emitting one final ``status`` event when the
        pipeline reaches a terminal state (idle / completed / failed /
        cancelled).
      • Has a safety cap (``_PIPELINE_STREAM_MAX_DURATION_SECONDS``) so
        a stuck pipeline can't keep a client connection open forever.

    The polling endpoint (``/api/v1/pipeline/status``) is preserved
    unchanged so older clients and the polling fallback path keep
    working.
    """

    async def event_generator() -> AsyncGenerator[dict[str, Any]]:
        loop = asyncio.get_event_loop()
        start_ts = loop.time()
        last_key: tuple[Any, Any, Any] | None = None
        heartbeat_counter = 0
        # Emit-then-poll loop. We emit on every change AND once at the
        # start so the first frame is delivered with no perceptible
        # latency.
        while True:
            try:
                snapshot = get_pipeline_status(CITY_SLUG)
            except Exception as exc:  # noqa: BLE001 — disk error must not kill the stream
                snapshot = {"state": "error", "stage": str(exc), "progress": None}
            key = _pipeline_snapshot_key(snapshot)
            if key != last_key:
                yield {"event": "status", "data": json.dumps(snapshot)}
                last_key = key

            if str(snapshot.get("state") or "").lower() in _PIPELINE_TERMINAL_STATES:
                # Terminal state: deliver the final snapshot (already
                # yielded above if it changed) and close. Sending an
                # explicit "complete" sentinel makes the client's
                # close-on-terminal logic trivial.
                yield {"event": "complete", "data": json.dumps(snapshot)}
                return

            heartbeat_counter += 1
            if heartbeat_counter >= _PIPELINE_STREAM_HEARTBEAT_EVERY:
                yield {"event": "heartbeat", "data": json.dumps({"ts": loop.time()})}
                heartbeat_counter = 0

            if (loop.time() - start_ts) > _PIPELINE_STREAM_MAX_DURATION_SECONDS:
                yield {"event": "timeout", "data": json.dumps({"reason": "max_duration"})}
                return

            await asyncio.sleep(_PIPELINE_STREAM_POLL_INTERVAL_SECONDS)

    return EventSourceResponse(event_generator())


@app.post("/api/v1/pipeline")
async def pipeline(req: ScenarioRequest, _: Any = RBAC_OPERATOR) -> dict[str, Any]:
    try:
        payload = req.model_dump(exclude_none=True)
        anchor_site = payload.get("anchorSite") or None
        if req.mode == "anchored_single_site" and anchor_site is None:
            anchor_site = DEFAULT_ANCHOR_SITE
        decisions = POLICY_ENGINE.evaluate_pipeline_launch(
            site=anchor_site if isinstance(anchor_site, dict) else None,
            search_radius_km=req.searchRadiusKm,
        )
        POLICY_ENGINE.assert_allowed(decisions)
        return start_pipeline(
            CITY_SLUG,
            mode=req.mode,
            scenario_id=req.scenarioId,
            source_run_ref=req.sourceRunRef,
            anchor_site=anchor_site,
            anchor_label=anchor_site.get("label") if isinstance(anchor_site, dict) else None,
            search_radius_km=req.searchRadiusKm,
            provider_overrides=req.providerOverrides,
        ) | {"policyDecisions": [decision.to_dict() for decision in decisions]}
    except FileNotFoundError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.post("/api/v1/workflows")
async def workflows(req: WorkflowRequest, _: Any = RBAC_OPERATOR) -> dict[str, Any]:
    """Run the full SpatialIntelligenceWorkflow (Phase 0 → 1 → 2).

    This endpoint composes discovery + approval + pipeline + tribunal
    into a single call, replacing the manual chain of
    ``POST /api/v1/jobs jobType=landintel`` →
    ``PUT /api/v1/runs/{run}/candidates`` →
    ``POST /api/v1/pipeline`` →
    ``POST /api/v1/jobs jobType=tribunal``.

    The legacy endpoints remain available for v1.x consumers; new
    integrations should adopt this one.
    """
    from src.api.service import start_workflow

    try:
        anchor = req.anchorSite.model_dump()
        decisions = POLICY_ENGINE.evaluate_pipeline_launch(
            site=anchor,
            search_radius_km=req.pipelineRadiusKm,
        )
        POLICY_ENGINE.assert_allowed(decisions)
        result = start_workflow(
            city_slug=req.citySlug or CITY_SLUG,
            scenario_id=req.scenarioId,
            anchor_site=anchor,
            discovery=req.discovery.model_dump() if req.discovery else None,
            use_existing_registry=req.useExistingRegistry,
            approval=req.approval.model_dump(),
            tribunal=req.tribunal.model_dump() if req.tribunal else None,
            pipeline_mode=req.pipelineMode,
            pipeline_radius_km=req.pipelineRadiusKm,
            skip_monte_carlo=req.skipMonteCarlo,
            dry_run=req.dryRun,
            provider_overrides=req.providerOverrides,
        )
        return result | {"policyDecisions": [d.to_dict() for d in decisions]}
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.put("/api/v1/runs/{run_ref}/candidates/finalize")
async def finalize_candidate_review(
    run_ref: str,
    notes: str | None = None,
    _: Any = RBAC_OPERATOR,
) -> dict[str, Any]:
    """Drop the finalize marker that releases an API_CALLBACK Approval Gate.

    Called by the cockpit after the operator has reviewed candidates
    and marked their final ``approval_state``. Idempotent: writing the
    marker multiple times is harmless.
    """
    from src.agentic_layer.approval_gate import signal_approval_finalized
    from src.config.runtime import build_run_context

    try:
        run_context = build_run_context(city_name=CITY_SLUG, run_id=run_ref)
        marker_path = signal_approval_finalized(run_context, notes=notes)
        return {"finalised": True, "runRef": run_ref, "markerPath": str(marker_path)}
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.get("/api/v1/providers/health")
async def provider_health() -> dict[str, Any]:
    return get_provider_health_payload()


@app.get("/api/v1/providers/status")
async def provider_status() -> dict[str, Any]:
    """Full provider status with actionable error messages for the cockpit Settings panel."""
    from src.agentic_layer.claude_provider import get_all_provider_status

    return get_all_provider_status()


@app.get("/api/v1/providers/routing")
async def provider_routing() -> dict[str, Any]:
    """The tiered model route (role → tier → ordered candidates with $/Mtok + key
    presence) + the provider-layer v2 block — the cockpit Backbone routing matrix."""
    from src.api.providers_service import routing_matrix

    return routing_matrix()


@app.get("/api/v1/providers/health-live")
async def provider_health_live_route() -> dict[str, Any]:
    """Per-provider rolling-window health snapshot (successes/failures/failureRate)
    for the cockpit Backbone provider-health pills."""
    from src.api.providers_service import provider_health_live

    return provider_health_live()


@app.get("/api/v1/system/flags")
async def system_flags_route() -> dict[str, Any]:
    """The agent-backbone feature-flag matrix (grouped descriptors + effective
    state) for the cockpit Settings → Backbone panel."""
    from src.api.system_service import system_flags

    return system_flags()


@app.get("/api/v1/settings/keys")
async def get_api_keys(_: Any = RBAC_OPERATOR) -> dict[str, Any]:
    """List the managed API keys: configured or not, and the last four characters only."""
    from pathlib import Path

    from src.api.settings_keys import MANAGED_SETTINGS_KEYS, mask

    result: dict[str, Any] = {}
    for key in MANAGED_SETTINGS_KEYS:
        value = (os.getenv(key, "") or "").strip()
        result[key] = {"configured": bool(value), "masked": mask(value)}
    result["_env_exists"] = (Path(__file__).resolve().parents[2] / ".env").exists()
    return {"keys": result}


@app.post("/api/v1/settings/keys")
async def update_api_keys(req: dict[str, Any], _: Any = RBAC_ADMIN) -> dict[str, Any]:
    """Update managed API keys in the .env file AND the running process (admin only).

    Only names in ``MANAGED_SETTINGS_KEYS`` are accepted, and values may not contain a newline, NUL or
    double quote (they would inject extra lines into ``.env``).
    """
    from pathlib import Path

    from src.api.settings_keys import SettingsKeysError, render_env, validate_updates

    try:
        updates = validate_updates(req)
    except SettingsKeysError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    env_path = Path(__file__).resolve().parents[2] / ".env"
    if not env_path.exists():
        return {"status": "error", "message": ".env file not found at the repository root."}

    content, updated = render_env(env_path.read_text(encoding="utf-8"), updates)
    env_path.write_text(content, encoding="utf-8")
    # Also update os.environ so the running process sees the change.
    os.environ.update(updates)
    return {"status": "ok", "updated": updated}


@app.post("/api/v1/site/preview")
async def site_preview(req: SitePreviewRequest, _: Any = RBAC_ANALYST) -> dict[str, Any]:
    health = get_provider_health_payload()
    return build_site_preview_response(
        scenario_id=req.scenarioId,
        site=req.site.model_dump(),
        search_radius_km=req.searchRadiusKm,
        provider_health=health.get("providers", []),
        enable_rag=req.providers.rag,
    )


@app.post("/api/v1/site/runs")
async def site_runs(req: AnchoredRunRequest, _: Any = RBAC_OPERATOR) -> dict[str, Any]:
    decisions = POLICY_ENGINE.evaluate_pipeline_launch(
        site=req.site.model_dump(),
        search_radius_km=req.searchRadiusKm,
    )
    try:
        POLICY_ENGINE.assert_allowed(decisions)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail={"error": str(exc), "policyDecisions": [decision.to_dict() for decision in decisions]}) from exc
    provider_overrides = {
        "providers": req.providers.model_dump(),
        "options": req.options.model_dump(),
        "source_type": req.site.source_type,
        "source_value": req.site.source_value,
    }
    if req.testingMode:
        provider_overrides["providers"] = {
            **provider_overrides["providers"],
            "rag": False,
            "llm": False,
        }
    health = get_provider_health_payload()
    preview = build_site_preview_response(
        scenario_id=req.scenarioId,
        site=req.site.model_dump(),
        search_radius_km=req.searchRadiusKm,
        provider_health=health.get("providers", []),
        enable_rag=bool(provider_overrides["providers"].get("rag", True)),
    )
    provider_overrides["coverageAssessment"] = preview.get("coverage", {})
    provider_overrides["discoveryPlan"] = preview.get("discoveryPlan", {})
    if not req.sourceRunRef:
        if not req.options.runLandIntel:
            raise HTTPException(
                status_code=400,
                detail="New global anchored runs must start with LandIntel discovery preflight. Provide sourceRunRef after candidate approval to launch the math pipeline.",
            )
        try:
            result = run_maps_sweep_for_site(
                CITY_SLUG,
                scenario_id=req.scenarioId,
                site=req.site.model_dump(),
                search_radius_km=req.searchRadiusKm,
                provider_overrides=provider_overrides,
                testing_mode=req.testingMode,
            )
        except Exception as exc:
            raise HTTPException(status_code=500, detail={"error": "Discovery initialization failed.", "message": str(exc)}) from exc
        return {**result, "policyDecisions": [decision.to_dict() for decision in decisions]}
    try:
        result = start_pipeline(
            CITY_SLUG,
            mode="anchored_single_site",
            scenario_id=req.scenarioId,
            source_run_ref=req.sourceRunRef,
            anchor_site={"lat": req.site.lat, "lon": req.site.lon, "label": req.site.label},
            anchor_label=req.site.label,
            search_radius_km=req.searchRadiusKm,
            provider_overrides=provider_overrides,
        )
    except RuntimeError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail={"error": "Site run launch failed.", "message": str(exc)}) from exc
    return {**result, "policyDecisions": [decision.to_dict() for decision in decisions]}


@app.get("/api/v1/site/runs/{run_ref}/dashboard")
async def get_site_dashboard(run_ref: str) -> dict[str, Any]:
    try:
        return build_site_dashboard_response(get_dashboard_raw(CITY_SLUG, run_ref))
    except FileNotFoundError:
        raise HTTPException(status_code=404, detail=f"Dashboard runRef {run_ref} not found.")
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


@app.get("/api/v1/site/runs/{run_ref}")
async def get_site_run_summary(run_ref: str) -> dict[str, Any]:
    try:
        return get_run_summary(CITY_SLUG, run_ref)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.get("/api/v1/site/runs/{run_ref}/trace")
async def get_site_run_trace(run_ref: str) -> dict[str, Any]:
    try:
        return get_run_trace(CITY_SLUG, run_ref)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.get("/api/v1/site/runs/{run_ref}/logs")
async def get_site_run_logs(
    run_ref: str,
    type: Literal["pipeline", "tribunal", "landintel"] = Query(default="pipeline"),
    lines: int = Query(default=80, ge=1, le=1000),
) -> dict[str, Any]:
    try:
        return get_logs(type, lines, run_ref=run_ref, city_slug=CITY_SLUG)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/api/v1/site/runs/{run_ref}/artifacts")
async def get_site_artifacts(run_ref: str) -> dict[str, Any]:
    try:
        paths = resolve_run_paths(CITY_SLUG, run_ref)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return {
        "runRef": paths["runRef"],
        "artifacts": serialize_paths(paths),
        "catalog": RUN_REPOSITORY.artifact_catalog(CITY_SLUG, run_ref).get("artifacts", []),
    }


@app.post("/api/v1/site/runs/{run_ref}/what-if")
async def run_site_what_if(run_ref: str, req: WhatIfSimulationRequest, _: Any = RBAC_ANALYST) -> dict[str, Any]:
    try:
        dashboard = build_site_dashboard_response(get_dashboard_raw(CITY_SLUG, run_ref))
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    payload = req.model_dump(exclude_none=True)

    # TD-012 — opt-in full rerun. The deterministic micro-simulation is
    # a fast sensitivity preview, NOT a full pipeline run. When the
    # operator explicitly asks for a full rerun, we queue a `pipeline`
    # Academy job parented at this run_ref and return the queued job
    # so the Decision Room can poll/stream events as usual.
    if req.fullRerun:
        from src.api.site_service import parse_what_if_prompt

        prompt_deltas = parse_what_if_prompt(req.prompt) if req.prompt else {}
        explicit_deltas = {
            key: value
            for key, value in payload.items()
            if key not in ("fullRerun", "prompt") and value is not None
        }
        # Explicit numeric fields win over prompt-parsed ones, mirroring
        # the precedence used by `simulate_site_what_if`.
        deltas = {**prompt_deltas, **explicit_deltas}
        provider_overrides = {
            "what_if_overrides": deltas,
            "what_if_source_run_ref": run_ref,
        }
        job = RunJob(
            job_type="pipeline",
            run_ref=None,  # the worker will resolve a new run_ref
            source_run_ref=run_ref,
            payload={
                "mode": "anchored_single_site",
                "sourceRunRef": run_ref,
                "providerOverrides": provider_overrides,
            },
            priority="normal",
            idempotency_key=f"what_if_full_rerun:{run_ref}",
        )
        submitted = JOB_BUS.submit(job)
        return {
            "simulationMode": "queued_full_rerun",
            "scenarioInput": deltas,
            "parsedFromPrompt": prompt_deltas,
            "job": submitted.to_dict(),
            "events": JOB_BUS.events(submitted.job_id),
            "modeNotes": (
                "Full pipeline rerun queued. Poll /api/v1/jobs/{jobId} or "
                "subscribe to /api/v1/jobs/{jobId}/stream for events."
            ),
        }

    return simulate_site_what_if(dashboard, payload)


# ── Portfolio Optimisation (roadmap 5.3) ────────────────────────────────────


@app.post("/api/v1/portfolio/optimize")
async def portfolio_optimize(
    req: PortfolioOptimizationRequest,
    _: Any = RBAC_ANALYST,
) -> dict[str, Any]:
    """Solve a multi-anchor portfolio allocation problem.

    Accepts either a full `sweep_multi_anchor` envelope (`sweep_payload`)
    or an explicit list of anchor projections (`anchor_projections`).
    Returns the Markowitz-optimal weights + Euro-denominated expected
    return + 95% confidence interval. When `persist_to_run` is set, the
    result is materialised to `<run_dir>/04_agentic/portfolio_optimization.json`.
    """
    try:
        return run_portfolio_optimization(req)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:  # noqa: BLE001 — surface to caller
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.post("/api/v1/portfolio/efficient-frontier")
async def portfolio_efficient_frontier(
    req: EfficientFrontierRequest,
    _: Any = RBAC_ANALYST,
) -> dict[str, Any]:
    """Compute an efficient frontier across a calibrated `risk_aversion` band.

    Returns N evenly log-spaced grid points, each carrying (σ, μ),
    expected Euro return, 95% CI, budget utilisation, and the allocation
    weights — the inputs a frontend cockpit chart needs to render the
    classical Markowitz curve.
    """
    try:
        return compute_efficient_frontier(req)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:  # noqa: BLE001 — surface to caller
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.post("/api/v1/agentic")
async def agentic(req: AgenticRequest, _: Any = RBAC_OPERATOR) -> dict[str, Any]:
    try:
        try:
            run_trace = get_run_trace(CITY_SLUG, req.runRef) if req.runRef else None
        except FileNotFoundError:
            run_trace = None
        decisions = POLICY_ENGINE.evaluate_tribunal_start(run_trace=run_trace, run_ref=req.runRef)
        POLICY_ENGINE.assert_allowed(decisions)
        return start_agentic(city_slug=CITY_SLUG, run_ref=req.runRef, testing_mode=req.testingMode) | {"policyDecisions": [decision.to_dict() for decision in decisions]}
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.get("/api/v1/runs/{run_ref}/semantic-audit")
async def get_semantic_audit(run_ref: str) -> dict[str, Any]:
    try:
        paths = resolve_run_paths(CITY_SLUG, run_ref)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    persisted = read_artifact(paths.get("semanticAudit")) if paths.get("semanticAudit") else None
    if isinstance(persisted, dict):
        return persisted
    state = {
        "artifact_paths": serialize_paths(paths),
        "agent_reports": read_artifact(paths["agentReports"]) or {},
        "investment_verdict": read_artifact(paths["investmentVerdict"]) or {},
        "debate_transcript": read_artifact(paths["debateTranscript"]) or [],
        "final_memo": read_text(paths["finalMemo"]),
    }
    policy_decisions = read_artifact(paths.get("policyDecisions")) if paths.get("policyDecisions") else []
    return GRAPHECTORY_AUDITOR.audit(state, policy_decisions=policy_decisions if isinstance(policy_decisions, list) else [])


@app.get("/api/v1/final-memo")
async def final_memo(runRef: str | None = Query(default=None)) -> dict[str, Any]:
    try:
        paths = resolve_run_paths(CITY_SLUG, runRef)
    except FileNotFoundError:
        return {"memo": None, "runRef": None, "reason": "no_run_reference"}
    memo = read_text(paths["finalMemo"])
    if not memo:
        raise HTTPException(status_code=404, detail={"memo": None, "runRef": paths["runRef"], "reason": "not_generated"})
    return {"memo": memo, "runRef": paths["runRef"]}


@app.get("/api/v1/land-intel")
async def land_intel(runRef: str | None = Query(default=None)) -> dict[str, Any]:
    try:
        paths = resolve_run_paths(CITY_SLUG, runRef)
    except FileNotFoundError:
        return {"data": None, "generated": False, "runRef": None}
    payload = read_artifact(paths["mapsCandidateRegistry"])
    return {"data": payload, "generated": bool(payload), "runRef": paths["runRef"]}


@app.get("/api/v1/site/runs/{run_ref}/land-intel/stream")
async def stream_land_intel(run_ref: str) -> EventSourceResponse:
    """Phase 9 (G-15) — SSE stream for the live `maps_candidate_registry.ndjson`
    sidecar. Emits each NDJSON event (`stream_open`, `candidate`,
    `stream_finalized`, `stream_error`) as it lands; terminates when the
    `stream_finalized` event is observed.

    Cognitive Circuit Breaker contract preserved: this endpoint is
    *additive* — it does not write the canonical
    `04_agentic/maps_candidate_registry.json` and never gates ALNS.
    """
    import pathlib as _pathlib
    try:
        paths = resolve_run_paths(CITY_SLUG, run_ref)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=f"Run not found: {run_ref}") from exc

    from src.agentic_layer.services.registry_builder import RegistryBuilder

    run_dir = (
        _pathlib.Path(paths["runDir"]) if "runDir" in paths
        else _pathlib.Path(paths["mapsCandidateRegistry"]).parent.parent
    )
    _terminal = "stream_finalized"
    _max_wall_seconds = 600.0  # safety: never block the worker forever

    async def event_generator() -> AsyncGenerator[dict[str, Any]]:
        import time as _time
        emitted = 0
        started = _time.time()
        while True:
            events = RegistryBuilder.read_stream_events(run_dir)
            new_events = events[emitted:]
            for ev in new_events:
                yield {"event": ev.get("event", "message"), "data": json.dumps(ev)}
                if ev.get("event") == _terminal:
                    return
            emitted = len(events)
            if _time.time() - started > _max_wall_seconds:
                yield {
                    "event": "stream_timeout",
                    "data": json.dumps(
                        {
                            "event": "stream_timeout",
                            "run_ref": run_ref,
                            "elapsed_seconds": int(_time.time() - started),
                        }
                    ),
                }
                return
            await asyncio.sleep(0.5)

    return EventSourceResponse(event_generator())


@app.post("/api/v1/land-intel")
async def post_land_intel(req: LandIntelRequest, _: Any = RBAC_OPERATOR) -> dict[str, Any]:
    try:
        if req.action == "update_reviews":
            return update_candidate_reviews(
                CITY_SLUG,
                req.runRef,
                [update.model_dump() for update in req.updates],
            )
        # Phase 12 (G-25) — sweep-launch policy gate. Mirrors the documented
        # site / tribunal routes so the response always carries
        # `policyDecisions`, even on success.
        decisions = POLICY_ENGINE.evaluate_landintel_sweep_launch(
            site=req.site.model_dump() if req.site is not None else None,
            search_radius_km=req.searchRadiusKm,
            provider_strategy=req.providerStrategy,
            budget_units=req.budgetUnits,
            allow_inventory_fallback=req.allowInventoryFallback,
            run_profile=req.runProfile,
        )
        try:
            POLICY_ENGINE.assert_allowed(decisions)
        except ValueError as exc:
            raise HTTPException(
                status_code=400,
                detail={
                    "error": str(exc),
                    "policyDecisions": [d.to_dict() for d in decisions],
                },
            ) from exc
        if req.site is not None:
            if req.searchRadiusKm is None:
                raise HTTPException(status_code=400, detail="searchRadiusKm is required when launching LandIntel from a site coordinate.")
            health = get_provider_health_payload()
            preview = build_site_preview_response(
                scenario_id=req.scenarioId,
                site=req.site.model_dump(),
                search_radius_km=req.searchRadiusKm,
                provider_health=health.get("providers", []),
                enable_rag=bool(req.providers.rag and not req.testingMode),
            )
            provider_overrides = {
                "providers": req.providers.model_dump(),
                "options": {"runLandIntel": True, "runAsset": False, "runTribunal": False, "runMonteCarlo": False},
                "source_type": req.site.source_type,
                "source_value": req.site.source_value,
                "coverageAssessment": preview.get("coverage", {}),
                "discoveryPlan": preview.get("discoveryPlan", {}),
            }
            if req.testingMode:
                provider_overrides["providers"] = {
                    **provider_overrides["providers"],
                    "rag": False,
                    "llm": False,
                }
            result = run_maps_sweep_for_site(
                CITY_SLUG,
                scenario_id=req.scenarioId,
                site=req.site.model_dump(),
                search_radius_km=req.searchRadiusKm,
                provider_overrides=provider_overrides,
                testing_mode=req.testingMode,
            )
            return {**result, "policyDecisions": [d.to_dict() for d in decisions]}
        result = run_maps_sweep(CITY_SLUG, req.runRef, testing_mode=req.testingMode)
        return {**result, "policyDecisions": [d.to_dict() for d in decisions]}
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.get("/api/v1/llm-status")
async def llm_status() -> dict[str, Any]:
    return build_provider_status_payload()


# ---------------------------------------------------------------------------
# Phase 15 (G-22) — Entity-resolution operator overrides
# ---------------------------------------------------------------------------


def _get_entity_override_store():
    """Return the canonical `EntityOverrideStore` instance.

    Constructed via the same default path the GraphRAGExtractor uses, so
    a route-side upsert and a sweep-side resolver read the same file.
    """
    from src.agentic_layer.services.entity_resolver import EntityOverrideStore

    return EntityOverrideStore()


@app.post("/api/v1/land-intel/entity-override")
async def upsert_entity_override(req: EntityOverrideRequest, _: Any = RBAC_OPERATOR) -> dict[str, Any]:
    """Apply a manual entity-merge override (G-22 acceptance criterion 2).

    The next sweep that resolves `(countryIso2, queryName)` will return
    `targetEntityId` at the override (Level 0) level of the documented
    hierarchical resolver, ahead of the deterministic / embedding / LLM
    layers. Overrides are persisted to `cache/kg_overrides/v1.json`.
    """
    try:
        store = _get_entity_override_store()
        override = store.upsert(
            country_iso2=req.countryIso2,
            query_name=req.queryName,
            target_entity_id=req.targetEntityId,
            operator=req.operator,
            reason=req.reason,
        )
        return {
            "status": "ok",
            "override": override.to_dict(),
            "total_overrides": len(store.all()),
        }
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.get("/api/v1/land-intel/entity-overrides")
async def list_entity_overrides() -> dict[str, Any]:
    """List all stored entity overrides for the Decision Room UI."""
    try:
        store = _get_entity_override_store()
        return {"overrides": [o.to_dict() for o in store.all()]}
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.delete("/api/v1/land-intel/entity-override")
async def remove_entity_override(req: EntityOverrideRemoveRequest, _: Any = RBAC_OPERATOR) -> dict[str, Any]:
    """Drop a previously-applied override so the resolver falls back to
    its deterministic / embedding / LLM layers for that `(country,
    query name)` pair on the next sweep."""
    try:
        store = _get_entity_override_store()
        removed = store.remove(country_iso2=req.countryIso2, query_name=req.queryName)
        return {
            "status": "removed" if removed else "not_found",
            "total_overrides": len(store.all()),
        }
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.post("/api/v1/field-feedback")
async def submit_field_feedback(req: FieldFeedbackRequest, _: Any = RBAC_ANALYST) -> FieldFeedbackResponse:
    """
    Accept field-verification feedback for a tribunal-generated task.
    Computes a reward signal and persists it for GATv2 field-feedback retraining.
    """
    # Compute reward signal (L3)
    if req.verified:
        reward = 1.0
    else:
        reward = -0.8

    # Downgrade reward if the reported GDV is dramatically less than expected
    if req.verified and req.actual_gdv_local is not None:
        try:
            from src.api.service import CANONICAL_CITY_SLUG, read_artifact, resolve_run_paths
            paths = resolve_run_paths(CANONICAL_CITY_SLUG, req.run_ref)
            registry = read_artifact(paths.get("mapsCandidateRegistry")) or {}
            candidates = registry.get("candidates", []) if isinstance(registry, dict) else []
            match = next(
                (c for c in candidates if req.target.lower() in str(c.get("company_name", "")).lower()),
                None,
            )
            if match:
                estimated_gdv = match.get("estimated_gdv") or 0
                if estimated_gdv > 0 and req.actual_gdv_local < estimated_gdv * 0.70:
                    reward = -0.4  # GDV_OVERESTIMATE signal
        except Exception:
            pass

    from src.agentic_layer.graph.memory import get_memory_manager
    mem = get_memory_manager()
    fid = mem.store_field_feedback({
        "run_ref": req.run_ref,
        "task_index": req.task_index,
        "target": req.target,
        "coordinates": req.coordinates,
        "verified": req.verified,
        "actual_gdv_local": req.actual_gdv_local,
        "notes": req.notes,
        "reward_signal": reward,
        "submitted_by": req.submitted_by,
    })

    # RLAIF → FAISS: persist the human correction so the CFO Agent and
    # future LandIntel runs retrieve operator ground truth ahead of any
    # AI-generated estimate. Only fires on verified feedback to avoid
    # ingesting noise from rejection-only signals. Wrapped in
    # try/except so a RAG failure never blocks the feedback POST.
    rag_injected = False
    if req.verified:
        try:
            lat_val: float | None = None
            lon_val: float | None = None
            coord_text = (req.coordinates or "").strip()
            if coord_text:
                parts = [p.strip() for p in coord_text.replace(";", ",").split(",") if p.strip()]
                if len(parts) >= 2:
                    try:
                        lat_val = float(parts[0])
                        lon_val = float(parts[1])
                    except ValueError:
                        lat_val = lon_val = None
            from src.agentic_layer.rag_knowledge_base import CorporateKnowledgeBase

            kb = CorporateKnowledgeBase()
            rag_injected = bool(
                kb.inject_human_correction(
                    facility_name=req.target,
                    lat=lat_val,
                    lon=lon_val,
                    actual_gdv_local=req.actual_gdv_local,
                    notes=req.notes,
                    submitted_by=req.submitted_by,
                    run_ref=req.run_ref,
                )
            )
        except Exception as exc:
            # Never let a RAG injection failure poison the feedback
            # POST — the SQLite write above is the authoritative
            # record; the FAISS update is the optimization.
            import logging

            logging.getLogger(__name__).warning(
                "RLAIF→KG injection failed for run %s, target %s: %s",
                req.run_ref, req.target, exc,
            )

    return FieldFeedbackResponse(
        feedback_id=fid,
        run_ref=req.run_ref,
        task_index=req.task_index,
        reward_signal=reward,
        stored=fid is not None,
        rag_injected=rag_injected,
    )


@app.get("/api/v1/mcp/health")
async def mcp_health() -> dict[str, Any]:
    """MCP host health — the own in-memory server + every external server declared
    in `config/mcp_servers.yaml`, with per-server tool counts. Uses the MCP host
    (loop-safe) so the count is accurate from an async route."""
    try:
        from src.agentic_layer.assistant.mcp_host import get_mcp_host

        host = get_mcp_host()
        tools = host.list_tools()
        servers = host.servers()
    except Exception:  # noqa: BLE001 — health must never raise
        tools, servers = [], []
    tool_names = [t["name"] for t in tools]
    return {
        "status": "ok",
        "server": "Platform-Spatial-Intelligence-Cognitive-Board",
        "version": "7.0.0",
        "tool_count": len(tool_names),
        "tools": tool_names,
        "servers": servers,
        "transport": ["sse", "stdio"],
        "auth_required": bool(os.getenv("REOS_MCP_API_KEY", "")),
    }


@app.post("/api/v1/llm-status")
async def post_llm_status(req: LlmStatusEventRequest, _: Any = RBAC_ANALYST) -> dict[str, Any]:
    _write_provider_status(
        status=req.status,
        provider=req.provider,
        fallback_provider=req.fallback_provider,
        stage=req.stage,
        message=req.message,
    )
    return {"written": True}


@app.get("/api/v1/logs")
async def logs(
    type: Literal["pipeline", "tribunal", "landintel"] = Query(default="pipeline"),
    lines: int = Query(default=50, ge=1, le=500),
    runRef: str | None = Query(default=None),
) -> dict[str, Any]:
    try:
        return get_logs(type, lines, run_ref=runRef, city_slug=CITY_SLUG)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


class AssistantMessage(BaseModel):
    """One turn in the platform-assistant conversation."""

    role: Literal["user", "assistant"] = "user"
    content: str


class AssistantChatRequest(BaseModel):
    """Free-form, KG/RAG-grounded conversation with the platform assistant."""

    messages: list[AssistantMessage] = Field(min_length=1)
    # `auto` uses the configured model tiers (Opus planner · DeepSeek V4 Pro workers
    # · Fable 5 synthesis). `deepseek` forces all-DeepSeek.
    provider: Literal["claude", "deepseek", "auto"] = "auto"
    conversationId: str | None = None


class ConversationPatchRequest(BaseModel):
    """Rename and/or pin a stored conversation."""

    title: str | None = None
    pinned: bool | None = None


class AgentActionRequest(BaseModel):
    """Propose or execute a gated agent action (launch/stop run · optimize
    portfolio · curate KG). `params` are action-specific; `conversationId` scopes
    the per-conversation action budget on execute."""

    action: str
    params: dict[str, Any] = Field(default_factory=dict)
    conversationId: str | None = None


class AgentMemoryRequest(BaseModel):
    """Store a durable memory. `core=True` pins it to the always-in-context
    profile; otherwise it's a retrievable long-term note."""

    text: str
    core: bool = False


class AgentArtifactRefreshRequest(BaseModel):
    """Re-run a read-only visual tool with new params (interactive artifacts)."""

    tool: str
    params: dict[str, Any] = Field(default_factory=dict)


class AgentModelRequest(BaseModel):
    """Update an agent's operator-editable catalog fields (persisted override).

    Back-compat: a bare ``{"model": "..."}`` still pins the model (``'auto'``/``''``
    clears it). Phase 2 adds optional ``tier`` / ``role`` / ``system_prompt`` /
    ``tools`` / ``stage`` — each validated + prompt-injection-guarded server-side.
    Any field left ``None`` is untouched; an explicit empty string clears it."""

    model: str | None = None
    tier: str | None = None
    role: str | None = None
    system_prompt: str | None = None
    tools: list[str] | None = None
    stage: str | None = None

    def to_patch(self) -> dict[str, Any]:
        """The set of explicitly-provided fields (``None`` ⇒ omitted)."""
        return {k: v for k, v in self.model_dump().items() if v is not None}


@app.post("/api/v1/assistant/chat")
async def assistant_chat(req: AssistantChatRequest, _: Any = RBAC_ANALYST) -> StreamingResponse:
    """Multi-agent, KG + RAG-grounded platform assistant (SSE). A supervisor routes
    each turn across specialist sub-agents (KG / research / financial / report);
    streams typed events — `conversation`, `thought`, `agent_start`, `agent_end`,
    `tool_call`, `tool_result`, `artifact`, `token`, `citations`, `done`. `provider`
    `auto` tiers DeepSeek (cheap reasoning) + Claude Opus (supervisor/synthesis);
    `claude`/`deepseek` pin a family. The turn persists to the conversation store
    under `conversationId` (created when absent; echoed via `conversation`)."""
    from src.api.assistant_service import stream_assistant

    msgs = [{"role": m.role, "content": m.content} for m in req.messages]
    return StreamingResponse(
        stream_assistant(msgs, provider=req.provider, conversation_id=req.conversationId),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@app.get("/api/v1/assistant/conversations")
async def list_conversations_route(
    limit: int = Query(default=100, ge=1, le=500), _: Any = RBAC_ANALYST
) -> dict[str, Any]:
    """Conversation summaries (pinned first, then most-recent) for the sidebar."""
    from src.api.conversation_service import list_conversations

    return list_conversations(limit=limit)


@app.get("/api/v1/assistant/status")
async def assistant_status_route(_: Any = RBAC_ANALYST) -> dict[str, Any]:
    """Agent Platform observability — conversation store backend (redis/json) +
    reachability + count, runtime posture, and live LLM cost/token/call metrics.
    Powers the cockpit's Agent Inspector / monitoring surface. Read-only."""
    from src.api.conversation_service import agent_status

    return agent_status()


@app.get("/api/v1/assistant/conversations/search")
async def search_conversations_route(
    q: str = Query(...), limit: int = Query(default=50, ge=1, le=200), _: Any = RBAC_ANALYST
) -> dict[str, Any]:
    """Full-text search across stored conversations. Declared before the `{id}`
    route so `search` is not captured as a conversation id."""
    from src.api.conversation_service import search_conversations

    return search_conversations(q, limit=limit)


@app.get("/api/v1/assistant/conversations/{conversation_id}")
async def get_conversation_route(conversation_id: str, _: Any = RBAC_ANALYST) -> dict[str, Any]:
    """Full conversation (messages + artifacts) to resume a thread."""
    from src.api.conversation_service import get_conversation

    convo = get_conversation(conversation_id)
    if convo is None:
        raise HTTPException(status_code=404, detail="Conversation not found")
    return convo


@app.patch("/api/v1/assistant/conversations/{conversation_id}")
async def patch_conversation_route(
    conversation_id: str, req: ConversationPatchRequest, _: Any = RBAC_ANALYST
) -> dict[str, Any]:
    """Rename and/or pin a conversation."""
    from src.api.conversation_service import patch_conversation

    convo = patch_conversation(conversation_id, title=req.title, pinned=req.pinned)
    if convo is None:
        raise HTTPException(status_code=404, detail="Conversation not found")
    return convo


@app.delete("/api/v1/assistant/conversations/{conversation_id}")
async def delete_conversation_route(conversation_id: str, _: Any = RBAC_OPERATOR) -> dict[str, Any]:
    """Delete a conversation (operator-gated)."""
    from src.api.conversation_service import delete_conversation

    return {"deleted": delete_conversation(conversation_id)}


@app.get("/api/v1/assistant/actions")
async def agent_actions_overview_route(
    conversationId: str | None = Query(default=None), _: Any = RBAC_ANALYST
) -> dict[str, Any]:
    """Gated-action catalog + posture (kill switch, per-conversation budget,
    recent audit). Read-only; powers the approval-card UI."""
    from src.api.agent_actions_service import actions_overview

    return actions_overview(conversation_id=conversationId)


@app.post("/api/v1/assistant/actions/propose")
async def agent_action_propose_route(req: AgentActionRequest, _: Any = RBAC_ANALYST) -> dict[str, Any]:
    """Side-effect-free proposal for an agent action (the approval card payload)."""
    from src.api.agent_actions_service import propose

    return propose(req.action, req.params)


@app.post("/api/v1/assistant/actions/execute")
async def agent_action_execute_route(req: AgentActionRequest, _: Any = RBAC_OPERATOR) -> dict[str, Any]:
    """Execute a previously-approved agent action under the guardrails
    (kill switch + per-conversation budget + audit). Operator-gated."""
    from src.api.agent_actions_service import execute

    return execute(req.action, req.params, conversation_id=req.conversationId)


class ChangeSetRequest(BaseModel):
    """Dry-run / apply a change-set. `ops` is a list of ChangeOp dicts
    (`{verb, entity, args, target_id, summary}`); `runRef` scopes provenance;
    `registryPath` targets a candidate/portfolio registry for registry ops.
    `conversationId` scopes the audit record on apply."""

    ops: list[dict[str, Any]] = Field(default_factory=list)
    runRef: str | None = None
    registryPath: str | None = None
    conversationId: str | None = None


class ChangeSetUndoRequest(BaseModel):
    """Operator-only undo of a prior apply's snapshot."""

    snapshotId: str
    registryPath: str | None = None


@app.post("/api/v1/assistant/changeset/dry-run")
async def changeset_dry_run_route(req: ChangeSetRequest, _: Any = RBAC_ANALYST) -> dict[str, Any]:
    """Side-effect-free change-set preview + diff (with server-side valuation
    deltas). Gated behind REOS_AGENT_ACTIONS_ENABLED + REOS_CHANGESET_ENGINE."""
    from src.api import changeset_service

    return changeset_service.dry_run(req.model_dump())


@app.post("/api/v1/assistant/changeset/apply")
async def changeset_apply_route(
    req: ChangeSetRequest, principal: AuthContext = RBAC_OPERATOR
) -> dict[str, Any]:
    """Commit a change-set as one atomic, audited, undoable unit of work.
    Operator-gated + double-flagged (kill switch + engine flag)."""
    from src.api import changeset_service

    return changeset_service.apply(
        req.model_dump(),
        user=getattr(principal, "subject", None),
        conversation_id=req.conversationId,
    )


@app.post("/api/v1/assistant/changeset/undo")
async def changeset_undo_route(
    req: ChangeSetUndoRequest, principal: AuthContext = RBAC_OPERATOR
) -> dict[str, Any]:
    """Operator-only restore of a prior apply's snapshot (never an agent tool)."""
    from src.api import changeset_service

    return changeset_service.undo(req.model_dump(), user=getattr(principal, "subject", None))


@app.get("/api/v1/assistant/memory")
async def agent_memory_list_route(_: Any = RBAC_ANALYST) -> dict[str, Any]:
    """What the agent remembers (core profile + long-term notes). Read-only;
    returns `enabled: false` when memory is off."""
    from src.api.agent_memory_service import list_memories

    return list_memories()


@app.post("/api/v1/assistant/memory")
async def agent_memory_add_route(req: AgentMemoryRequest, _: Any = RBAC_ANALYST) -> dict[str, Any]:
    """Store a durable memory (core profile or long-term note)."""
    from src.api.agent_memory_service import remember

    return remember(req.text, core=req.core)


@app.delete("/api/v1/assistant/memory/{memory_id}")
async def agent_memory_forget_route(memory_id: str, _: Any = RBAC_ANALYST) -> dict[str, Any]:
    """Forget a stored memory."""
    from src.api.agent_memory_service import forget

    return forget(memory_id)


@app.post("/api/v1/assistant/artifact")
async def agent_artifact_refresh_route(
    req: AgentArtifactRefreshRequest, _: Any = RBAC_ANALYST
) -> dict[str, Any]:
    """Re-run a read-only visual tool with new params and return the fresh
    artifact (interactive / generative UI). Read-only tools only."""
    from src.api.agent_artifact_service import refresh_artifact

    return refresh_artifact(req.tool, req.params)


@app.get("/api/v1/assistant/agents/models")
async def agent_models_route(_: Any = RBAC_ANALYST) -> dict[str, Any]:
    """Models a developer may pin to an agent (+ 'auto' = dynamic)."""
    from src.api.agent_registry_service import available_models

    return available_models()


@app.get("/api/v1/assistant/agents")
async def agents_overview_route(_: Any = RBAC_ANALYST) -> dict[str, Any]:
    """The swarm hierarchy (Planner Master → Workflows → Agents) with each agent's
    system prompt, description, tools, and default/effective model — the developer
    Agent Console. Read-only."""
    from src.api.agent_registry_service import agents_overview

    return agents_overview()


@app.patch("/api/v1/assistant/agents/{agent_name}")
async def agent_set_model_route(
    agent_name: str, req: AgentModelRequest, _: Any = RBAC_OPERATOR
) -> dict[str, Any]:
    """Update an agent's operator-editable catalog fields (persisted override).
    Accepts ``{model}`` (back-compat; `auto` clears) plus optional ``tier`` /
    ``role`` / ``system_prompt`` / ``tools`` / ``stage``. Operator-gated."""
    from src.api.agent_registry_service import update_agent

    patch = req.to_patch()
    if not patch:
        raise HTTPException(status_code=400, detail="No editable fields supplied.")
    result = update_agent(agent_name, patch)
    if not result.get("ok"):
        raise HTTPException(status_code=400, detail=result.get("error", "Could not update agent."))
    return result


@app.delete("/api/v1/assistant/agents/{agent_name}")
async def agent_clear_model_route(agent_name: str, _: Any = RBAC_OPERATOR) -> dict[str, Any]:
    """Clear an agent's model override (back to dynamic). Operator-gated."""
    from src.api.agent_registry_service import clear_agent_model

    result = clear_agent_model(agent_name)
    if not result.get("ok"):
        raise HTTPException(status_code=404, detail=result.get("error", "Unknown agent."))
    return result


def _assistant_sse_provider_layer() -> bool:
    """Route the ``/api/v1/chat`` SSE bypass through the unified provider layer
    (breaker + telemetry + graceful fallback + cassette). Default-ON: honours
    REOS_AI_PROVIDER (DeepSeek by default). Set REOS_ASSISTANT_SSE_PROVIDER_LAYER=0
    for the legacy raw ``anthropic.Anthropic(...).messages.stream(...)`` path."""
    from src.runtime.backbone_flags import backbone_flag_enabled

    return backbone_flag_enabled("REOS_ASSISTANT_SSE_PROVIDER_LAYER")


@app.post("/api/v1/chat")
async def chat(req: ChatRequest, _: Any = RBAC_ANALYST) -> StreamingResponse:
    if not req.question.strip():
        raise HTTPException(status_code=400, detail="Question is empty")

    raw = get_dashboard_raw(CITY_SLUG, req.runRef)
    mp = raw.get("master_plan") or {}
    fp = mp.get("financial_projection", {})
    verdict = (raw.get("investment_verdict") or {}).get("recommendation", "CONDITIONAL")

    context = (
        f"Scenario: {raw.get('city_name', 'Unknown')}\n"
        f"CAPEX: €{fp.get('projected_capex_eur', 0):,.0f}\n"
        f"OPEX: €{fp.get('projected_opex_eur', 0):,.0f}/yr\n"
        f"Revenue: €{fp.get('projected_revenue_eur', 0):,.0f}/yr\n"
        f"Post-Tax ROI (P50): {fp.get('post_tax_roi_pct', 0):.1f}%\n"
        f"Investment verdict: {verdict}\n"
    )

    claude_key = resolve_claude_api_key()
    openai_key = resolve_openai_api_key() if is_openai_fallback_enabled() else None

    async def stream_tokens() -> AsyncGenerator[bytes]:
        system_prompt = (
            "You are a senior investment analyst for the Platform LandIntel land-intelligence platform. "
            "Answer concisely and quantitatively. Ground all answers in the scenario data.\n\n"
            + context
        )

        if claude_key and _assistant_sse_provider_layer():
            # Phase 1E: route the SSE bypass through the unified provider layer so
            # the endpoint gains the shared breaker + telemetry + cassette envelope
            # and real incremental streaming. Same Claude-first → OpenAI-fallback
            # semantics as the raw path below.
            try:
                from src.agentic_layer.providers.factory import build_provider
                from src.agentic_layer.providers.tooling import UserMsg

                provider = build_provider(
                    role="assistant", max_tokens=1024, temperature=0.0
                )
                async for chunk in provider.stream(
                    system=system_prompt,
                    transcript=[UserMsg(content=req.question)],
                ):
                    if chunk:
                        yield chunk.encode()
                _write_provider_status(
                    status="ok",
                    provider="claude",
                    fallback_provider="openai" if openai_key else "none",
                    stage="fastapi_chat",
                    message=(
                        "Claude FastAPI chat is active. OpenAI fallback is available."
                        if openai_key
                        else "Claude FastAPI chat is active. OpenAI fallback is disabled."
                    ),
                )
                return
            except Exception as exc:
                problem = str(exc)
                if not openai_key:
                    message = (
                        f"Claude failed during FastAPI chat: {problem}. "
                        f"{openai_fallback_unavailable_message()}"
                    )
                    _write_provider_status(
                        status="error",
                        provider="claude",
                        fallback_provider="none",
                        stage="fastapi_chat",
                        message=message,
                    )
                    yield message.encode()
                    return
                _write_provider_status(
                    status="warning",
                    provider="claude",
                    fallback_provider="openai",
                    stage="fastapi_chat",
                    message=f"Claude failed during FastAPI chat: {problem}. Using OpenAI fallback.",
                )
        elif claude_key:
            try:
                client = anthropic.Anthropic(api_key=claude_key)
                with client.messages.stream(
                    model="claude-sonnet-4-6",
                    max_tokens=1024,
                    system=system_prompt,
                    messages=[{"role": "user", "content": req.question}],
                ) as stream:
                    for text in stream.text_stream:
                        yield text.encode()
                _write_provider_status(
                    status="ok",
                    provider="claude",
                    fallback_provider="openai" if openai_key else "none",
                    stage="fastapi_chat",
                    message=(
                        "Claude FastAPI chat is active. OpenAI fallback is available."
                        if openai_key
                        else "Claude FastAPI chat is active. OpenAI fallback is disabled."
                    ),
                )
                return
            except Exception as exc:
                problem = str(exc)
                if not openai_key:
                    message = (
                        f"Claude failed during FastAPI chat: {problem}. "
                        f"{openai_fallback_unavailable_message()}"
                    )
                    _write_provider_status(
                        status="error",
                        provider="claude",
                        fallback_provider="none",
                        stage="fastapi_chat",
                        message=message,
                    )
                    yield message.encode()
                    return
                _write_provider_status(
                    status="warning",
                    provider="claude",
                    fallback_provider="openai",
                    stage="fastapi_chat",
                    message=f"Claude failed during FastAPI chat: {problem}. Using OpenAI fallback.",
                )

        if openai_key:
            with httpx.Client(timeout=60.0) as client:
                response = client.post(
                    "https://api.openai.com/v1/chat/completions",
                    headers={
                        "Authorization": f"Bearer {openai_key}",
                        "Content-Type": "application/json",
                    },
                    json={
                        "model": "gpt-4o-mini",
                        "temperature": 0,
                        "messages": [
                            {"role": "system", "content": system_prompt},
                            {"role": "user", "content": req.question},
                        ],
                    },
                )
            response.raise_for_status()
            payload = response.json()
            content = payload.get("choices", [{}])[0].get("message", {}).get("content", "")
            if isinstance(content, list):
                content = "\n".join(str(block.get("text", "")) for block in content if isinstance(block, dict))
            yield str(content).encode()
            return

        message = (
            "Claude is unavailable because CLAUDE_API_KEY / ANTHROPIC_API_KEY is missing, "
            f"and {openai_fallback_unavailable_message()}"
        )
        _write_provider_status(
            status="error",
            provider="platform",
            fallback_provider="none",
            stage="fastapi_chat",
            message=message,
        )
        yield message.encode()

    return StreamingResponse(stream_tokens(), media_type="text/plain")
