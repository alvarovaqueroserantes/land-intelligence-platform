"""
Platform LandIntel — Universal Model Context Protocol Server v7.0

Exposes the Platform mathematical backend as a standardized MCP server.
Any AI copilot, VC platform, or orchestration system can call the Platform
backend via standard SSE or stdio protocols.

Tools are imported as raw Python functions to avoid StructuredTool
serialization issues with FastMCP.
"""
import json
import os
import re
import sys
import typing
from pathlib import Path
from typing import Any

# Ensure project root is on sys.path when invoked via `fastmcp run`
_PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from fastmcp import FastMCP

from src.config.logger import get_logger

logger = get_logger("REOS_MCP_Server")

# ── MCP Server instance ───────────────────────────────────────────────────────

mcp = FastMCP(
    name="Platform-Spatial-Intelligence-Cognitive-Board",
    version="7.0.0",
    instructions=(
        "Universal Tool Server for Real-Estate / Land-Acquisition Operations Research. "
        "Development-feasibility simulation, routing, valuation scoring, Monte Carlo, "
        "tribunal verdicts, and artifact access via the Model Context Protocol."
    ),
)

# ── Utilities ─────────────────────────────────────────────────────────────────

def _safe_json(obj: Any) -> Any:
    """Ensure return values are JSON-serializable for MCP transport."""
    if isinstance(obj, dict):
        return {str(k): _safe_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_safe_json(item) for item in obj]
    if hasattr(obj, "__float__"):
        return float(obj)
    return obj


def _get_run_repository():
    """Phase 10 (G-17 / TD-013) — single point of construction for the
    repository facade. Pulled in lazily so the MCP server module stays
    importable in environments without the runtime/persistence layer."""
    from src.config.settings import config
    from src.runtime.runs.repository import RunRepository

    return RunRepository(data_root=config.Paths.BASE_DIR / "data")


def _resolve_city_slug() -> str:
    """Resolve the active city slug, honoring `REOS_CITY_SLUG` overrides."""
    explicit = os.getenv("REOS_CITY_SLUG", "").strip()
    if explicit:
        return explicit
    try:
        return _get_run_repository().canonical_city_slug
    except Exception:
        # Fallback to the legacy canonical when the repository isn't fully
        # constructible (e.g. degraded environment) — preserves Phase-0
        # invariant that MCP tools never crash on import.
        from src.api.service import CANONICAL_CITY_SLUG
        return CANONICAL_CITY_SLUG


def _resolve_run_dir(run_ref: str | None = None) -> Path:
    """
    Phase 10 (G-17 / TD-013): resolve the run directory exclusively via
    `RunRepository`. The repository handles both the canonical
    `data/scenarios/<slug>/runs/<ref>/` layout AND the legacy slug
    (`region_a_countryc_regional_link`) — see
    `RunRepository.candidate_city_slugs`.

    Falls back to `REOS_ACTIVE_RUN_REF` env var, then the latest run.
    """
    repo = _get_run_repository()
    city_slug = _resolve_city_slug()
    effective_ref = run_ref or os.getenv("REOS_ACTIVE_RUN_REF") or None
    paths = repo.resolve_run_paths(city_slug, effective_ref)
    return paths.run_dir


def _resolve_run_paths(run_ref: str | None = None):
    """TD-013 — return the canonical `RunPaths` for artifact-aware tools.

    The artifact tools use `paths.artifacts[<name>]` instead of walking up
    from `run_dir`, which removed the fragile `run_dir / ".." / "03_processed"`
    pattern. `RunRepository` is the same path source `_resolve_run_dir` uses.
    """
    repo = _get_run_repository()
    city_slug = _resolve_city_slug()
    effective_ref = run_ref or os.getenv("REOS_ACTIVE_RUN_REF") or None
    return repo.resolve_run_paths(city_slug, effective_ref)


def _read_json(path: Path) -> Any:
    """Phase 10 (G-17): JSON read goes through `LocalArtifactStore` so the
    same defensive behaviour applies whether the path is canonical or legacy."""
    try:
        repo = _get_run_repository()
        return repo.read_json(Path(path), default={})
    except Exception:
        # Defensive — preserves the prior "never raise on read" contract.
        try:
            return json.loads(Path(path).read_text(encoding="utf-8"))
        except Exception:
            return {}


def _read_text(path: Path) -> str:
    """Phase 10 (G-17): text read goes through `LocalArtifactStore`."""
    try:
        repo = _get_run_repository()
        text = repo.read_text(Path(path))
        return text or ""
    except Exception:
        try:
            return Path(path).read_text(encoding="utf-8")
        except Exception:
            return ""


def _parse_triplets(raw_section: str) -> list[dict[str, str]]:
    pattern = re.compile(r'\((.+?)\)\s*-\[(.+?)\]->\s*\((.+?)\)')
    triplets = []
    for line in raw_section.splitlines():
        m = pattern.search(line)
        if m:
            triplets.append({
                "subject": m.group(1).strip(),
                "predicate": m.group(2).strip(),
                "object": m.group(3).strip(),
                "raw": m.group(0),
            })
    return triplets


# ── Simulation tools ──────────────────────────────────────────────────────────

def _load_asset_registry() -> dict[str, typing.Any]:
    """Locate a valuation registry (with a non-empty canonical_catalog) so
    the LandValuationOracle can be constructed outside a live pipeline run: prefer
    the most-recent run's registry artifact, fall back to the shared
    `data/02_interim/` copy. (The artifact filename `asset_input_registry.json`
    is kept as the on-disk persistence contract.)"""
    import json
    from pathlib import Path

    from src.config.settings import config

    base = config.Paths.BASE_DIR
    candidates: list[Path] = sorted(
        base.glob("data/scenarios/*/runs/*/02_interim/asset_input_registry.json"),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    candidates.append(base / "data" / "02_interim" / "asset_input_registry.json")
    for path in candidates:
        if not path.exists():
            continue
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001
            continue
        if isinstance(data, dict) and data.get("canonical_catalog"):
            return data
    raise RuntimeError("No valuation registry found (run the pipeline once to build one).")


@mcp.tool()
def simulate_site_valuation(primary_area_sqm: float, secondary_area_sqm: float) -> dict[str, typing.Any]:
    """
    Run a LandValuationOracle simulation for a land assembly.

    The two positional arguments are the primary and secondary parcel areas
    (m²) being assembled. Returns the assembly's GDV, buildable area,
    development margin, and development-potential score.
    """
    try:
        from src.business_case.land_valuation import LandValuationOracle

        oracle = LandValuationOracle(_load_asset_registry())
        result = oracle.predict_blend(
            float(primary_area_sqm), float(secondary_area_sqm),
            zoning="mixed_use",
        )
        return _safe_json(result)
    except Exception as exc:  # noqa: BLE001
        return {"error": str(exc)}


@mcp.tool()
def calculate_pipeline_route(hub_node_id: str, gateway_node_id: str) -> dict[str, typing.Any]:
    """
    Calculate 3D pipeline route between a hub node and an energy gateway.
    Returns pipeline length (km), estimated CAPEX, and elevation profile.
    """
    try:
        from src.business_case.pipeline_router import PipelineRouter
        from src.config.settings import config
        router = PipelineRouter(config)
        result = router.route_to_gateway(
            hub_node_id=hub_node_id,
            gateway_node_id=gateway_node_id,
        )
        return _safe_json(result)
    except Exception as exc:
        return {"error": str(exc)}


@mcp.tool()
def project_site_development_score(
    site_scale: float,
    mean_access_km: float,
    market_access_km: float,
    servicing_offset_pct: float = 0.0,
    secondary_use_ratio: float = 0.0,
) -> dict[str, typing.Any]:
    """
    Project the site-development score for a development configuration.
    Returns the deterministic score value and its marketability band.
    """
    try:
        from src.business_case.assumptions import load_business_case_assumptions
        from src.business_case.ci_score import (
            project_site_development_score as _project_score,
        )

        result = _project_score(
            ci_defaults={},
            assumptions=load_business_case_assumptions(),
            site_scale=float(site_scale),
            mean_access_km=float(mean_access_km),
            market_access_km=float(market_access_km),
            servicing_offset_pct=float(servicing_offset_pct),
            secondary_use_ratio=float(secondary_use_ratio),
        )
        return _safe_json(result)
    except Exception as exc:
        return {"error": str(exc)}


@mcp.tool()
def estimate_development_incentive(
    site_scale: float,
    mean_access_km: float,
    market_access_km: float,
    servicing_offset_pct: float = 0.0,
    secondary_use_ratio: float = 0.0,
) -> dict[str, typing.Any]:
    """
    Estimate the development-incentive signal for a development configuration:
    a bounded, score-derived incentive multiplier usable in the ALNS objective
    (land carries no carbon economics, so no credit revenue is exposed).
    """
    try:
        from src.business_case.assumptions import load_business_case_assumptions
        from src.business_case.ci_score import (
            estimate_development_incentive as _estimate_incentive,
        )

        result = _estimate_incentive(
            ci_defaults={},
            assumptions=load_business_case_assumptions(),
            site_scale=float(site_scale),
            mean_access_km=float(mean_access_km),
            market_access_km=float(market_access_km),
            servicing_offset_pct=float(servicing_offset_pct),
            secondary_use_ratio=float(secondary_use_ratio),
        )
        return _safe_json(result)
    except Exception as exc:
        return {"error": str(exc)}


# ── Static artifact readers ───────────────────────────────────────────────────

@mcp.tool()
def read_master_plan(run_ref: str = "") -> dict[str, Any]:
    """Read the site selection master plan JSON artifact for the given run."""
    try:
        paths = _resolve_run_paths(run_ref or None)
        return _safe_json(_read_json(paths.artifacts["masterPlan"]))
    except Exception as exc:
        return {"error": str(exc)}


@mcp.tool()
def read_business_projection(run_ref: str = "") -> dict[str, Any]:
    """Read the business case projection JSON artifact for the given run."""
    try:
        paths = _resolve_run_paths(run_ref or None)
        return _safe_json(_read_json(paths.artifacts["businessCaseProjection"]))
    except Exception as exc:
        return {"error": str(exc)}


@mcp.tool()
def read_sensitivity_frontier(run_ref: str = "") -> dict[str, Any]:
    """Read the Monte Carlo sensitivity / Pareto frontier JSON artifact."""
    try:
        paths = _resolve_run_paths(run_ref or None)
        return _safe_json(_read_json(paths.artifacts["sensitivityPareto"]))
    except Exception as exc:
        return {"error": str(exc)}


@mcp.tool()
def read_topological_insights(run_ref: str = "") -> dict[str, Any]:
    """Read the Topological Data Analysis insights JSON artifact."""
    try:
        paths = _resolve_run_paths(run_ref or None)
        return _safe_json(_read_json(paths.artifacts["topologicalInsights"]))
    except Exception as exc:
        return {"error": str(exc)}


# ── Agentic / tribunal artifact tools ────────────────────────────────────────

@mcp.tool()
def get_field_operations(run_ref: str = "") -> dict[str, Any]:
    """
    Return the field operations tasks generated by the tribunal for a run.
    Each task has: target, coordinates, action.
    """
    try:
        run_dir = _resolve_run_dir(run_ref or None)
        verdict = _read_json(run_dir / "04_agentic" / "investment_verdict.json")
        tasks = verdict.get("field_operations_tasks", []) or []
        return {
            "run_ref": run_ref or os.getenv("REOS_ACTIVE_RUN_REF", "latest"),
            "task_count": len(tasks),
            "field_operations_tasks": tasks,
        }
    except Exception as exc:
        return {"error": str(exc)}


@mcp.tool()
def get_market_graph(run_ref: str = "") -> dict[str, Any]:
    """
    Return the competitive market graph (GraphRAG triplets) for a run.
    Triplets describe relationships between land-market competitors (owners,
    developers, agencies) and parcels.

    Phase 13 (G-24): rejects any registry whose `schema_version` is unknown
    to the running build with a structured error rather than silently
    parsing an artifact this consumer doesn't understand.
    """
    from src.agentic_layer.services.schema_version_validator import (
        SchemaVersionUnsupported,
        validate_schema_version_strict,
    )

    try:
        run_dir = _resolve_run_dir(run_ref or None)
        registry = _read_json(run_dir / "04_agentic" / "maps_candidate_registry.json")
        try:
            validate_schema_version_strict(registry, source="maps_candidate_registry")
        except SchemaVersionUnsupported as exc:
            return exc.to_dict()
        raw_section = registry.get("market_dynamics_section", "") or ""
        triplets = _parse_triplets(raw_section)
        return {
            "run_ref": run_ref or os.getenv("REOS_ACTIVE_RUN_REF", "latest"),
            "triplet_count": len(triplets),
            "triplets": triplets,
            "raw_section": raw_section,
        }
    except Exception as exc:
        return {"error": str(exc)}


@mcp.tool()
def get_candidate_registry(run_ref: str = "") -> dict[str, Any]:
    """
    Return the LandIntel candidate registry for a run, with the canonical
    list of qualified candidates and registry-level telemetry blocks.

    Phase 13 (G-24): rejects unknown `schema_version` values with a
    structured `SCHEMA_VERSION_UNSUPPORTED` error so an old MCP build
    pointed at a newer registry refuses to mis-render it.
    """
    from src.agentic_layer.services.schema_version_validator import (
        SchemaVersionUnsupported,
        validate_schema_version_strict,
    )

    try:
        run_dir = _resolve_run_dir(run_ref or None)
        registry = _read_json(run_dir / "04_agentic" / "maps_candidate_registry.json")
        try:
            validate_schema_version_strict(registry, source="maps_candidate_registry")
        except SchemaVersionUnsupported as exc:
            return exc.to_dict()
        return _safe_json(registry)
    except Exception as exc:
        return {"error": str(exc)}


@mcp.tool()
def get_debate_transcript(run_ref: str = "") -> dict[str, Any]:
    """
    Return a summarized debate transcript from the investment tribunal.
    Arguments are truncated to 400 characters for concise presentation.
    """
    try:
        run_dir = _resolve_run_dir(run_ref or None)
        transcript = _read_json(run_dir / "04_agentic" / "debate_transcript.json")
        if not isinstance(transcript, list):
            return {"run_ref": run_ref, "rounds": []}
        summarized = [
            {
                "round": entry.get("round"),
                "role": entry.get("role"),
                "recommendation": entry.get("recommendation"),
                "argument_snippet": str(entry.get("argument", ""))[:400],
                "risk_flags": entry.get("risk_flags", []),
                "field_operations_tasks": entry.get("field_operations_tasks", []),
            }
            for entry in transcript
        ]
        return {
            "run_ref": run_ref or os.getenv("REOS_ACTIVE_RUN_REF", "latest"),
            "round_count": len(summarized),
            "rounds": summarized,
        }
    except Exception as exc:
        return {"error": str(exc)}


@mcp.tool()
def get_investment_memo(run_ref: str = "") -> dict[str, Any]:
    """
    Return the full investment memo markdown for a run.
    """
    try:
        run_dir = _resolve_run_dir(run_ref or None)
        memo = _read_text(run_dir / "04_agentic" / "final_investment_memo.md")
        return {
            "run_ref": run_ref or os.getenv("REOS_ACTIVE_RUN_REF", "latest"),
            "memo": memo,
            "char_count": len(memo),
        }
    except Exception as exc:
        return {"error": str(exc)}


@mcp.tool()
def get_run_status(run_ref: str = "") -> dict[str, Any]:
    """
    Return the execution status and tribunal verdict for a run.
    Reads pipeline_execution.json and workflow_state_final.json.
    """
    try:
        run_dir = _resolve_run_dir(run_ref or None)
        agentic_dir = run_dir / "04_agentic"
        pipeline_exec = _read_json(agentic_dir / "pipeline_execution.json")
        workflow_state = _read_json(agentic_dir / "workflow_state_final.json")
        verdict_data = _read_json(agentic_dir / "investment_verdict.json")
        return {
            "run_ref": run_ref or os.getenv("REOS_ACTIVE_RUN_REF", "latest"),
            "status": pipeline_exec.get("status") or workflow_state.get("status") or "unknown",
            "verdict": verdict_data.get("recommendation"),
            "consensus_reached": verdict_data.get("consensus_reached"),
            "rounds_completed": verdict_data.get("rounds_completed"),
            "risk_flags": verdict_data.get("risk_flags", []),
            "conditions": verdict_data.get("conditions", []),
        }
    except Exception as exc:
        return {"error": str(exc)}


@mcp.tool()
def run_region_analysis(city: str, country: str, radius_km: float = 60.0) -> dict[str, Any]:
    """
    Submit a new region analysis job via the FastAPI backend.
    Returns job_id and estimated completion time. Does NOT block.
    Requires the FastAPI server to be running on REOS_API_BASE_URL (default: http://localhost:8000).
    """
    try:
        import urllib.request
        api_base = os.getenv("REOS_API_BASE_URL", "http://localhost:8000")
        payload = json.dumps({
            "jobType": "pipeline",
            "city": city,
            "country": country,
            "radiusKm": radius_km,
        }).encode("utf-8")
        req = urllib.request.Request(
            f"{api_base}/api/v1/jobs",
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=10) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        return {
            "job_id": data.get("jobId") or data.get("job_id"),
            "status": "submitted",
            "city": city,
            "country": country,
            "radius_km": radius_km,
            "estimated_minutes": 8,
            "response": data,
        }
    except Exception as exc:
        return {"error": str(exc), "city": city, "country": country}


# ── Market research tool ──────────────────────────────────────────────────────

@mcp.tool()
def search_web_market_data(country: str) -> dict[str, Any]:
    """Search the web for real-estate / land market data (land prices, development incentives, regulations) for a country."""
    try:
        from ddgs import DDGS
        with DDGS() as ddgs:
            results = list(ddgs.text(
                f"real estate land prices development incentives property regulations {country} 2025",
                max_results=5,
            ))
        return {"country": country, "results": results}
    except Exception as exc:
        return {"error": str(exc), "country": country}


# ── Auth ─────────────────────────────────────────────────────────────────────
# This server runs over stdio (`mcp.run()` with no transport): whoever can spawn the process already has
# the repository and its .env, so there is no request to authenticate. HTTP access to MCP goes through
# FastAPI's `/api/v1/mcp` routes, guarded by `REOS_MCP_API_KEY` (when set) in `src/api/app.py`. An unused
# `_check_api_key` helper that looked like a guard (but was never called) was removed on 2026-09-13.


# ── Entrypoint ───────────────────────────────────────────────────────────────
if __name__ == "__main__":
    logger.info("=== Platform LandIntel MCP Server v7.0 ===")
    logger.info("Transport: stdio")
    logger.info("Tools registered: %d", len(mcp._tool_manager._tools))
    mcp.run()
