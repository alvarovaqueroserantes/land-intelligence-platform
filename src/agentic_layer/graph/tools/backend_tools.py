"""Backend tool wrappers used by the agentic workflow."""
from __future__ import annotations

from pathlib import Path
from typing import Any
import os

import networkx as nx
from langchain_core.tools import tool

from src.agentic_layer.rag_knowledge_base import CorporateKnowledgeBase
from src.agentic_layer.land_intel_agent import LandIntelAgent
from src.business_case.assumptions import load_business_case_assumptions
from src.business_case.ci_score import estimate_development_incentive, project_site_development_score
from src.business_case.pipeline_router import LandPipelineRouter
from src.business_case.registry_builder import AssetInputRegistryBuilder, BusinessContextRegistryBuilder
from src.business_case.land_valuation import LandValuationOracle
from src.config.logger import get_logger
from src.config.runtime import RunContext, build_run_context
from src.config.settings import config, read_json_file

logger = get_logger("AgenticBackendTools")


def _safe_error(message: str) -> dict[str, Any]:
    return {"error": message}


def _find_latest_run_dir() -> Path | None:
    scenarios_root = config.Paths.SCENARIOS_DIR
    if not scenarios_root.exists():
        return None
    candidates = sorted(
        scenarios_root.glob("*/runs/*"),
        key=lambda path: path.stat().st_mtime,
        reverse=True,
    )
    for path in candidates:
        if path.is_dir():
            return path
    return None


def _resolve_active_run_dir() -> Path | None:
    env_path = (os.getenv("REOS_ACTIVE_RUN_DIR") or "").strip()
    if env_path:
        candidate = Path(env_path)
        if candidate.exists():
            return candidate
    return _find_latest_run_dir()


def _resolve_active_run_context() -> RunContext | None:
    run_dir = _resolve_active_run_dir()
    if run_dir is None:
        return None

    city_slug = run_dir.parents[1].name if run_dir.parent.name == "runs" else run_dir.parents[0].name
    city_manifest = read_json_file(run_dir.parents[1] / "city_manifest.json", default={}) if run_dir.parent.name == "runs" else read_json_file(run_dir.parent / "city_manifest.json", default={})
    city_name = str(city_manifest.get("city_name", city_slug.replace("_", " ").title()))
    storage_mode = "overwrite" if run_dir.name == "current" else "versioned"
    run_id = run_dir.name
    return build_run_context(city_name=city_name, storage_mode=storage_mode, run_id=run_id)


def _artifact_path(subdir: str, filename: str) -> Path | None:
    run_dir = _resolve_active_run_dir()
    if run_dir is None:
        return None
    return run_dir / subdir / filename


@tool
def search_web_market_data(country: str) -> dict[str, Any]:
    """Search and synthesize market data for a country using the Site Scout agent."""
    try:
        return LandIntelAgent().hunt_market(country)
    except Exception as exc:
        return _safe_error(str(exc))


@tool
def read_master_plan() -> dict[str, Any]:
    """Read the active run's site selection master plan."""
    path = _artifact_path("03_processed", "site_selection_master_plan.json")
    if path is None or not path.exists():
        return _safe_error("site_selection_master_plan.json not found.")
    return read_json_file(path, default={})


@tool
def read_topological_insights() -> dict[str, Any]:
    """Read the active run's topological insights artifact."""
    path = _artifact_path("03_processed", "topological_insights.json")
    if path is None or not path.exists():
        return _safe_error("topological_insights.json not found.")
    return read_json_file(path, default={})


@tool
def read_business_projection() -> dict[str, Any]:
    """Read the active run's business-case projection artifact."""
    path = _artifact_path("03_processed", "business_case_projection.json")
    if path is None or not path.exists():
        return _safe_error("business_case_projection.json not found.")
    return read_json_file(path, default={})


@tool
def read_sensitivity_frontier() -> dict[str, Any]:
    """Read the active run's Monte Carlo sensitivity artifact."""
    path = _artifact_path("03_processed", "sensitivity_pareto.json")
    if path is None or not path.exists():
        return _safe_error("sensitivity_pareto.json not found.")
    return read_json_file(path, default={})


@tool
def query_corporate_knowledge_base(question: str, fallback_value: float = 0.0) -> dict[str, Any]:
    """Extract a numeric parameter from the multimodal corporate knowledge base."""
    try:
        kb = CorporateKnowledgeBase()
        value = kb.query_parameter(question, fallback_value=float(fallback_value))
        return {"question": question, "value": float(value), "fallback_value": float(fallback_value)}
    except Exception as exc:
        return _safe_error(str(exc))


def _load_or_build_asset_registry() -> dict[str, Any]:
    context = _resolve_active_run_context()
    if context is None:
        raise FileNotFoundError("No active run context found.")
    path = context.interim_dir / "asset_input_registry.json"
    if path.exists():
        return read_json_file(path, default={})
    return AssetInputRegistryBuilder(context).execute()


def _load_or_build_business_registry() -> dict[str, Any]:
    context = _resolve_active_run_context()
    if context is None:
        raise FileNotFoundError("No active run context found.")
    path = context.interim_dir / "business_context_registry.json"
    if path.exists():
        return read_json_file(path, default={})
    return BusinessContextRegistryBuilder(context).execute()


@tool
def simulate_site_valuation(primary_area_sqm: float, secondary_area_sqm: float) -> dict[str, Any]:
    """Run the land valuation oracle for a primary/secondary parcel-area assembly.

    Returns the assembly's GDV, buildable area, development margin, and
    development-potential score for the combined parcel areas (m²).
    """
    try:
        valuation_registry = _load_or_build_asset_registry()
        oracle = LandValuationOracle(valuation_registry)
        return oracle.predict_blend(float(primary_area_sqm), float(secondary_area_sqm))
    except Exception as exc:
        return _safe_error(str(exc))


@tool
def calculate_pipeline_route(hub_node_id: str, gateway_node_id: str) -> dict[str, Any]:
    """Calculate servicing-corridor / access routing on the active run metric graph."""
    graph_path = _artifact_path("02_interim", "metric_topology.graphml")
    if graph_path is None or not graph_path.exists():
        return _safe_error("metric_topology.graphml not found.")

    try:
        if hub_node_id == "current_hub":
            topo = read_topological_insights.invoke({})
            if "error" in topo:
                return topo
            hub_node_id = str(
                topo.get("recommended_anchor_node_id")
                or topo.get("recommended_plant_node_id")
                or ""
            )
        graph = nx.read_graphml(graph_path)
        router = LandPipelineRouter(graph)
        return router.route_to_gateway(str(hub_node_id), str(gateway_node_id))
    except Exception as exc:
        return _safe_error(str(exc))


@tool
def project_site_development_score_tool(
    site_scale: float,
    mean_access_km: float,
    market_access_km: float,
    servicing_offset_pct: float = 0.0,
    secondary_use_ratio: float = 0.0,
) -> dict[str, Any]:
    """Project the site-development score for a given access/servicing configuration."""
    try:
        business_registry = _load_or_build_business_registry()
        assumptions = load_business_case_assumptions()
        return project_site_development_score(
            ci_defaults=dict(business_registry.get("ci_defaults", {})),
            assumptions=assumptions,
            site_scale=float(site_scale),
            mean_access_km=float(mean_access_km),
            market_access_km=float(market_access_km),
            servicing_offset_pct=float(servicing_offset_pct),
            secondary_use_ratio=float(secondary_use_ratio),
        )
    except Exception as exc:
        return _safe_error(str(exc))


@tool
def estimate_development_incentive_tool(
    site_scale: float,
    mean_access_km: float,
    market_access_km: float,
    servicing_offset_pct: float = 0.0,
    secondary_use_ratio: float = 0.0,
) -> dict[str, Any]:
    """Estimate the development-incentive signal for a given site configuration."""
    try:
        business_registry = _load_or_build_business_registry()
        assumptions = load_business_case_assumptions()
        return estimate_development_incentive(
            ci_defaults=dict(business_registry.get("ci_defaults", {})),
            assumptions=assumptions,
            site_scale=float(site_scale),
            mean_access_km=float(mean_access_km),
            market_access_km=float(market_access_km),
            servicing_offset_pct=float(servicing_offset_pct),
            secondary_use_ratio=float(secondary_use_ratio),
        )
    except Exception as exc:
        return _safe_error(str(exc))
