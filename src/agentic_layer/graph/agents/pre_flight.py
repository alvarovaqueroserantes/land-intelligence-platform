"""Pre-flight agents: data audit, scenario planning and optional enrichment."""
from __future__ import annotations

from datetime import UTC, datetime
import os
from pathlib import Path
import re
from typing import Any

from pydantic import BaseModel, Field

from src.agentic_layer.graph.state import AgenticWorkflowState
from src.config.logger import get_logger
from src.config.settings import config

logger = get_logger("AgenticPreFlight")

LOCAL_FINANCIAL_COVERAGE = {"countrya", "countryc"}
COUNTRY_PATTERNS = {
    "countryf": ("countryf",),
    "countryb": ("countryb",),
    "countryd": ("countryd",),
    "countrya": ("countrya", "region_a"),
    "countryc": ("countryc",),
    "united arab emirates": ("dubai", "uae", "united arab emirates"),
}


def _required_inputs() -> dict[str, Path]:
    return {
        "asset_uml_csv": config.Paths.CLIENT_ASSET_INPUTS / "0c. UML-Jan-2026.csv",
        "asset_kml": config.Paths.CLIENT_ASSET_INPUTS / "static_reference_sources.kml",
        "financial_inputs_csv": config.Paths.CLIENT_VALUATION / "0b. Upgrading BC001 rev4 Businesscase CountryC_JBu_JT_Financial_inputs.csv",
        "ci_score_csv": config.Paths.CLIENT_VALUATION / "0e. Fuel framework_CI-score_Calc.csv",
        "asia_gas_tracker_xlsx": config.Paths.CLIENT_INFRA / "Asia-Gas-Tracker-2023-07.xlsx",
    }


def _generate_run_id() -> str:
    return datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")


def _relative(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(config.Paths.BASE_DIR.resolve()))
    except ValueError:
        return str(path.resolve())


def _list_docs(directory: Path, suffixes: tuple[str, ...]) -> list[Path]:
    if not directory.exists():
        return []
    return sorted(path for path in directory.rglob("*") if path.is_file() and path.suffix.lower() in suffixes)


def _infer_country(text: str) -> str | None:
    lowered = text.lower()
    for country, patterns in COUNTRY_PATTERNS.items():
        if any(pattern in lowered for pattern in patterns):
            return country.title()
    return None


def _contains_any(text: str, patterns: tuple[str, ...]) -> bool:
    lowered = text.lower()
    return any(pattern in lowered for pattern in patterns)


class ScenarioPlanModel(BaseModel):
    scenario_country: str | None = Field(default=None)
    risk_mode: str = Field(default="balanced")
    ets_sensitive: bool = Field(default=False)
    carbon_priority: bool = Field(default=False)
    recommended_monte_carlo_simulations: int | None = Field(default=None)


def pre_run_data_audit(state: AgenticWorkflowState) -> dict[str, Any]:
    required_inputs = _required_inputs()
    missing_files = [_relative(path) for path in required_inputs.values() if not path.exists()]
    asset_docs = _list_docs(config.Paths.CLIENT_SPATIAL_METHODS, (".pdf",))
    financial_docs = _list_docs(config.Paths.CLIENT_VALUATION, (".pdf", ".ppt", ".pptx"))
    faiss_index = config.Paths.CACHE_DIR / "faiss_index" / "index.faiss"
    rag_corpus_gaps: list[str] = []
    if not asset_docs:
        rag_corpus_gaps.append("spatial_methods_document_corpus_empty")
    if not financial_docs:
        rag_corpus_gaps.append("valuation_document_corpus_empty")
    if not faiss_index.exists():
        rag_corpus_gaps.append("faiss_index_missing")

    blocking = bool(missing_files)
    findings = []
    if missing_files:
        findings.append(f"Missing deterministic client inputs: {', '.join(missing_files)}")
    if rag_corpus_gaps:
        findings.append(f"RAG corpus gaps detected: {', '.join(rag_corpus_gaps)}")
    if not findings:
        findings.append("Deterministic client inputs and RAG corpus look structurally ready.")

    audit = {
        "status": "blocked" if blocking else "ready",
        "summary": "Pre-run data audit completed.",
        "findings": findings,
        "metrics": {
            "required_input_count": len(required_inputs),
            "missing_required_input_count": len(missing_files),
            "asset_document_count": len(asset_docs),
            "financial_document_count": len(financial_docs),
            "faiss_index_present": faiss_index.exists(),
        },
        "artifact_paths": [],
    }
    return {
        "missing_data_flags": {
            "blocking": blocking,
            "needs_financial_enrichment": False,
            "needs_asset_enrichment": False,
            "missing_files": missing_files,
            "rag_corpus_gaps": rag_corpus_gaps,
        },
        "audits": {"preflight": audit},
        "warnings": [] if not rag_corpus_gaps else ["RAG corpus is incomplete or not fully materialized."],
    }


def _heuristic_scenario_plan(state: AgenticWorkflowState) -> ScenarioPlanModel:
    prompt = str(state.get("user_prompt", ""))
    city = str(state.get("scenario_city") or "").strip()

    risk_mode = "balanced"
    if _contains_any(prompt, ("ignora el riesgo", "ignore risk", "risk off")):
        risk_mode = "ignore_risk"
    elif _contains_any(prompt, ("ultra-seguro", "muy conservador", "ultra safe", "very conservative", "low exposure")):
        risk_mode = "ultra_safe"

    ets_sensitive = _contains_any(prompt, ("ets", "volatilidad", "volatility", "carbon market", "co2 price"))
    carbon_priority = _contains_any(prompt, ("carbono", "carbon", "ci-score", "ci score", "creditos de carbono", "credits"))
    scenario_country = _infer_country(f"{city} {prompt}")

    recommended_monte_carlo_simulations = None
    if ets_sensitive:
        recommended_monte_carlo_simulations = max(int(config.Runtime.MONTE_CARLO_SIMULATIONS), 1500)

    return ScenarioPlanModel(
        scenario_country=scenario_country,
        risk_mode=risk_mode,
        ets_sensitive=ets_sensitive,
        carbon_priority=carbon_priority,
        recommended_monte_carlo_simulations=recommended_monte_carlo_simulations,
    )


def scenario_config_planner(state: AgenticWorkflowState) -> dict[str, Any]:
    prompt = str(state.get("user_prompt", "")).strip()
    explicit_city = str(state.get("scenario_city") or "").strip() or None
    current_flags = dict(state.get("missing_data_flags", {}))
    warnings = list(state.get("warnings", []))
    errors = list(state.get("errors", []))

    plan = _heuristic_scenario_plan(state)
    scenario_country = plan.scenario_country
    scenario_city = explicit_city

    if not scenario_city:
        if scenario_country and scenario_country.lower() not in LOCAL_FINANCIAL_COVERAGE:
            scenario_city = "Unresolved Scenario"
            current_flags["blocking"] = True
            warnings.append(
                "Prompt references a non-default geography without an explicit city. Workflow will stop with a blocking memo."
            )
        else:
            scenario_city = config.Spatial.REGION_NAME

    env_overrides: dict[str, str] = {}
    if plan.risk_mode == "ignore_risk":
        env_overrides["REOS_ALNS_RAR_ALPHA"] = "0.1"
    elif plan.risk_mode == "ultra_safe":
        env_overrides["REOS_ALNS_RAR_ALPHA"] = "1.5"
    if plan.recommended_monte_carlo_simulations is not None:
        env_overrides["REOS_MONTE_CARLO_SIMULATIONS"] = str(plan.recommended_monte_carlo_simulations)
        env_overrides["REOS_ALNS_RAR_SAMPLES"] = str(plan.recommended_monte_carlo_simulations)

    requested_run_ref = state.get("requested_run_ref")
    run_id = str(requested_run_ref or _generate_run_id())
    cli_args = [
        "--city",
        str(scenario_city),
        "--storage-mode",
        "versioned",
        "--run-id",
        run_id,
        "--cache-policy",
        config.Runtime.CACHE_POLICY,
    ]
    pipeline_request = {
        "city": scenario_city,
        "storage_mode": "versioned",
        "cache_policy": config.Runtime.CACHE_POLICY,
        "run_id": run_id,
        "env_overrides": env_overrides,
        "cli_args": cli_args,
    }

    return {
        "scenario_city": scenario_city,
        "scenario_country": scenario_country,
        "goal_profile": {
            "risk_mode": plan.risk_mode,
            "ets_sensitive": plan.ets_sensitive,
            "carbon_priority": plan.carbon_priority,
            "planner_mode": "heuristic",
        },
        "pipeline_request": pipeline_request,
        "pipeline_run_ref": run_id,
        "missing_data_flags": current_flags,
        "warnings": warnings,
        "errors": errors,
    }


def maybe_enrich_missing_context(state: AgenticWorkflowState) -> dict[str, Any]:
    flags = dict(state.get("missing_data_flags", {}))
    env_overrides = dict(state.get("pipeline_request", {}).get("env_overrides", {}))
    actions: list[str] = []
    warnings: list[str] = []
    errors: list[str] = []

    scenario_country = str(state.get("scenario_country") or "").strip()
    allow_web_enrichment = bool(state.get("allow_web_enrichment", False))
    needs_financial_enrichment = bool(scenario_country) and scenario_country.lower() not in LOCAL_FINANCIAL_COVERAGE
    flags["needs_financial_enrichment"] = needs_financial_enrichment

    if not needs_financial_enrichment:
        return {
            "missing_data_flags": flags,
            "enrichment_actions": actions,
        }

    if not allow_web_enrichment:
        flags["blocking"] = True
        warnings.append(
            f"Financial context for {scenario_country} is outside local corpus coverage and web enrichment is disabled."
        )
        return {
            "missing_data_flags": flags,
            "warnings": warnings,
            "enrichment_actions": actions,
        }

    try:
        from src.agentic_layer.land_intel_agent import LandIntelAgent
        hunter = LandIntelAgent()
        hunter.hunt_market(scenario_country)
        synthetic_path = config.Paths.BASE_DIR / "data" / "04_external" / "synthetic_contexts" / f"{scenario_country.lower().replace(' ', '_')}_business_context.json"
        env_overrides["REOS_SYNTHETIC_MARKET_CONTEXT"] = str(synthetic_path.resolve())
        actions.append(f"Synthetic market context generated for {scenario_country}: {synthetic_path}")
        flags["needs_financial_enrichment"] = False
    except Exception as exc:
        flags["blocking"] = True
        errors.append(f"LandIntel enrichment failed for {scenario_country}: {exc}")

    updated_request = dict(state.get("pipeline_request", {}))
    updated_request["env_overrides"] = env_overrides
    return {
        "pipeline_request": updated_request,
        "missing_data_flags": flags,
        "enrichment_actions": actions,
        "warnings": warnings,
        "errors": errors,
    }
