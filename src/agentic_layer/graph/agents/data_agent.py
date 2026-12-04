"""
Data Completeness & Regulatory Agent.

Author: Lead AI Solutions Architect
Description:
    Audits the client input data lake for completeness, evaluates RAG
    corpus coverage, infers the scenario geography, and optionally
    deploys the LandIntel for web-based market data enrichment.

    Combines the deterministic logic of the V1 pre_flight.py with
    LLM-powered reasoning for gap analysis and scenario planning.

Business Impact:
    Ensures that the mathematical pipeline receives complete and
    defensible input data. Blocks execution early if critical data
    is missing, saving ~66 seconds of wasted compute.
"""
from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage

from src.agentic_layer.graph.state import AgenticWorkflowState
from src.agentic_layer.graph.tools.backend_tools import search_web_market_data
from src.agentic_layer.graph.tools.llm_factory import catalog_prompt, get_reasoning_llm
from src.agentic_layer.land_heuristics import infer_land_plan
from src.agentic_layer.prompts import doctrine_prefix
from src.config.logger import get_logger
from src.config.settings import config, read_json_file

logger = get_logger("DataAgent")

LOCAL_FINANCIAL_COVERAGE = {"countrya", "countryc"}

COUNTRY_PATTERNS = {
    "countryf": ("countryf",),
    "countryb": ("countryb",),
    "countryd": ("countryd",),
    "countrye": ("countrye",),
    "countrya": ("countrya", "region_a"),
    "countryc": ("countryc",),
    "united arab emirates": ("dubai", "uae", "united arab emirates"),
}

# Districts/states where hyper-local LandIntel enrichment is always forced,
# even when the parent country is in LOCAL_FINANCIAL_COVERAGE.
DISTRICT_PATTERNS: dict[str, tuple[str, ...]] = {
    "Region A": ("region_a", "region_a example_town", "cityt", "regionl", "example_town", "tanjung langsat"),
    "Region B": ("regione", "shah alam", "cityb"),
    "CityA": ("citya", "cityb valley"),
    "RegionG": ("regiong", "kota kinabalu"),
    "RegionH": ("regionh", "cityo"),
    "CountryC": ("countryc",),
}


def _required_inputs() -> dict[str, Path]:
    """Return the map of required deterministic input files."""
    return {
        "asset_uml_csv": config.Paths.CLIENT_ASSET_INPUTS / "0c. UML-Jan-2026.csv",
        "asset_kml": config.Paths.CLIENT_ASSET_INPUTS / "static_reference_sources.kml",
        "financial_inputs_csv": config.Paths.CLIENT_VALUATION / "0b. Upgrading BC001 rev4 Businesscase CountryC_JBu_JT_Financial_inputs.csv",
        "ci_score_csv": config.Paths.CLIENT_VALUATION / "0e. Fuel framework_CI-score_Calc.csv",
        "asia_gas_tracker_xlsx": config.Paths.CLIENT_INFRA / "Asia-Gas-Tracker-2023-07.xlsx",
    }


def _relative(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(config.Paths.BASE_DIR.resolve()))
    except ValueError:
        return str(path.resolve())


def _list_docs(directory: Path, suffixes: tuple[str, ...]) -> list[Path]:
    if not directory.exists():
        return []
    return sorted(p for p in directory.rglob("*") if p.is_file() and p.suffix.lower() in suffixes)


def _infer_country(text: str) -> str | None:
    lowered = text.lower()
    for country, patterns in COUNTRY_PATTERNS.items():
        if any(pattern in lowered for pattern in patterns):
            return country.title()
    return None


def _infer_district(city: str, prompt: str) -> str | None:
    """Identify a specific district/state from city name and user prompt text."""
    combined = f"{city} {prompt}".lower()
    for district, patterns in DISTRICT_PATTERNS.items():
        if any(p in combined for p in patterns):
            return district
    return None


def _contains_any(text: str, patterns: tuple[str, ...]) -> bool:
    lowered = text.lower()
    return any(p in lowered for p in patterns)


def _generate_run_id() -> str:
    return datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")


def _coerce_anchor_site(value: Any) -> dict[str, float] | None:
    if isinstance(value, dict):
        lat = value.get("lat")
        lon = value.get("lon")
    elif isinstance(value, (tuple, list)) and len(value) >= 2:
        lat, lon = value[0], value[1]
    else:
        return None
    try:
        if lat in (None, "") or lon in (None, ""):
            return None
        return {"lat": float(lat), "lon": float(lon)}
    except Exception:
        return None


def _find_run_manifest_by_ref(run_ref: str | None) -> dict[str, Any]:
    safe_ref = str(run_ref or "").strip()
    if not safe_ref:
        return {}
    for manifest_path in sorted(config.Paths.SCENARIOS_DIR.glob(f"*/runs/{safe_ref}/manifests/run_manifest.json")):
        payload = read_json_file(manifest_path, default={})
        if isinstance(payload, dict):
            return payload
    return {}


def _resolve_coordinate_context(state: AgenticWorkflowState) -> tuple[dict[str, float] | None, float | None]:
    anchor_site = _coerce_anchor_site(state.get("anchor_site"))
    radius_km = None
    try:
        radius_value = state.get("search_radius_km")
        if radius_value not in (None, ""):
            radius_km = float(radius_value)
    except Exception:
        radius_km = None

    if anchor_site is not None and radius_km is not None:
        return anchor_site, radius_km

    manifest = _find_run_manifest_by_ref(str(state.get("requested_run_ref") or ""))
    if anchor_site is None:
        anchor_site = _coerce_anchor_site(manifest.get("anchor_site"))
    if radius_km is None:
        try:
            radius_km = float(manifest.get("anchor_radius_km")) if manifest.get("anchor_radius_km") not in (None, "") else None
        except Exception:
            radius_km = None
    return anchor_site, radius_km


DATA_AGENT_SYSTEM_PROMPT = doctrine_prefix() + """\
You are the Data Completeness & Regulatory Agent of the Platform Cognitive Board.
Your role is to analyze input data readiness and provide a strategic assessment.

You have been given:
1. A list of required input files and their availability status.
2. The RAG corpus coverage status.
3. The user's business request.
4. The inferred target geography.

Your job:
- Assess whether the data is sufficient to run the mathematical pipeline.
- Use rag_search to query the corporate knowledge base for regulatory context, tax rates, or technical benchmarks if they are not explicitly in the client files.
- If critical files are missing, explain the business impact.
- If the target geography is outside local financial coverage, recommend web enrichment.
- Provide a risk mode recommendation based on the user's language (conservative/balanced/aggressive).
- Detect if the user mentions carbon markets, ETS volatility, or CI-score concerns.

Return a structured analysis with your findings and recommendations.
"""


def data_agent(state: AgenticWorkflowState) -> dict[str, Any]:
    """
    Data Completeness & Regulatory Agent node.

    Performs deterministic data audit, then optionally uses LLM for
    strategic assessment and web enrichment.
    """
    user_prompt = str(state.get("user_prompt", ""))
    explicit_city = str(state.get("scenario_city") or "").strip() or None

    # ── 1. Deterministic data audit ──────────────────────────────────────
    required_inputs = _required_inputs()
    missing_files = [_relative(p) for p in required_inputs.values() if not p.exists()]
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

    # ── 2. Geography inference ───────────────────────────────────────────
    scenario_country = _infer_country(f"{explicit_city or ''} {user_prompt}")
    scenario_city = explicit_city or config.Spatial.REGION_NAME
    inferred_district = _infer_district(scenario_city or "", user_prompt)

    if not explicit_city and scenario_country and scenario_country.lower() not in LOCAL_FINANCIAL_COVERAGE:
        scenario_city = "Unresolved Scenario"

    # ── 3. Risk mode heuristic ───────────────────────────────────────────
    risk_mode = "balanced"
    if _contains_any(user_prompt, ("ignora el riesgo", "ignore risk", "risk off")):
        risk_mode = "ignore_risk"
    elif _contains_any(user_prompt, ("ultra-seguro", "muy conservador", "ultra safe", "very conservative")):
        risk_mode = "ultra_safe"

    ets_sensitive = _contains_any(user_prompt, ("ets", "volatilidad", "volatility", "carbon market", "co2 price"))
    carbon_priority = _contains_any(user_prompt, ("carbono", "carbon", "ci-score", "ci score", "creditos de carbono"))
    anchor_site, search_radius_km = _resolve_coordinate_context(state)
    heuristic_land_plan = infer_land_plan(
        anchor_site=anchor_site,
        radius_km=search_radius_km,
        locality_label=scenario_city,
        enable_rag=True,
    )

    # ── 4. Web enrichment if needed ──────────────────────────────────────
    # Force hyper-local enrichment when a specific district is detected, even for
    # countries in LOCAL_FINANCIAL_COVERAGE (e.g. CountryA/Region A uses district-level
    # PEERV tariffs, SEDA FiT, and Bursa Carbon Exchange rates instead of national averages).
    needs_enrichment = bool(scenario_country) and (
        scenario_country.lower() not in LOCAL_FINANCIAL_COVERAGE
        or inferred_district is not None
    )
    enrichment_actions: list[str] = []
    env_overrides: dict[str, str] = {}
    enrichment_warnings: list[str] = []
    enrichment_errors: list[str] = []

    if needs_enrichment and state.get("allow_web_enrichment", False):
        try:
            result = search_web_market_data.invoke({
                "country": scenario_country,
                "district": inferred_district or "",
            })
            if "error" not in result:
                district_part = (
                    f"_{inferred_district.lower().replace(' ', '_')}"
                    if inferred_district else ""
                )
                synthetic_path = (
                    config.Paths.BASE_DIR / "data" / "04_external" / "synthetic_contexts"
                    / f"{scenario_country.lower().replace(' ', '_')}{district_part}_business_context.json"
                )
                env_overrides["REOS_SYNTHETIC_MARKET_CONTEXT"] = str(synthetic_path.resolve())
                location_label = f"{inferred_district}, {scenario_country}" if inferred_district else scenario_country
                enrichment_actions.append(f"LandIntel deployed for {location_label}")
                needs_enrichment = False
            else:
                enrichment_errors.append(f"LandIntel failed: {result['error']}")
                blocking = True
        except Exception as exc:
            enrichment_errors.append(f"LandIntel exception: {exc}")
            blocking = True
    elif needs_enrichment:
        enrichment_is_required = bool(scenario_country) and scenario_country.lower() not in LOCAL_FINANCIAL_COVERAGE
        blocking = blocking or enrichment_is_required
        enrichment_warnings.append(
            (
                f"Financial context for {scenario_country} outside local coverage. Web enrichment disabled."
                if enrichment_is_required
                else f"Hyper-local enrichment for {inferred_district}, {scenario_country} disabled. Using deterministic local context."
            )
        )

    # ── 5. LLM strategic assessment ──────────────────────────────────────
    llm_assessment = ""
    llm = get_reasoning_llm()
    if llm is not None:
        try:
            user_msg = (
                f"User request: {user_prompt}\n\n"
                f"Target geography: {scenario_country or 'Global coordinate fallback'} (city: {scenario_city})\n"
                f"Missing files ({len(missing_files)}): {', '.join(missing_files) or 'none'}\n"
                f"RAG gaps: {', '.join(rag_corpus_gaps) or 'none'}\n"
                f"Blocking: {blocking}\n"
                f"Risk mode detected: {risk_mode}\n"
                f"ETS sensitive: {ets_sensitive}\n"
                f"Carbon priority: {carbon_priority}\n\n"
                "Provide your assessment in 3-5 concise bullet points."
            )
            response = llm.invoke([
                SystemMessage(content=[{
                    "type": "text",
                    "text": catalog_prompt("data", DATA_AGENT_SYSTEM_PROMPT),
                    "cache_control": {"type": "ephemeral"},
                }]),
                HumanMessage(content=user_msg),
            ])
            llm_assessment = str(response.content)
        except Exception as exc:
            logger.warning("Data Agent LLM assessment failed: %s", exc)

    # ── 6. Build pipeline request ────────────────────────────────────────
    if risk_mode == "ignore_risk":
        env_overrides["REOS_ALNS_RAR_ALPHA"] = "0.1"
    elif risk_mode == "ultra_safe":
        env_overrides["REOS_ALNS_RAR_ALPHA"] = "1.5"

    recommended_mc = None
    if ets_sensitive:
        recommended_mc = max(int(config.Runtime.MONTE_CARLO_SIMULATIONS), 1500)
        env_overrides["REOS_MONTE_CARLO_SIMULATIONS"] = str(recommended_mc)
        env_overrides["REOS_ALNS_RAR_SAMPLES"] = str(recommended_mc)

    run_id = str(state.get("requested_run_ref") or _generate_run_id())
    cli_args = [
        "--city", str(scenario_city),
        "--storage-mode", "versioned",
        "--run-id", run_id,
        "--cache-policy", config.Runtime.CACHE_POLICY,
    ]
    pipeline_request = {
        "city": scenario_city,
        "storage_mode": "versioned",
        "cache_policy": config.Runtime.CACHE_POLICY,
        "run_id": run_id,
        "env_overrides": env_overrides,
        "cli_args": cli_args,
    }

    # ── 7. Compile report ────────────────────────────────────────────────
    findings = []
    if missing_files:
        findings.append(f"Missing deterministic inputs: {', '.join(missing_files)}")
    if rag_corpus_gaps:
        findings.append(f"RAG corpus gaps: {', '.join(rag_corpus_gaps)}")
    if not findings:
        findings.append("All deterministic inputs and RAG corpus are structurally ready.")
    if llm_assessment:
        findings.append(f"LLM Assessment: {llm_assessment}")

    return {
        "scenario_city": scenario_city,
        "scenario_country": scenario_country,
        "goal_profile": {
            "risk_mode": risk_mode,
            "ets_sensitive": ets_sensitive,
            "carbon_priority": carbon_priority,
            "planner_mode": "autonomous" if llm is not None else "heuristic",
            "land_plan_source": heuristic_land_plan.get("source"),
        },
        "anchor_site": anchor_site,
        "search_radius_km": search_radius_km,
        "heuristic_land_plan": heuristic_land_plan,
        "pipeline_request": pipeline_request,
        "pipeline_run_ref": run_id,
        "missing_data_flags": {
            "blocking": blocking,
            "needs_financial_enrichment": needs_enrichment,
            "needs_asset_enrichment": False,
            "missing_files": missing_files,
            "rag_corpus_gaps": rag_corpus_gaps,
        },
        "enrichment_actions": enrichment_actions,
        "warnings": enrichment_warnings + (
            ["RAG corpus incomplete."] if rag_corpus_gaps else []
        ),
        "errors": enrichment_errors,
        "audits": {
            "preflight": {
                "status": "blocked" if blocking else "ready",
                "summary": "Data completeness audit completed.",
                "findings": findings,
                "metrics": {
                    "required_count": len(required_inputs),
                    "missing_count": len(missing_files),
                    "asset_doc_count": len(asset_docs),
                    "financial_doc_count": len(financial_docs),
                    "faiss_present": faiss_index.exists(),
                },
                "artifact_paths": [],
            }
        },
        "agent_reports": {
            "data_agent": {
                "agent_name": "Data Completeness & Regulatory Agent",
                "status": "critical" if blocking else "ok",
                "summary": llm_assessment or "Deterministic audit completed.",
                "findings": findings,
                "recommendations": enrichment_actions,
                "tool_calls_made": 1 if enrichment_actions else 0,
                "data": {
                    "risk_mode": risk_mode,
                    "ets_sensitive": ets_sensitive,
                    "inferred_district": inferred_district,
                    "heuristic_land_plan": heuristic_land_plan,
                },
            }
        },
    }
