"""
Environmental Agent — EIA-style review for land developments (Roadmap 3.3).

Reviews land-use conflicts, protected-area proximity, community-impact
risk, flood risk, soil contamination and drainage / runoff exposure for
the proposed development footprint. The agent's job is to surface the
dossier needed for an Environmental Impact Assessment (EIA) gate review —
not to replace it.

The agent reads:
- master_plan : parcel coordinates, access routing, anchor location
- topological_insights : elevation / terrain profile, void radius (proxy
  for built-density / human-settlement pressure)
- regional intelligence dossier (optional) : known nearby protected areas

It outputs:
- env_risk_flags : list[str]      — categorical flags (see below)
- stakeholder_concerns : list[str] — qualitative community concerns
- env_risk_score : float [0, 1]   — calibrated risk magnitude
- env_verdict : LOW | MODERATE | HIGH | BLOCKING

The deterministic fallback is rule-based and uses geometric / financial
signals from the master plan to triangulate environmental sensitivity
when no LLM is available.

NOTE (faithfulness): the node function name + report key
(`environmental_agent`), the `audits.environmental` key, the `[ENV_*]`
output tags and the {LOW|MODERATE|HIGH|BLOCKING} verdict tokens are kept
as the tribunal-graph + parser contract. The categorical `env_risk_flags`
vocabulary was re-pointed to land-development hazards (soil contamination,
drainage / runoff) and is kept in sync with the narrative synthesizer's
plain-English translations.
"""
from __future__ import annotations

import json
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage

from src.agentic_layer.graph.state import AgenticWorkflowState
from src.agentic_layer.graph.tools.backend_tools import (
    read_master_plan,
    read_topological_insights,
)
from src.agentic_layer.graph.tools.llm_factory import catalog_prompt, get_reasoning_llm
from src.agentic_layer.prompts import doctrine_prefix
from src.config.logger import get_logger

logger = get_logger("EnvironmentalAgent")


ENV_SYSTEM_PROMPT = doctrine_prefix() + """\
You are the Environmental Agent of the Platform LandIntel Cognitive Board. You
perform an EIA-level review of a proposed land development.

HARD CONSTRAINTS (Constitutional rules — these are not suggestions):
1. Every claim about a specific protected area, community concern, or
   land-use conflict MUST be grounded in the provided data. If the data
   is silent, name the *category* of concern only (e.g., "potential
   protected-area proximity") and recommend on-site verification.
2. Output an `env_risk_score` between 0.0 and 1.0:
       0.00–0.20 : low / routine environmental impact
       0.21–0.50 : moderate, mitigable with standard controls
       0.51–0.75 : high, material redesign or buffer zone required
       0.76–1.00 : blocking, EIA likely to reject without major rework
3. Produce categorical `env_risk_flags`. The vocabulary is closed —
   choose from:
       LAND_USE_CONFLICT
       PROTECTED_AREA_PROXIMITY
       COMMUNITY_PROXIMITY
       SOIL_CONTAMINATION_RISK
       DRAINAGE_RUNOFF_RISK
       STEEP_TERRAIN_EROSION
       FLOOD_ZONE_RISK
4. List `stakeholder_concerns` as up to 5 plain-language items the
   community is *likely* to raise — these inform the Community Engagement
   Plan; they are NOT factual claims about specific stakeholders.

OUTPUT FORMAT (mandatory, the parser depends on these tags):
  [ENV_FINDINGS]
  - ... findings, one per line ...
  [ENV_FLAGS]
  - <FLAG_NAME>
  [ENV_STAKEHOLDERS]
  - ... concern ...
  [ENV_RISK]
  env_risk_score: 0.NN
  [ENV_VERDICT]
  one of: LOW | MODERATE | HIGH | BLOCKING
"""


_VALID_FLAGS = {
    "LAND_USE_CONFLICT",
    "PROTECTED_AREA_PROXIMITY",
    "COMMUNITY_PROXIMITY",
    "SOIL_CONTAMINATION_RISK",
    "DRAINAGE_RUNOFF_RISK",
    "STEEP_TERRAIN_EROSION",
    "FLOOD_ZONE_RISK",
}

_VALID_VERDICTS = {"LOW", "MODERATE", "HIGH", "BLOCKING"}


def _deterministic_environmental_review(
    master_plan: dict[str, Any],
    topo_data: dict[str, Any],
) -> dict[str, Any]:
    """Rules-based environmental review used when no LLM is available."""
    findings: list[str] = []
    flags: list[str] = []
    stakeholder_concerns: list[str] = [
        "Drainage and stormwater runoff management across the development footprint.",
        "Increased construction-vehicle traffic on local roads during the build phase.",
        "Visual impact of the new development on the local landscape.",
    ]

    facilities = list(master_plan.get("facilities", []))
    facility_count = len(facilities)
    pipeline_routing = dict(
        master_plan.get("business_case_context", {}).get("pipeline_routing", {})
    )
    pipeline_length_km = float(pipeline_routing.get("pipeline_length_km", 0.0) or 0.0)
    _fin = dict(master_plan.get("financial_projection", {}))
    total_buildable = float(
        _fin.get("total_buildable_area_sqm", 0.0) or 0.0
    )

    findings.append(
        f"Development assembly size: {facility_count} parcel(s), total buildable "
        f"area proxy ≈ {total_buildable:,.0f}."
    )

    score = 0.25  # baseline moderate-low for a greenfield development

    # Soil-condition and drainage / runoff are intrinsic to earthworks-heavy sites.
    flags.append("SOIL_CONTAMINATION_RISK")
    flags.append("DRAINAGE_RUNOFF_RISK")
    findings.append(
        "Soil-condition screening and stormwater / drainage control are intrinsic "
        "to development earthworks and require standard mitigation (Phase-I/II soil "
        "survey, attenuation ponds, SUDS). Flagged for routine EIA scope."
    )

    if pipeline_length_km > 10:
        flags.append("LAND_USE_CONFLICT")
        score = min(1.0, score + 0.12)
        findings.append(
            f"Access corridor length = {pipeline_length_km:.1f} km — long routing "
            "increases the probability of crossing protected land or community "
            "boundaries; needs corridor screening."
        )
        stakeholder_concerns.append(
            "Concerns from landowners along the access corridor."
        )

    # Elevation / terrain via TDA outputs (void radius is a proxy for spread).
    elevation_source = (
        topo_data.get("accelerator", {}).get("elevation_data_source")
        or topo_data.get("elevation_data_source", "synthetic")
    )
    elevation_synthetic = str(elevation_source).lower() in {"synthetic", "unknown"}
    if elevation_synthetic:
        findings.append(
            "Elevation data is synthetic — terrain stability claims must be "
            "independently verified before final EIA submission."
        )

    void_radius_m = float(topo_data.get("topological_void_radius_m", 0.0) or 0.0)
    if void_radius_m > 0 and void_radius_m < 1500:
        flags.append("COMMUNITY_PROXIMITY")
        score = min(1.0, score + 0.10)
        findings.append(
            f"Compact void radius ({void_radius_m:.0f} m) suggests dense "
            "spatial layout — community-proximity buffers should be verified."
        )
        stakeholder_concerns.append(
            "Residents within the immediate buffer zone may oppose siting."
        )

    if facility_count >= 6:
        score = min(1.0, score + 0.05)
        findings.append(
            "Multi-parcel assembly increases cumulative environmental footprint — "
            "an aggregate EIA may be required by the regulator."
        )

    if score >= 0.75:
        verdict = "BLOCKING"
        status = "critical"
    elif score >= 0.5:
        verdict = "HIGH"
        status = "warning"
    elif score >= 0.20:
        verdict = "MODERATE"
        status = "ok"
    else:
        verdict = "LOW"
        status = "ok"

    return {
        "status": status,
        "summary": "Deterministic environmental review completed.",
        "findings": findings,
        "env_risk_flags": flags,
        "stakeholder_concerns": stakeholder_concerns[:5],
        "env_risk_score": round(score, 3),
        "env_verdict": verdict,
        "analysis_mode": "deterministic_v1",
    }


def _parse_llm_environmental_output(content: str) -> dict[str, Any]:
    """Parse the labelled-section output produced by the environmental LLM."""
    sections: dict[str, list[str]] = {}
    current_key: str | None = None
    for line in content.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        if stripped.upper().startswith("[ENV_"):
            current_key = stripped.strip("[]").upper()
            sections[current_key] = []
            continue
        if current_key is not None:
            sections[current_key].append(stripped)

    findings = [f.lstrip("-• ").strip() for f in sections.get("ENV_FINDINGS", []) if f.strip()]

    flags = []
    for line in sections.get("ENV_FLAGS", []):
        flag = line.lstrip("-• ").strip().upper()
        if flag in _VALID_FLAGS:
            flags.append(flag)

    stakeholder_concerns = [
        line.lstrip("-• ").strip() for line in sections.get("ENV_STAKEHOLDERS", []) if line.strip()
    ][:5]

    score = 0.4
    for line in sections.get("ENV_RISK", []):
        if "env_risk_score" in line.lower():
            try:
                score = float(line.split(":", 1)[1].strip())
            except (ValueError, IndexError):
                pass

    verdict = "MODERATE"
    for line in sections.get("ENV_VERDICT", []):
        upper = line.upper()
        for candidate in _VALID_VERDICTS:
            if candidate in upper:
                verdict = candidate
                break

    return {
        "findings": findings,
        "env_risk_flags": flags,
        "stakeholder_concerns": stakeholder_concerns,
        "env_risk_score": max(0.0, min(1.0, float(score))),
        "env_verdict": verdict,
    }


def environmental_agent(state: AgenticWorkflowState) -> dict[str, Any]:
    """Environmental Agent node (roadmap 3.3)."""
    master_plan = read_master_plan.invoke({})
    topo_data = read_topological_insights.invoke({})

    if "error" in master_plan:
        error_msg = master_plan["error"]
        return {
            "agent_reports": {
                "environmental_agent": {
                    "agent_name": "Environmental Agent",
                    "status": "skipped",
                    "summary": f"Cannot analyze: {error_msg}",
                    "findings": [str(error_msg)],
                    "recommendations": [],
                    "tool_calls_made": 2,
                    "data": {},
                }
            },
            "warnings": [f"Environmental agent skipped: {error_msg}"],
        }

    if "error" in topo_data:
        # Topology insights are optional for env review.
        topo_data = {}

    llm = get_reasoning_llm()
    analysis_mode = "llm"
    review: dict[str, Any]

    if llm is None:
        review = _deterministic_environmental_review(master_plan, topo_data)
        analysis_mode = review.get("analysis_mode", "deterministic_v1")
    else:
        try:
            context = {
                "scenario_city": str(state.get("scenario_city") or "unknown"),
                "scenario_country": str(state.get("scenario_country") or "unknown"),
                "parcel_count": len(master_plan.get("facilities", [])),
                "access_corridor_length_km": float(
                    master_plan.get("business_case_context", {})
                    .get("pipeline_routing", {})
                    .get("pipeline_length_km", 0.0) or 0.0
                ),
                # total buildable area (canonical land scheme-size key)
                "total_buildable_area_sqm": float(
                    master_plan.get("financial_projection", {}).get(
                        "total_buildable_area_sqm", 0.0
                    ) or 0.0
                ),
                "void_radius_m": float(topo_data.get("topological_void_radius_m", 0.0) or 0.0),
                "elevation_data_source": topo_data.get("elevation_data_source", "unknown"),
            }
            user_msg = (
                f"Environmental review for the following scenario:\n"
                f"```json\n{json.dumps(context, indent=2, default=str)}\n```\n\n"
                "Apply the four hard constraints and emit the five labelled sections."
            )
            response = llm.invoke([
                SystemMessage(content=[{
                    "type": "text",
                    "text": catalog_prompt("environmental", ENV_SYSTEM_PROMPT),
                    "cache_control": {"type": "ephemeral"},
                }]),
                HumanMessage(content=user_msg),
            ])
            parsed = _parse_llm_environmental_output(str(response.content))
            verdict = parsed["env_verdict"]
            status = (
                "critical" if verdict == "BLOCKING"
                else "warning" if verdict == "HIGH"
                else "ok"
            )
            review = {
                "status": status,
                "summary": str(response.content),
                "findings": parsed["findings"],
                "env_risk_flags": parsed["env_risk_flags"],
                "stakeholder_concerns": parsed["stakeholder_concerns"],
                "env_risk_score": parsed["env_risk_score"],
                "env_verdict": verdict,
                "analysis_mode": "llm",
            }
        except Exception as exc:
            logger.warning("Environmental Agent LLM failed: %s. Using deterministic.", exc)
            review = _deterministic_environmental_review(master_plan, topo_data)
            analysis_mode = "deterministic_v1"

    return {
        "agent_reports": {
            "environmental_agent": {
                "agent_name": "Environmental Agent",
                "status": review["status"],
                "summary": review["summary"],
                "findings": review["findings"],
                "recommendations": [
                    f"Stakeholder concern: {c}" for c in review.get("stakeholder_concerns", [])
                ],
                "tool_calls_made": 2,
                "analysis_mode": analysis_mode,
                "data": {
                    "env_risk_flags": review.get("env_risk_flags", []),
                    "stakeholder_concerns": review.get("stakeholder_concerns", []),
                    "env_risk_score": review.get("env_risk_score", 0.5),
                    "env_verdict": review.get("env_verdict", "MODERATE"),
                },
            }
        },
        "audits": {
            "environmental": {
                "status": review["status"],
                "summary": "Environmental Impact pre-assessment completed.",
                "findings": review["findings"],
                "metrics": {
                    "env_risk_score": review.get("env_risk_score", 0.5),
                    "env_flag_count": len(review.get("env_risk_flags", [])),
                    "env_verdict": review.get("env_verdict", "MODERATE"),
                },
                "artifact_paths": [],
            }
        },
    }
