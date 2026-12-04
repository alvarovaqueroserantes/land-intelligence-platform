"""
Regulatory Agent — Planning, Zoning & Land-Use Approval Risk (Roadmap 3.3).

Reviews local planning law, zoning / land-use designations, development
permits and approval frameworks for the target jurisdiction. Surfaces the
dossier needed to dimension a regulatory_risk_score and an explicit list
of approvals the development must secure before commitment.

Design choices:
- The agent is *evidence-grounded*: every claim cites a key from the
  master plan or the regional intelligence dossier. When LLM is
  unavailable, a deterministic rules-based fallback runs from the country
  metadata embedded in the business case context. Falsifying claims
  about planning authorities that are not present in the dossier is
  explicitly forbidden by the system prompt (Constitutional-AI style hard rule).
- The agent never produces a HALT on its own. It produces structured
  findings + a `regulatory_risk_score ∈ [0, 1]` that the tribunal /
  narrative agent can incorporate.

NOTE (faithfulness): the node function name + report key
(`regulatory_agent`), the `audits.regulatory` key, the `[REG_*]` output
tags and the {ROUTINE|STANDARD|FRICTIONFUL|BLOCKING} verdict tokens are
kept as the tribunal-graph + parser contract; only the domain prose was
reframed to land/real-estate planning approvals.
"""
from __future__ import annotations

import json
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage

from src.agentic_layer.graph.state import AgenticWorkflowState
from src.agentic_layer.graph.tools.backend_tools import (
    read_business_projection,
    read_master_plan,
)
from src.agentic_layer.graph.tools.llm_factory import catalog_prompt, get_reasoning_llm
from src.agentic_layer.prompts import doctrine_prefix
from src.config.logger import get_logger

logger = get_logger("RegulatoryAgent")


REGULATORY_SYSTEM_PROMPT = doctrine_prefix() + """\
You are the Regulatory Agent of the Platform LandIntel Cognitive Board.
You are an expert in planning law, zoning / land-use designations,
development-permit and building-approval frameworks, and land-use-change
(rezoning) procedures across the EU, ASEAN, and emerging markets.

HARD CONSTRAINTS (Constitutional rules — these are not suggestions):
1. Every claim about a specific regulation, permit, or zoning designation
   MUST be grounded in either: (a) data in the master_plan, (b) data in the
   business_projection, or (c) the regional_intelligence_context. If the
   data is silent, state "regulatory data unavailable" — DO NOT fabricate.
2. Never name a specific government agency or law unless it is present in
   the provided data.
3. Output a structured `regulatory_risk_score` between 0.0 (no risk) and
   1.0 (project-blocking risk). Use the calibration band:
       0.00–0.20 : routine compliance, no material risk
       0.21–0.45 : standard permits, moderate timeline risk
       0.46–0.70 : material permitting friction, schedule + cost risk
       0.71–1.00 : project-blocking — permits unobtainable or political
4. Produce a `permit_requirements` list — each entry names the approval
   type (planning permission, zoning change, building permit, etc.) and the
   typical issuing authority *category* (e.g., "municipal planning authority"
   — generic) when the specific authority is not in the data.

OUTPUT FORMAT (mandatory):
  [REG_FINDINGS]
  - ... bullet list of findings ...
  [REG_PERMITS]
  - <approval name> : <issuing authority category>
  [REG_RISK]
  regulatory_risk_score: 0.NN
  [REG_VERDICT]
  one of: ROUTINE | STANDARD | FRICTIONFUL | BLOCKING
"""


_RISK_BAND_BY_VERDICT = {
    "ROUTINE": (0.0, 0.20),
    "STANDARD": (0.21, 0.45),
    "FRICTIONFUL": (0.46, 0.70),
    "BLOCKING": (0.71, 1.0),
}


def _deterministic_regulatory_review(
    business_projection: dict[str, Any],
    master_plan: dict[str, Any],
) -> dict[str, Any]:
    """Fallback rules-based review when no LLM is available.

    Uses the marketability_band (proxy for ESG / green-premium regulatory
    sensitivity) and a small built-in approval checklist that applies to
    every land-development project regardless of jurisdiction.
    """
    summary = dict(business_projection.get("summary", {}))
    band = str(summary.get("marketability_band", "unknown")).lower()
    facility_count = len(master_plan.get("facilities", []))

    findings: list[str] = []
    permits: list[dict[str, str]] = [
        {"permit": "Outline / detailed planning permission",
         "authority": "municipal planning authority"},
        {"permit": "Zoning / land-use designation confirmation",
         "authority": "national / regional land-use regulator"},
        {"permit": "Building permit / construction approval",
         "authority": "local building-control authority"},
        {"permit": "Land-use-change (rezoning) approval for the development footprint",
         "authority": "municipal planning authority"},
    ]

    risk_score = 0.30  # standard baseline for a greenfield development
    verdict = "STANDARD"

    if band in {"premium_negative", "low_carbon"}:
        findings.append(
            f"Marketability band '{band}' implies the development monetises an "
            "ESG / green-premium positioning — regulator stability of the "
            "green-incentive framework is load-bearing for the bull case."
        )
        permits.append({"permit": "Green-building / sustainability certification",
                        "authority": "national / voluntary green-building registry"})
        risk_score = 0.42
        verdict = "STANDARD"
    elif band == "high_carbon":
        findings.append(
            "Marketability band 'high_carbon' — development is vulnerable to "
            "tightening of sustainability / land-use thresholds; approval "
            "renewals carry escalation risk."
        )
        risk_score = 0.55
        verdict = "FRICTIONFUL"
    else:
        findings.append("Marketability band unknown — defaulting to standard greenfield approval risk.")

    if facility_count >= 6:
        findings.append(
            f"Parcel count = {facility_count} → multi-parcel coordination of "
            "planning approvals and land-assembly agreements adds schedule risk."
        )
        risk_score = min(1.0, risk_score + 0.08)

    return {
        "status": "ok" if verdict in {"ROUTINE", "STANDARD"} else "warning",
        "summary": "Deterministic regulatory review completed.",
        "findings": findings,
        "permit_requirements": permits,
        "regulatory_risk_score": round(risk_score, 3),
        "regulatory_verdict": verdict,
        "analysis_mode": "deterministic_v1",
    }


def _parse_llm_regulatory_output(content: str) -> dict[str, Any]:
    """Parse the structured tags from the regulatory LLM output."""
    sections: dict[str, list[str]] = {}
    current_key: str | None = None
    for line in content.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        if stripped.upper().startswith("[REG_"):
            current_key = stripped.strip("[]").upper()
            sections[current_key] = []
            continue
        if current_key is not None:
            sections[current_key].append(stripped)

    findings = sections.get("REG_FINDINGS", [])

    permits: list[dict[str, str]] = []
    for line in sections.get("REG_PERMITS", []):
        clean = line.lstrip("-• ").strip()
        if ":" in clean:
            name, authority = clean.split(":", 1)
            permits.append({"permit": name.strip(), "authority": authority.strip()})
        elif clean:
            permits.append({"permit": clean, "authority": "unspecified"})

    risk_score = 0.5
    for line in sections.get("REG_RISK", []):
        if "regulatory_risk_score" in line.lower():
            try:
                risk_score = float(line.split(":", 1)[1].strip())
            except (ValueError, IndexError):
                pass

    verdict = "STANDARD"
    for line in sections.get("REG_VERDICT", []):
        upper = line.upper()
        for candidate in _RISK_BAND_BY_VERDICT:
            if candidate in upper:
                verdict = candidate
                break

    return {
        "findings": [f.lstrip("-• ").strip() for f in findings if f.strip()],
        "permit_requirements": permits,
        "regulatory_risk_score": max(0.0, min(1.0, float(risk_score))),
        "regulatory_verdict": verdict,
    }


def regulatory_agent(state: AgenticWorkflowState) -> dict[str, Any]:
    """Regulatory Agent node (roadmap 3.3).

    Produces an `agent_reports.regulatory_agent` entry with planning /
    zoning approval requirements, regulatory_risk_score and verdict. Does
    NOT block the workflow — the tribunal/narrative agent decides how to
    weight it.
    """
    master_plan = read_master_plan.invoke({})
    business_projection = read_business_projection.invoke({})

    if "error" in master_plan or "error" in business_projection:
        error_msg = master_plan.get("error") or business_projection.get("error")
        return {
            "agent_reports": {
                "regulatory_agent": {
                    "agent_name": "Regulatory Agent",
                    "status": "skipped",
                    "summary": f"Cannot analyze: {error_msg}",
                    "findings": [str(error_msg)],
                    "recommendations": [],
                    "tool_calls_made": 2,
                    "data": {},
                }
            },
            "warnings": [f"Regulatory agent skipped: {error_msg}"],
        }

    llm = get_reasoning_llm()
    analysis_mode = "llm"
    review: dict[str, Any]

    if llm is None:
        review = _deterministic_regulatory_review(business_projection, master_plan)
        analysis_mode = review.get("analysis_mode", "deterministic_v1")
    else:
        try:
            scenario_city = str(state.get("scenario_city") or "unknown")
            scenario_country = str(state.get("scenario_country") or "unknown")
            facility_count = len(master_plan.get("facilities", []))
            summary = dict(business_projection.get("summary", {}))

            context = {
                "scenario_city": scenario_city,
                "scenario_country": scenario_country,
                "facility_count": facility_count,
                "marketability_band": summary.get("marketability_band", "unknown"),
                "projected_revenue_eur": float(
                    master_plan.get("financial_projection", {}).get("projected_revenue_eur", 0.0) or 0.0
                ),
            }
            user_msg = (
                f"Regulatory review for the following scenario:\n"
                f"```json\n{json.dumps(context, indent=2, default=str)}\n```\n\n"
                "Apply the four hard constraints and output the four labelled sections."
            )
            response = llm.invoke([
                SystemMessage(content=[{
                    "type": "text",
                    "text": catalog_prompt("regulatory", REGULATORY_SYSTEM_PROMPT),
                    "cache_control": {"type": "ephemeral"},
                }]),
                HumanMessage(content=user_msg),
            ])
            parsed = _parse_llm_regulatory_output(str(response.content))
            verdict = parsed["regulatory_verdict"]
            status = "ok" if verdict in {"ROUTINE", "STANDARD"} else (
                "warning" if verdict == "FRICTIONFUL" else "critical"
            )
            review = {
                "status": status,
                "summary": str(response.content),
                "findings": parsed["findings"],
                "permit_requirements": parsed["permit_requirements"],
                "regulatory_risk_score": parsed["regulatory_risk_score"],
                "regulatory_verdict": verdict,
                "analysis_mode": "llm",
            }
        except Exception as exc:
            logger.warning("Regulatory Agent LLM failed: %s. Using deterministic.", exc)
            review = _deterministic_regulatory_review(business_projection, master_plan)
            analysis_mode = "deterministic_v1"

    recommendations = [
        f"Secure permit: {p['permit']} ({p['authority']})"
        for p in review.get("permit_requirements", [])
    ]

    return {
        "agent_reports": {
            "regulatory_agent": {
                "agent_name": "Regulatory Agent",
                "status": review["status"],
                "summary": review["summary"],
                "findings": review["findings"],
                "recommendations": recommendations,
                "tool_calls_made": 2,
                "analysis_mode": analysis_mode,
                "data": {
                    "permit_requirements": review.get("permit_requirements", []),
                    "regulatory_risk_score": review.get("regulatory_risk_score", 0.5),
                    "regulatory_verdict": review.get("regulatory_verdict", "STANDARD"),
                },
            }
        },
        "audits": {
            "regulatory": {
                "status": review["status"],
                "summary": "Regulatory & permit review completed.",
                "findings": review["findings"],
                "metrics": {
                    "regulatory_risk_score": review.get("regulatory_risk_score", 0.5),
                    "permit_count": len(review.get("permit_requirements", [])),
                    "regulatory_verdict": review.get("regulatory_verdict", "STANDARD"),
                },
                "artifact_paths": [],
            }
        },
    }
