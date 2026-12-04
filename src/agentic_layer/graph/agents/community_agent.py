"""
Community Agent — Social-Licence Assessment (Roadmap 3.3).

Reviews community-impact risk and stakeholder-engagement requirements for
the proposed land development. Sister to the Environmental Agent (which
scopes the *physical* impact assessment) — this agent scopes the *social*
assessment: who has standing to object, who must be consulted, and what
engagement levers are required to secure a durable social licence to
operate (traffic, displacement, amenity, right-of-way).

The agent reads:
- master_plan : parcel coordinates, access routing, assembly size
- business_projection : development scale (buildable area, revenue)
- topological_insights : void radius (proxy for spatial density)
- regional intelligence dossier (optional) : known community / NGO references

It outputs:
- social_risk_score : float [0, 1]              — calibrated risk magnitude
- community_groups_identified : list[str]        — closed-vocabulary stakeholder categories
- engagement_requirements : list[str]            — concrete actions for the Community Engagement Plan
- social_verdict : LOW | MODERATE | HIGH | BLOCKING

Hard constraints (Constitutional rules) match the pattern established
by [[project-tribunal-constitutional-critic]] and the sister specialists:
1. Every claim about a *specific* community / NGO / leader MUST be
   grounded in the regional intelligence dossier. If the data is silent,
   name the *category* of stakeholder only.
2. Output `social_risk_score` calibrated to the documented band.
3. `community_groups_identified` uses the closed vocabulary below;
   unknown labels are silently dropped by the parser.
4. `engagement_requirements` are concrete, action-oriented strings
   (each begins with a verb).

NOTE (faithfulness): the node function name + report key
(`community_agent`), the `audits.community` key, the `[COM_*]` output
tags, the closed `community_groups_identified` vocabulary and the
{LOW|MODERATE|HIGH|BLOCKING} verdict tokens are kept as the tribunal-graph
+ parser contract; only the domain prose was reframed to land development.
"""
from __future__ import annotations

import json
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage

from src.agentic_layer.graph.state import AgenticWorkflowState
from src.agentic_layer.graph.tools.backend_tools import (
    read_business_projection,
    read_master_plan,
    read_topological_insights,
)
from src.agentic_layer.graph.tools.llm_factory import catalog_prompt, get_reasoning_llm
from src.agentic_layer.prompts import doctrine_prefix
from src.config.logger import get_logger

logger = get_logger("CommunityAgent")


COMMUNITY_SYSTEM_PROMPT = doctrine_prefix() + """\
You are the Community Agent of the Platform LandIntel Cognitive Board. You assess
the social-licence-to-operate (SLO) risk for a proposed land development,
and you scope the Community Engagement Plan that the project team must
execute to secure that licence.

You are NOT the Environmental Agent — physical / EIA matters belong there.
Your remit is human: who has standing to object, who must be consulted,
and which engagement levers a project team must pull.

HARD CONSTRAINTS (Constitutional rules — these are not suggestions):
1. Every claim about a SPECIFIC community, NGO, or community leader MUST
   be grounded in the provided regional_intelligence_context. If the
   data is silent, name only the CATEGORY of stakeholder (e.g.,
   "adjacent residents", "local government", "smallholder farmers") and
   recommend field engagement to identify named actors.
2. Output a `social_risk_score` between 0.0 and 1.0:
       0.00–0.20 : low — routine engagement, broad community support likely
       0.21–0.50 : moderate — standard engagement plan, manageable concerns
       0.51–0.75 : high — material opposition risk, full SLO programme required
       0.76–1.00 : blocking — siting likely unviable without redesign
3. `community_groups_identified` uses ONLY the closed vocabulary:
       ADJACENT_RESIDENTS
       LOCAL_GOVERNMENT
       INDIGENOUS_GROUPS
       SMALLHOLDER_FARMERS
       NGO_ENVIRONMENTAL
       RELIGIOUS_COMMUNITIES
       LABOUR_UNIONS
       TRADITIONAL_LEADERS
4. `engagement_requirements` are concrete actions. Each begins with a
   verb ("Convene…", "Host…", "Translate…", "Compensate…"). No vague
   "engage with stakeholders" — name the action, the audience, and the
   cadence (one-off / monthly / quarterly).

OUTPUT FORMAT (mandatory — the parser depends on these tags):
  [COM_FINDINGS]
  - ... findings, one per line ...
  [COM_GROUPS]
  - <GROUP_NAME>
  [COM_ENGAGEMENT]
  - ... action ...
  [COM_RISK]
  social_risk_score: 0.NN
  [COM_VERDICT]
  one of: LOW | MODERATE | HIGH | BLOCKING
"""


_VALID_GROUPS: frozenset[str] = frozenset(
    {
        "ADJACENT_RESIDENTS",
        "LOCAL_GOVERNMENT",
        "INDIGENOUS_GROUPS",
        "SMALLHOLDER_FARMERS",
        "NGO_ENVIRONMENTAL",
        "RELIGIOUS_COMMUNITIES",
        "LABOUR_UNIONS",
        "TRADITIONAL_LEADERS",
    }
)

_VALID_VERDICTS: frozenset[str] = frozenset({"LOW", "MODERATE", "HIGH", "BLOCKING"})


def _deterministic_community_review(
    master_plan: dict[str, Any],
    business_projection: dict[str, Any],
    topo_data: dict[str, Any],
) -> dict[str, Any]:
    """Rules-based fallback when no LLM is available.

    Calibration is conservative: defaults to MODERATE because every
    development of meaningful scale has *some* social-licence surface even
    in a friendly jurisdiction.
    """
    findings: list[str] = []
    groups: list[str] = ["ADJACENT_RESIDENTS", "LOCAL_GOVERNMENT"]
    engagement: list[str] = [
        "Convene a public information session before site clearance with adjacent residents.",
        "Brief the local government planning office on traffic, drainage, and construction-phase management.",
        "Establish a grievance redress channel (hotline + on-site coordinator) for the construction phase.",
    ]

    facilities = list(master_plan.get("facilities", []))
    facility_count = len(facilities)
    pipeline_length_km = float(
        master_plan.get("business_case_context", {})
        .get("pipeline_routing", {})
        .get("pipeline_length_km", 0.0) or 0.0
    )
    _fin = dict(master_plan.get("financial_projection", {}))
    total_buildable = float(
        _fin.get("total_buildable_area_sqm", 0.0) or 0.0
    )
    void_radius_m = float(topo_data.get("topological_void_radius_m", 0.0) or 0.0)

    findings.append(
        f"Development assembly size: {facility_count} parcel(s), access corridor "
        f"≈ {pipeline_length_km:.1f} km, buildable-area proxy ≈ {total_buildable:,.0f}."
    )

    score = 0.30  # MODERATE baseline

    if pipeline_length_km > 10:
        score = min(1.0, score + 0.15)
        groups.append("SMALLHOLDER_FARMERS")
        engagement.append(
            "Map and individually consult all landowners along the >10km access corridor "
            "before right-of-way negotiations start."
        )
        findings.append(
            f"Access corridor length = {pipeline_length_km:.1f} km — extended corridor multiplies the "
            "landowner consultation surface; smallholder farmers and right-of-way disputes are likely."
        )

    if void_radius_m > 0 and void_radius_m < 1500:
        score = min(1.0, score + 0.10)
        findings.append(
            f"Compact void radius ({void_radius_m:.0f} m) suggests dense spatial layout — "
            "adjacent-resident engagement will dominate the social-licence programme."
        )
        engagement.append(
            "Host quarterly community-liaison meetings within 1km buffer for the first 24 months of operation."
        )

    if total_buildable >= 150_000.0:
        score = min(1.0, score + 0.10)
        groups.append("NGO_ENVIRONMENTAL")
        engagement.append(
            "Publish an open dossier with environmental NGO partners covering "
            "green-cover / ESG claims, drainage monitoring, and construction-impact controls."
        )
        findings.append(
            f"Large-scale development (buildable-area proxy {total_buildable:,.0f}) will attract organised "
            "environmental NGO scrutiny — proactive disclosure reduces escalation risk."
        )

    if facility_count >= 6:
        score = min(1.0, score + 0.05)
        engagement.append(
            "Coordinate consultation calendars across all parcels so residents see "
            "a single, consistent project narrative rather than fragmented outreach."
        )
        findings.append(
            "Multi-parcel assembly: aligned cross-parcel engagement avoids the appearance "
            "of divide-and-conquer tactics, which is a common SLO failure mode."
        )

    # Deduplicate groups preserving order
    seen: set[str] = set()
    groups_dedup: list[str] = []
    for g in groups:
        if g in seen:
            continue
        seen.add(g)
        groups_dedup.append(g)

    if score >= 0.75:
        verdict = "BLOCKING"
        status = "critical"
    elif score >= 0.50:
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
        "summary": "Deterministic social-licence review completed.",
        "findings": findings,
        "community_groups_identified": groups_dedup,
        "engagement_requirements": engagement,
        "social_risk_score": round(score, 3),
        "social_verdict": verdict,
        "analysis_mode": "deterministic_v1",
    }


def _parse_llm_community_output(content: str) -> dict[str, Any]:
    """Parse the labelled-section output produced by the community LLM."""
    sections: dict[str, list[str]] = {}
    current_key: str | None = None
    for line in content.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        if stripped.upper().startswith("[COM_"):
            current_key = stripped.strip("[]").upper()
            sections[current_key] = []
            continue
        if current_key is not None:
            sections[current_key].append(stripped)

    findings = [
        f.lstrip("-• ").strip() for f in sections.get("COM_FINDINGS", []) if f.strip()
    ]

    groups: list[str] = []
    for line in sections.get("COM_GROUPS", []):
        token = line.lstrip("-• ").strip().upper()
        if token in _VALID_GROUPS:
            groups.append(token)

    engagement = [
        e.lstrip("-• ").strip() for e in sections.get("COM_ENGAGEMENT", []) if e.strip()
    ]

    score = 0.40
    for line in sections.get("COM_RISK", []):
        if "social_risk_score" in line.lower():
            try:
                score = float(line.split(":", 1)[1].strip())
            except (ValueError, IndexError):
                pass

    verdict = "MODERATE"
    for line in sections.get("COM_VERDICT", []):
        upper = line.upper()
        for candidate in _VALID_VERDICTS:
            if candidate in upper:
                verdict = candidate
                break

    return {
        "findings": findings,
        "community_groups_identified": groups,
        "engagement_requirements": engagement,
        "social_risk_score": max(0.0, min(1.0, float(score))),
        "social_verdict": verdict,
    }


def community_agent(state: AgenticWorkflowState) -> dict[str, Any]:
    """Community Agent node (roadmap 3.3)."""
    master_plan = read_master_plan.invoke({})
    business_projection = read_business_projection.invoke({})
    topo_data = read_topological_insights.invoke({})

    if "error" in master_plan:
        error_msg = master_plan["error"]
        return {
            "agent_reports": {
                "community_agent": {
                    "agent_name": "Community Agent",
                    "status": "skipped",
                    "summary": f"Cannot analyze: {error_msg}",
                    "findings": [str(error_msg)],
                    "recommendations": [],
                    "tool_calls_made": 3,
                    "data": {},
                }
            },
            "warnings": [f"Community agent skipped: {error_msg}"],
        }

    if "error" in topo_data:
        topo_data = {}
    if "error" in business_projection:
        business_projection = {}

    llm = get_reasoning_llm()
    analysis_mode = "llm"
    review: dict[str, Any]

    if llm is None:
        review = _deterministic_community_review(master_plan, business_projection, topo_data)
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
                "marketability_band": str(
                    business_projection.get("summary", {}).get("marketability_band", "unknown")
                ),
            }
            user_msg = (
                f"Community / social-licence review for the following scenario:\n"
                f"```json\n{json.dumps(context, indent=2, default=str)}\n```\n\n"
                "Apply the four hard constraints and emit the five labelled sections."
            )
            response = llm.invoke([
                SystemMessage(content=[{
                    "type": "text",
                    "text": catalog_prompt("community", COMMUNITY_SYSTEM_PROMPT),
                    "cache_control": {"type": "ephemeral"},
                }]),
                HumanMessage(content=user_msg),
            ])
            parsed = _parse_llm_community_output(str(response.content))
            verdict = parsed["social_verdict"]
            status = (
                "critical" if verdict == "BLOCKING"
                else "warning" if verdict == "HIGH"
                else "ok"
            )
            review = {
                "status": status,
                "summary": str(response.content),
                "findings": parsed["findings"],
                "community_groups_identified": parsed["community_groups_identified"],
                "engagement_requirements": parsed["engagement_requirements"],
                "social_risk_score": parsed["social_risk_score"],
                "social_verdict": verdict,
                "analysis_mode": "llm",
            }
        except Exception as exc:
            logger.warning("Community Agent LLM failed: %s. Using deterministic.", exc)
            review = _deterministic_community_review(master_plan, business_projection, topo_data)
            analysis_mode = "deterministic_v1"

    return {
        "agent_reports": {
            "community_agent": {
                "agent_name": "Community Agent",
                "status": review["status"],
                "summary": review["summary"],
                "findings": review["findings"],
                "recommendations": list(review.get("engagement_requirements", [])),
                "tool_calls_made": 3,
                "analysis_mode": analysis_mode,
                "data": {
                    "community_groups_identified": review.get("community_groups_identified", []),
                    "engagement_requirements": review.get("engagement_requirements", []),
                    "social_risk_score": review.get("social_risk_score", 0.5),
                    "social_verdict": review.get("social_verdict", "MODERATE"),
                },
            }
        },
        "audits": {
            "community": {
                "status": review["status"],
                "summary": "Social-licence / community-impact review completed.",
                "findings": review["findings"],
                "metrics": {
                    "social_risk_score": review.get("social_risk_score", 0.5),
                    "community_group_count": len(review.get("community_groups_identified", [])),
                    "engagement_action_count": len(review.get("engagement_requirements", [])),
                    "social_verdict": review.get("social_verdict", "MODERATE"),
                },
                "artifact_paths": [],
            }
        },
    }
