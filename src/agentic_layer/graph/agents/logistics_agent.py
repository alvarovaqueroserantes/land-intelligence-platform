"""
Site Access & Topology Agent (the land logistics agent).

Author: Lead AI Solutions Architect
Description:
    Analyzes the topological output (TDA cocycles, void geometry) and
    site-access routing results. Uses LLM reasoning augmented with
    backend tool calls to assess site-access and construction-logistics
    quality (road connectivity, distance to motorway, servicing corridors).

    Can invoke calculate_pipeline_route to test alternative access/gateway
    nodes and read_topological_insights for void analysis.

NOTE (faithfulness): the node function name + report key
(`logistics_agent`), the `audits.topology` key, and the underlying
routing-tool contract (`calculate_pipeline_route`, `read_master_plan`,
`read_topological_insights`) are kept as the tribunal-graph + tool wiring.
The routing tool's "pipeline" scalars are re-interpreted here as the
land's access-corridor / servicing-route geometry (e.g. road link from the
parcel to the nearest arterial / motorway interchange) and never emit
legacy-domain language.

Business Impact:
    Catches access anomalies (parcel in a flood zone, unreachable access
    point, collapsed catchment) before the investment memo is written.
    Proposes alternative parameters for re-execution if needed.
"""
from __future__ import annotations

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

logger = get_logger("LogisticsAgent")

LOGISTICS_SYSTEM_PROMPT = doctrine_prefix() + """\
You are the Site Access & Topology Agent of the Platform LandIntel Cognitive Board.
You are an expert in Topological Data Analysis (TDA) and site-access / construction
logistics for land development (road connectivity, distance to motorway, servicing
corridors).

You have access to the results of a Persistent Homology analysis (Vietoris-Rips filtration)
and the site selection master plan. Your job is to:

1. ASSESS the quality of the topological anchor selection:
   - Was it selected from a valid H1 persistent cocycle? (best case)
   - Or was it a medoid fallback? (degraded quality, needs explanation)

2. EVALUATE the site-access configuration:
   - Parcel-to-access-point distance and servicing-corridor feasibility
   - Topological void radius (development-catchment ring geometry)
   - Distance semantics (should be access_friction)

3. IDENTIFY risks:
   - Is the parcel too far from arterial roads / motorway interchanges?
   - Is the access / servicing CAPEX excessive relative to the development scale?
   - Are there unreachable parcels in the assembly?

4. RECOMMEND actions:
   - If the topology collapsed, suggest parameter adjustments
   - If access routing failed, suggest alternative access points

Be concise. Use specific numbers from the data. Flag critical issues with [CRITICAL].
"""


def _deterministic_logistics_review(
    topo_data: dict[str, Any],
    master_plan: dict[str, Any],
) -> dict[str, Any]:
    """Fallback deterministic review when no LLM is available."""
    selection_mode = str(
        topo_data.get("accelerator", {}).get("topology_selection_mode", "unknown")
    )
    anchor_node = str(topo_data.get("recommended_anchor_node_id", ""))
    void_radius = float(topo_data.get("topological_void_radius_m", 0.0) or 0.0)

    pipeline_routing = dict(
        master_plan.get("business_case_context", {}).get("pipeline_routing", {})
    )
    pipeline_capex = float(pipeline_routing.get("pipeline_capex_eur", 0.0) or 0.0)
    pipeline_length = float(pipeline_routing.get("pipeline_length_km", 0.0) or 0.0)

    findings = [
        f"Topology selection mode: {selection_mode}.",
        f"Anchor node: {anchor_node}.",
        f"Topological void radius: {void_radius:.0f} m.",
    ]
    status = "ok"

    if selection_mode != "persistent_h1":
        findings.append("[WARNING] Anchor NOT from valid H1 cocycle. Review fallback behavior.")
        status = "warning"

    if pipeline_routing.get("has_pipeline"):
        findings.append(
            f"Access / servicing corridor: {pipeline_length:.1f} km, CAPEX €{pipeline_capex:,.0f}."
        )
        if pipeline_capex > 5_000_000:
            findings.append("[WARNING] Access / servicing CAPEX exceeds €5M. Review cost-benefit.")
            status = "warning"
    else:
        findings.append("[WARNING] No routable access corridor to the arterial / motorway network.")
        failure = pipeline_routing.get("failure_reason", "unknown")
        findings.append(f"Access routing failure reason: {failure}.")
        status = "warning"

    return {
        "status": status,
        "summary": "Deterministic logistics review completed.",
        "findings": findings,
        "recommendations": [],
    }


def logistics_agent(state: AgenticWorkflowState) -> dict[str, Any]:
    """
    Site Access & Topology Agent node.

    (Node function name + report key `logistics_agent` kept for graph wiring.)

    Reads topological insights and master plan, then uses LLM reasoning
    to assess site-access / construction-logistics quality.
    """
    # ── 1. Load artifacts via tools ──────────────────────────────────────
    topo_data = read_topological_insights.invoke({})
    master_plan_data = read_master_plan.invoke({})

    if "error" in topo_data or "error" in master_plan_data:
        error_msg = topo_data.get("error") or master_plan_data.get("error")
        return {
            "agent_reports": {
                "logistics_agent": {
                    "agent_name": "Site Access & Topology Agent",
                    "status": "skipped",
                    "summary": f"Cannot analyze: {error_msg}",
                    "findings": [str(error_msg)],
                    "recommendations": [],
                    "tool_calls_made": 2,
                    "data": {},
                }
            },
            "warnings": [f"Logistics agent skipped: {error_msg}"],
        }

    # ── 2. Run analysis ──────────────────────────────────────────────────
    llm = get_reasoning_llm()

    if llm is None:
        review = _deterministic_logistics_review(topo_data, master_plan_data)
    else:
        # LLM-powered analysis
        try:
            import json

            # Extract relevant sections to avoid token waste
            plan_summary = {
                "financial_projection": master_plan_data.get("financial_projection", {}),
                "business_case_context": {
                    "pipeline_routing": master_plan_data.get("business_case_context", {}).get("pipeline_routing", {}),
                },
                "baseline_fitness": master_plan_data.get("baseline_fitness"),
                "optimal_fitness": master_plan_data.get("optimal_fitness"),
                "facility_count": len(master_plan_data.get("facilities", [])),
            }
            user_msg = (
                f"Topological Insights:\n```json\n{json.dumps(topo_data, indent=2, default=str)[:3000]}\n```\n\n"
                f"Master Plan (financial projection + access routing):\n```json\n{json.dumps(plan_summary, indent=2, default=str)[:3000]}\n```\n\n"
                "Provide your site-access logistics assessment."
            )
            response = llm.invoke([
                SystemMessage(content=[{
                    "type": "text",
                    "text": catalog_prompt("logistics", LOGISTICS_SYSTEM_PROMPT),
                    "cache_control": {"type": "ephemeral"},
                }]),
                HumanMessage(content=user_msg),
            ])

            review = {
                "status": "ok",
                "summary": str(response.content),
                "findings": [str(response.content)],
                "recommendations": [],
            }

            # Detect critical flags in LLM output
            content_lower = str(response.content).lower()
            if "[critical]" in content_lower:
                review["status"] = "critical"
            elif "[warning]" in content_lower:
                review["status"] = "warning"

        except Exception as exc:
            logger.warning("Logistics Agent LLM failed: %s. Using deterministic.", exc)
            review = _deterministic_logistics_review(topo_data, master_plan_data)

    # ── 3. Build topology audit (backward compat with V1) ────────────────
    selection_mode = str(
        topo_data.get("accelerator", {}).get("topology_selection_mode", "unknown")
    )
    anchor_node = str(topo_data.get("recommended_anchor_node_id", ""))

    return {
        "agent_reports": {
            "logistics_agent": {
                "agent_name": "Logistics & Topology Agent",
                "status": review["status"],
                "summary": review["summary"],
                "findings": review["findings"],
                "recommendations": review.get("recommendations", []),
                "tool_calls_made": 2,
                "data": {
                    "selection_mode": selection_mode,
                    "anchor_node": anchor_node,
                },
            }
        },
        "audits": {
            "topology": {
                "status": review["status"],
                "summary": "Topology quality review completed.",
                "findings": review["findings"],
                "metrics": {
                    "selection_mode": selection_mode,
                    "anchor_node_id": anchor_node,
                    "topological_void_radius_m": float(
                        topo_data.get("topological_void_radius_m", 0.0) or 0.0
                    ),
                },
                "artifact_paths": [],
            }
        },
    }
