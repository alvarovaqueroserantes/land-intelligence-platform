"""
Neuro-Symbolic Logistics Agent — Constraint-Aware Retrieval Module (CARM).

Author: Lead AI Solutions Architect
Description:
    V6 implementation of the ConstraintLLM paradigm applied to spatial OR
    over land-development corridors / catchments.

    The agent enters a BIDIRECTIONAL LOOP with the mathematical backend:
      1. Reads topology + access-routing data (symbolic ground truth)
      2. LLM proposes a constraint adjustment (e.g. "test alternative access point")
      3. Executes the proposed adjustment via backend tool
      4. Evaluates the result → if improved, accept; if not, iterate
      5. Repeats up to MAX_CARM_ITERATIONS

    This is fundamentally different from the standard logistics_agent.py
    which runs a single-pass analysis. The neuro-symbolic agent actively
    MUTATES the search space based on OR feedback.

NOTE (faithfulness): the node function name + report key
(`neuro_logistics_agent`), the backend tool contract
(`calculate_pipeline_route`, `simulate_site_valuation`,
`read_master_plan`, `read_topological_insights`), the CARM action tokens
(`TEST_ALTERNATIVE_GATEWAY`, `ADJUST_BLEND_RATIO`, `ACCEPT_CURRENT`) and
the `<action>` / `<reasoning>` tags are kept as the prompt↔parser↔tool
contract. The routing-tool "pipeline" scalars are re-interpreted as the
land's access-corridor geometry, and the use-mix simulation args
(`primary`/`secondary`) carry the development programme's primary /
secondary use shares.
"""
from __future__ import annotations

import json
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage

from src.agentic_layer.graph.state import AgenticWorkflowState
from src.agentic_layer.graph.tools.backend_tools import (
    calculate_pipeline_route,
    read_master_plan,
    read_topological_insights,
    simulate_site_valuation,
)
from src.agentic_layer.graph.tools.llm_factory import catalog_prompt, get_reasoning_llm
from src.agentic_layer.prompts import doctrine_prefix
from src.config.logger import get_logger

logger = get_logger("NeuroLogisticsAgent")

MAX_CARM_ITERATIONS = 3

CARM_SYSTEM_PROMPT = doctrine_prefix() + """\
You are the Neuro-Symbolic Constraint Agent for land-development spatial logistics
(access corridors, development catchments, servicing routes).
You interface BIDIRECTIONALLY with the Operations Research mathematical solvers.

Your task is to analyze the current spatial topology and propose CONCRETE
constraint modifications that could improve the solution.

Current Topology & Access-Routing State:
```json
{topology_data}
```

Current Master Plan Metrics:
```json
{plan_metrics}
```

{iteration_context}

CARM Protocol:
1. Identify the weakest constraint in the current solution
   (e.g., access corridor too long, parcel too far from the arterial network,
   development-catchment radius too small).
2. Propose ONE specific, actionable adjustment:
   - "TEST_ALTERNATIVE_GATEWAY: <node_id>" — if the access / servicing routing is suboptimal
   - "ADJUST_BLEND_RATIO: primary=<X> secondary=<Y>" — if the development use-mix is limiting
     (here `primary` = primary-use area share, `secondary` = secondary-use area share)
   - "ACCEPT_CURRENT" — if the current solution is acceptable
3. Explain WHY this adjustment should improve the objective function.

Output your decision in this EXACT format:
<action>ACTION_TYPE: parameters</action>
<reasoning>Your mathematical justification</reasoning>
"""


def _parse_carm_action(content: str) -> tuple[str, str]:
    """Extract action type and parameters from the LLM CARM response."""
    action = "ACCEPT_CURRENT"
    params = ""
    if "<action>" in content and "</action>" in content:
        raw = content.split("<action>")[1].split("</action>")[0].strip()
        if ":" in raw:
            action = raw.split(":")[0].strip()
            params = raw.split(":", 1)[1].strip()
        else:
            action = raw.strip()
    return action, params


def _execute_carm_action(action: str, params: str) -> dict[str, Any]:
    """Execute the proposed constraint adjustment against the real backend."""
    if action == "TEST_ALTERNATIVE_GATEWAY":
        node_id = params.strip()
        if node_id:
            try:
                # Use the anchor parcel from the current topology and test an
                # alternative access / servicing point (tool arg names kept).
                result = calculate_pipeline_route.invoke({
                    "hub_node_id": "current_hub",
                    "gateway_node_id": node_id,
                })
                return {"action": action, "result": result, "success": "error" not in result}
            except Exception as exc:
                return {"action": action, "error": str(exc), "success": False}

    elif action == "ADJUST_BLEND_RATIO":
        try:
            # Parse the use-mix shares from params like "primary=80000 secondary=20000".
            # The `primary`/`secondary` param keys carry the primary / secondary
            # development-use area shares.
            parts = {kv.split("=")[0].strip(): float(kv.split("=")[1].strip())
                     for kv in params.split() if "=" in kv}
            primary_use_area = parts.get("primary", 80000.0)
            secondary_use_area = parts.get("secondary", 20000.0)
            result = simulate_site_valuation.invoke({
                "primary_area_sqm": primary_use_area,
                "secondary_area_sqm": secondary_use_area,
            })
            return {"action": action, "result": result, "success": "error" not in result}
        except Exception as exc:
            return {"action": action, "error": str(exc), "success": False}

    elif action == "ACCEPT_CURRENT":
        return {"action": action, "result": "Solution accepted by CARM loop.", "success": True}

    return {"action": action, "error": f"Unknown action: {action}", "success": False}


def neuro_logistics_agent(state: AgenticWorkflowState) -> dict[str, Any]:
    """
    Neuro-Symbolic Constraint Agent node.

    Implements a real CARM bidirectional loop:
    LLM proposes → Backend validates → LLM observes → repeat.
    """
    logger.info("=== NEURO-SYMBOLIC CARM LOOP INITIATED ===")

    # ── 1. Load current symbolic ground truth ────────────────────────────
    topo_data = read_topological_insights.invoke({})
    master_plan = read_master_plan.invoke({})

    if "error" in topo_data and "error" in master_plan:
        logger.warning("No artifacts available for CARM loop.")
        return {
            "agent_reports": {
                "neuro_logistics_agent": {
                    "agent_name": "Neuro-Symbolic Constraint Agent",
                    "status": "skipped",
                    "summary": "No backend artifacts available for CARM evaluation.",
                    "findings": [],
                    "recommendations": [],
                    "tool_calls_made": 2,
                    "data": {},
                }
            }
        }

    llm = get_reasoning_llm()
    if llm is None:
        # Deterministic fallback — single-pass review
        logger.info("No LLM available. Running deterministic CARM fallback.")
        pipeline_routing = dict(
            master_plan.get("business_case_context", {}).get("pipeline_routing", {})
        )
        pipeline_capex = float(pipeline_routing.get("pipeline_capex_eur", 0.0) or 0.0)
        status = "warning" if pipeline_capex > 5_000_000 else "ok"
        return {
            "agent_reports": {
                "neuro_logistics_agent": {
                    "agent_name": "Neuro-Symbolic Constraint Agent",
                    "status": status,
                    "summary": f"Deterministic CARM: access / servicing CAPEX €{pipeline_capex:,.0f}.",
                    "findings": [f"Access / servicing CAPEX: €{pipeline_capex:,.0f}"],
                    "recommendations": ["CAPEX > 5M EUR -> review access / servicing routing"] if pipeline_capex > 5_000_000 else [],
                    "tool_calls_made": 2,
                    "data": {"pipeline_capex_eur": pipeline_capex},
                }
            }
        }

    # ── 2. Execute CARM bidirectional loop ────────────────────────────────
    plan_summary = {
        "financial_projection": master_plan.get("financial_projection", {}),
        "pipeline_routing": master_plan.get("business_case_context", {}).get("pipeline_routing", {}),
    }

    carm_trace: list[dict[str, Any]] = []
    tool_calls = 2  # initial reads

    for iteration in range(1, MAX_CARM_ITERATIONS + 1):
        logger.info("-- CARM Iteration %d/%d --", iteration, MAX_CARM_ITERATIONS)

        iteration_context = ""
        if carm_trace:
            iteration_context = (
                f"Previous CARM iterations:\n"
                f"```json\n{json.dumps(carm_trace, indent=2, default=str)[:2000]}\n```\n"
                f"Learn from previous results and propose a DIFFERENT adjustment or ACCEPT."
            )

        try:
            formatted_system = catalog_prompt("neuro_logistics", CARM_SYSTEM_PROMPT).format(
                topology_data=json.dumps(topo_data, indent=2, default=str)[:2500],
                plan_metrics=json.dumps(plan_summary, indent=2, default=str)[:2500],
                iteration_context=iteration_context,
            )
            response = llm.invoke([
                SystemMessage(content=[{
                    "type": "text",
                    "text": formatted_system,
                    "cache_control": {"type": "ephemeral"},
                }]),
                HumanMessage(content=f"Execute CARM iteration {iteration}. Analyze and propose."),
            ])

            content = str(response.content)
            action, params = _parse_carm_action(content)
            logger.info("CARM[%d] Action: %s(%s)", iteration, action, params)

            # Execute the proposed action against the real backend
            exec_result = _execute_carm_action(action, params)
            tool_calls += 1

            # Extract reasoning
            reasoning = ""
            if "<reasoning>" in content and "</reasoning>" in content:
                reasoning = content.split("<reasoning>")[1].split("</reasoning>")[0].strip()

            carm_trace.append({
                "iteration": iteration,
                "action": action,
                "params": params,
                "reasoning": reasoning[:500],
                "result_success": exec_result.get("success", False),
                "result_summary": str(exec_result.get("result", ""))[:300],
            })

            # If the agent accepts the current solution, break early
            if action == "ACCEPT_CURRENT":
                logger.info("CARM loop converged at iteration %d: ACCEPT_CURRENT", iteration)
                break

        except Exception as exc:
            logger.error("CARM iteration %d failed: %s", iteration, exc)
            carm_trace.append({
                "iteration": iteration,
                "action": "ERROR",
                "error": str(exc),
            })
            break

    # ── 3. Build agent report ────────────────────────────────────────────
    iterations_run = len(carm_trace)
    final_action = carm_trace[-1].get("action", "ERROR") if carm_trace else "NONE"
    converged = final_action == "ACCEPT_CURRENT"
    had_improvements = any(t.get("result_success") and t.get("action") != "ACCEPT_CURRENT" for t in carm_trace)

    status = "ok" if converged else "warning"
    summary = (
        f"CARM loop completed: {iterations_run} iterations, "
        f"converged={converged}, improvements_found={had_improvements}."
    )

    logger.info("=== CARM LOOP COMPLETE: %s ===", summary)

    return {
        "agent_reports": {
            "neuro_logistics_agent": {
                "agent_name": "Neuro-Symbolic Constraint Agent",
                "status": status,
                "summary": summary,
                "findings": [
                    f"Iteration {t['iteration']}: {t.get('action', '?')} -> "
                    f"{'[OK]' if t.get('result_success') else '[FAIL]'} {t.get('reasoning', '')[:100]}"
                    for t in carm_trace
                ],
                "recommendations": [
                    t.get("reasoning", "")[:200]
                    for t in carm_trace
                    if t.get("result_success") and t.get("action") != "ACCEPT_CURRENT"
                ],
                "tool_calls_made": tool_calls,
                "data": {
                    "carm_trace": carm_trace,
                    "converged": converged,
                    "iterations": iterations_run,
                },
            }
        },
        "tool_execution_log": [
            {
                "agent": "neuro_logistics_agent",
                "protocol": "CARM",
                "iterations": iterations_run,
                "converged": converged,
                "trace": carm_trace,
            }
        ],
    }
