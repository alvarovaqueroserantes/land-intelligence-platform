"""
V6 Cognitive Board — LangGraph Workflow with Dynamic Supervisor Routing.

Author: Lead AI Solutions Architect
Description:
    Replaces the V1 rigid DAG with a dynamic supervisor-routed graph.
    The Supervisor Agent decides at runtime which specialist to invoke
    next based on the current workflow state and LLM reasoning.

    Graph topology:
        START → supervisor → {data_agent | pipeline_execution |
                              logistics_agent | chemistry_agent |
                              debate_tribunal | narrative_agent} → supervisor
        narrative_agent → END

    Safety guarantees:
    - max_iterations = 10 prevents infinite loops
    - Deterministic fallback when no LLM is available
    - All V1 artifacts are still produced for backward compatibility
"""
from __future__ import annotations

import argparse
from typing import Any

from langgraph.graph import END, START, StateGraph

from src.agentic_layer.graph.agents.chemistry_agent import chemistry_agent
from src.agentic_layer.graph.agents.community_agent import community_agent
from src.agentic_layer.graph.agents.contract_agent import contract_agent
from src.agentic_layer.graph.agents.data_agent import data_agent
from src.agentic_layer.graph.agents.debate_orchestrator import debate_tribunal
from src.agentic_layer.graph.agents.environmental_agent import environmental_agent
from src.agentic_layer.graph.agents.logistics_agent import logistics_agent
from src.agentic_layer.graph.agents.neuro_logistics import neuro_logistics_agent
from src.agentic_layer.graph.agents.regulatory_agent import regulatory_agent
from src.agentic_layer.graph.agents.supervisor import supervisor_decide, supervisor_route
from src.agentic_layer.graph.agents.synthesizer import narrative_agent
from src.agentic_layer.graph.state import AgenticWorkflowState
from src.agentic_layer.graph.tools.pipeline_runner import (
    PipelineRunner,
    pipeline_run_result_to_dict,
)
from src.config.logger import get_logger
from src.config.settings import config

logger = get_logger("CognitiveBoardWorkflow")


# ── Pipeline Execution Node ──────────────────────────────────────────────────

def _pipeline_execution(state: AgenticWorkflowState) -> dict[str, Any]:
    """Execute the mathematical backend pipeline via subprocess."""
    runner = PipelineRunner()
    request = dict(state.get("pipeline_request", {}))
    requested_run_ref = state.get("requested_run_ref")
    result = runner.run(request, requested_run_ref=requested_run_ref)
    payload = pipeline_run_result_to_dict(result)

    warnings: list[str] = []
    errors: list[str] = []
    if result.status == "failed":
        errors.append("Pipeline execution failed or returned incomplete artefacts.")
        if result.missing_artifacts:
            warnings.append(
                f"Missing artefacts after execution: {', '.join(result.missing_artifacts)}"
            )

    return {
        "pipeline_run_ref": result.run_ref,
        "pipeline_status": result.status,
        "artifact_paths": result.artifact_paths,
        "warnings": warnings,
        "errors": errors,
        "audits": {
            "pipeline_execution": {
                "status": result.status,
                "summary": "Pipeline execution node completed.",
                "findings": (
                    [f"Command executed: {' '.join(result.command)}"]
                    if result.command
                    else ["Attached to existing run."]
                ),
                "metrics": {
                    "return_code": result.return_code,
                    "attached": result.attached,
                    "missing_artifact_count": len(result.missing_artifacts),
                },
                "artifact_paths": list(result.artifact_paths.values()),
            }
        },
        "agent_reports": {
            "pipeline_execution": {
                "agent_name": "Pipeline Execution Engine",
                "status": "ok" if result.status in {"completed", "attached"} else "critical",
                "summary": f"Pipeline {result.status}. Run ref: {result.run_ref}.",
                "findings": [],
                "recommendations": [],
                "tool_calls_made": 1,
                "data": {"return_code": result.return_code, "attached": result.attached},
            }
        },
    }


# ── Graph Construction ───────────────────────────────────────────────────────

def load_workflow():
    """
    Build and compile the V6 Cognitive Board workflow graph.

    The graph follows a hub-and-spoke pattern with the Supervisor
    at the center, dynamically routing to specialist agents.
    Includes the Neuro-Symbolic CARM agent (V6 addition).
    """
    builder = StateGraph(AgenticWorkflowState)

    # Register all nodes (V5 + V6 neuro-symbolic)
    builder.add_node("supervisor", supervisor_decide)
    builder.add_node("data_agent", data_agent)
    builder.add_node("pipeline_execution", _pipeline_execution)
    builder.add_node("logistics_agent", logistics_agent)
    builder.add_node("neuro_logistics_agent", neuro_logistics_agent)
    builder.add_node("chemistry_agent", chemistry_agent)
    builder.add_node("regulatory_agent", regulatory_agent)
    builder.add_node("environmental_agent", environmental_agent)
    builder.add_node("community_agent", community_agent)
    builder.add_node("contract_agent", contract_agent)
    builder.add_node("debate_tribunal", debate_tribunal)
    builder.add_node("narrative_agent", narrative_agent)

    # START → supervisor
    builder.add_edge(START, "supervisor")

    # Supervisor dynamically routes to the next agent
    builder.add_conditional_edges(
        "supervisor",
        supervisor_route,
        {
            "data_agent": "data_agent",
            "pipeline_execution": "pipeline_execution",
            "logistics_agent": "logistics_agent",
            "neuro_logistics_agent": "neuro_logistics_agent",
            "chemistry_agent": "chemistry_agent",
            "regulatory_agent": "regulatory_agent",
            "environmental_agent": "environmental_agent",
            "community_agent": "community_agent",
            "contract_agent": "contract_agent",
            "debate_tribunal": "debate_tribunal",
            "narrative_agent": "narrative_agent",
            "FINISH": END,
        },
    )

    # All specialist agents → back to supervisor for next decision
    builder.add_edge("data_agent", "supervisor")
    builder.add_edge("pipeline_execution", "supervisor")
    builder.add_edge("logistics_agent", "supervisor")
    builder.add_edge("neuro_logistics_agent", "supervisor")
    builder.add_edge("chemistry_agent", "supervisor")
    builder.add_edge("regulatory_agent", "supervisor")
    builder.add_edge("environmental_agent", "supervisor")
    builder.add_edge("community_agent", "supervisor")
    builder.add_edge("contract_agent", "supervisor")
    builder.add_edge("debate_tribunal", "supervisor")

    # Narrative agent → END (terminal node)
    builder.add_edge("narrative_agent", END)

    return builder.compile()


# ── Public API ───────────────────────────────────────────────────────────────

def run_agentic_workflow(
    user_prompt: str,
    *,
    city: str | None = None,
    run_ref: str | None = None,
    allow_web_enrichment: bool = False,
) -> dict[str, Any]:
    """
    Execute the V5 Cognitive Board workflow.

    Parameters
    ----------
    user_prompt : str
        The user's business request in natural language.
    city : str | None
        Explicit city/scenario label.
    run_ref : str | None
        Attach to an existing run when possible.
    allow_web_enrichment : bool
        Allow LandIntel-based web enrichment for non-local geographies.

    Returns
    -------
    dict
        The final workflow state with all artifacts, audits, debate
        transcript, investment verdict, and memo.
    """
    workflow = load_workflow()

    initial_state: AgenticWorkflowState = {
        # V1 core
        "user_prompt": str(user_prompt),
        "scenario_city": city,
        "anchor_site": None,
        "search_radius_km": None,
        "heuristic_land_plan": {},
        "allow_web_enrichment": bool(allow_web_enrichment),
        "requested_run_ref": run_ref,
        "pipeline_status": "pending",
        "goal_profile": {},
        "pipeline_request": {},
        "artifact_paths": {},
        "missing_data_flags": {
            "blocking": False,
            "needs_financial_enrichment": False,
            "needs_asset_enrichment": False,
            "missing_files": [],
            "rag_corpus_gaps": [],
        },
        "enrichment_actions": [],
        "audits": {},
        "final_memo": None,
        "final_memo_path": None,
        "errors": [],
        "warnings": [],
        # V5 extensions
        "supervisor_plan": [],
        "supervisor_next": None,
        "iteration_count": 0,
        "agent_reports": {},
        "debate_transcript": [],
        "investment_verdict": {},
        "tool_execution_log": [],
        "memory_context": {},
        "workflow_mode": "pending",
    }

    # Pre-populate memory context if available
    try:
        from src.agentic_layer.graph.memory import get_memory_manager

        memory = get_memory_manager()
        recent = memory.recall_similar(city=city, limit=3)
        if recent:
            initial_state["memory_context"] = {
                "recent_episodes": recent,
                "episode_count": len(recent),
            }
            logger.info(
                "Memory context loaded: %d relevant past episodes.",
                len(recent),
            )
    except Exception as exc:
        logger.warning("Memory recall failed: %s", exc)

    from src.agentic_layer.graph.callbacks import ObservableAgentCallbackHandler
    
    callbacks = [ObservableAgentCallbackHandler()]
    final_state = workflow.invoke(initial_state, config={"callbacks": callbacks})
    logger.info(
        "Cognitive Board workflow finished — status=%s run_ref=%s mode=%s verdict=%s",
        final_state.get("pipeline_status"),
        final_state.get("pipeline_run_ref"),
        final_state.get("workflow_mode"),
        final_state.get("investment_verdict", {}).get("recommendation", "N/A"),
    )
    return dict(final_state)


# ── CLI ──────────────────────────────────────────────────────────────────────

def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the V5 Cognitive Board orchestration layer."
    )
    parser.add_argument("user_prompt", help="Business request to evaluate.")
    parser.add_argument("--city", default=None, help="Explicit city/scenario label.")
    parser.add_argument(
        "--run-ref",
        default=None,
        help="Attach to an existing run when possible.",
    )
    parser.add_argument(
        "--allow-web-enrichment",
        action="store_true",
        help="Allow LandIntel-based web enrichment.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    result = run_agentic_workflow(
        args.user_prompt,
        city=args.city,
        run_ref=args.run_ref,
        allow_web_enrichment=args.allow_web_enrichment,
    )
    final_memo_path = result.get("final_memo_path")
    if final_memo_path:
        print(final_memo_path)

    verdict = result.get("investment_verdict", {})
    if verdict:
        print(f"\nVerdict: {verdict.get('recommendation', 'N/A')}")
        print(f"Consensus: {verdict.get('consensus_reached', False)}")
        print(f"Mode: {result.get('workflow_mode', 'unknown')}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
