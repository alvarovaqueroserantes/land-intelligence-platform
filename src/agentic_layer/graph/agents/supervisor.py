"""
Supervisor Agent — The CEO of the Cognitive Board.

Author: Lead AI Solutions Architect
Description:
    Implements the Plan-and-Solve pattern. Receives the user prompt,
    evaluates repository state, and dynamically decides which specialist
    agent to invoke next. Can loop back to re-evaluate if results are
    unsatisfactory.

    Safety:
    - max_iterations = 10 to prevent infinite loops
    - Falls back to deterministic V1 pipeline if no LLM is available
    - All routing decisions are logged for auditability

Business Impact:
    The user speaks in natural language ("Quiero expandirme a Tailandia
    pero me preocupa la logística") and the Supervisor decomposes this
    into an optimal task sequence autonomously.
"""
from __future__ import annotations

from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage

from src.agentic_layer.graph.state import AgenticWorkflowState
from src.agentic_layer.graph.tools.llm_factory import (
    catalog_prompt,
    get_supervisor_llm,
)
from src.agentic_layer.prompts import doctrine_prefix
from src.config.logger import get_logger

logger = get_logger("SupervisorAgent")

MAX_ITERATIONS = 10

# The valid agent nodes the supervisor can route to
VALID_TARGETS = {
    "data_agent",
    "logistics_agent",
    "neuro_logistics_agent",
    "chemistry_agent",
    "regulatory_agent",
    "environmental_agent",
    "community_agent",
    "contract_agent",
    "pipeline_execution",
    "debate_tribunal",
    "narrative_agent",
    "FINISH",
}

_VALID_TARGET_LOOKUP = {target.lower(): target for target in VALID_TARGETS}

SUPERVISOR_SYSTEM_PROMPT = doctrine_prefix() + """\
You are the Supervisor Agent (CEO) of the Platform LandIntel Cognitive Board.
You orchestrate a team of specialist agents to evaluate land / real-estate development investment opportunities.

Your available agents:
- data_agent: Audits client data completeness, performs semantic searches (RAG) over the corporate knowledge base for regional technical/financial benchmarks, and searches for missing market data (land acquisition costs, incentives, tax rates). Use FIRST if this is a new scenario or if data gaps are detected.
- pipeline_execution: Executes the full mathematical backend pipeline (~66 seconds). Use when you need fresh computation results for the current scenario.
- logistics_agent: Analyzes topological insights and site-access / servicing routing. Use AFTER pipeline_execution to review the spatial site-access logistics.
- neuro_logistics_agent: Neuro-symbolic constraint agent. Runs a CARM (Constraint-Aware Retrieval Module) loop to test alternative spatial configurations. Use AFTER logistics_agent if spatial constraints are suboptimal.
- chemistry_agent: Evaluates development feasibility — buildable use-mix, developability constraints, and overall site quality. Use AFTER pipeline_execution to review the site feasibility.
- regulatory_agent: Reviews planning / zoning approval requirements, land-use-change risk, and compliance risk for the jurisdiction. Use AFTER pipeline_execution and BEFORE debate_tribunal so the tribunal sees the planning dossier.
- environmental_agent: EIA-style review covering land-use, protected-area proximity, community impact, flood risk and soil / drainage risk. Use AFTER pipeline_execution and BEFORE debate_tribunal.
- community_agent: Social-licence-to-operate review. Scopes the stakeholder-engagement plan, identifies community groups with standing to object, and rates social risk. Use AFTER environmental_agent and BEFORE debate_tribunal.
- contract_agent: Reviews land purchase / option agreements, pre-sale / pre-let off-take agreements, minimum-commitment floors, and counterparty concentration risk. Use AFTER regulatory_agent and BEFORE debate_tribunal.
- debate_tribunal: Launches an adversarial debate between CFO and Risk agents. Use AFTER ALL specialist reviews (logistics, chemistry, regulatory, environmental, community, contract) to stress-test the business case.
- narrative_agent: Synthesizes the final Investment Memo. Use LAST, after all reviews and debates are complete.
- FINISH: End the workflow. Use only if the narrative_agent has already produced the final memo, or if there is an unrecoverable blocking error.

Current workflow state:
- User prompt: {user_prompt}
- Scenario: {scenario_city} ({scenario_country})
- Pipeline status: {pipeline_status}
- Iteration: {iteration_count}/{max_iterations}
- Blocking errors: {blocking}
- Completed agents: {completed_agents}
- Warnings: {warnings}
- Errors: {errors}

Rules:
1. ALWAYS run data_agent first if it hasn't been completed yet.
2. ALWAYS run pipeline_execution before any analytical agents (logistics, chemistry, debate).
3. NEVER run debate_tribunal before both logistics_agent and chemistry_agent have completed.
4. ALWAYS run narrative_agent as the last step before FINISH.
5. If pipeline_status is "blocked" or "failed" and cannot be recovered, go to narrative_agent to write a blocking memo, then FINISH.
6. If iteration_count >= {max_iterations}, force narrative_agent then FINISH.
7. Respond with ONLY the name of the next agent to invoke. No explanation.
Valid targets: data_agent, logistics_agent, neuro_logistics_agent, chemistry_agent, regulatory_agent, environmental_agent, community_agent, contract_agent, pipeline_execution, debate_tribunal, narrative_agent, FINISH.
"""


def _normalize_supervisor_target(value: Any) -> str | None:
    raw = str(value or "").strip()
    if not raw:
        return None
    if "<decision>" in raw and "</decision>" in raw:
        raw = raw.split("<decision>", 1)[1].split("</decision>", 1)[0].strip()
    normalized = raw.strip().strip("`").strip()
    for char in (".", ",", ":", ";", "!", "?", "'", '"'):
        normalized = normalized.replace(char, "")
    normalized = normalized.lower().replace(" ", "_")
    return _VALID_TARGET_LOOKUP.get(normalized)


def _build_completed_agents(state: AgenticWorkflowState) -> list[str]:
    """Determine which agents have already been executed."""
    completed: list[str] = []
    reports = dict(state.get("agent_reports", {}))
    if reports.get("data_agent"):
        completed.append("data_agent")
    if reports.get("logistics_agent"):
        completed.append("logistics_agent")
    if reports.get("chemistry_agent"):
        completed.append("chemistry_agent")
    if reports.get("regulatory_agent"):
        completed.append("regulatory_agent")
    if reports.get("environmental_agent"):
        completed.append("environmental_agent")
    if reports.get("community_agent"):
        completed.append("community_agent")
    if reports.get("contract_agent"):
        completed.append("contract_agent")
    if state.get("pipeline_status") in {"completed", "attached"}:
        completed.append("pipeline_execution")
    if state.get("debate_transcript"):
        completed.append("debate_tribunal")
    if state.get("final_memo"):
        completed.append("narrative_agent")
    return completed


def _deterministic_routing(state: AgenticWorkflowState) -> str:
    """V1-compatible deterministic routing when no LLM is available."""
    completed = _build_completed_agents(state)
    flags = dict(state.get("missing_data_flags", {}))

    if "data_agent" not in completed:
        return "data_agent"
    if flags.get("blocking"):
        return "narrative_agent" if "narrative_agent" not in completed else "FINISH"
    if "pipeline_execution" not in completed:
        return "pipeline_execution"
    pipeline_status = str(state.get("pipeline_status", "unknown"))
    if pipeline_status not in {"completed", "attached"}:
        return "narrative_agent" if "narrative_agent" not in completed else "FINISH"
    if "logistics_agent" not in completed:
        return "logistics_agent"
    if "chemistry_agent" not in completed:
        return "chemistry_agent"
    if "regulatory_agent" not in completed:
        return "regulatory_agent"
    if "environmental_agent" not in completed:
        return "environmental_agent"
    if "community_agent" not in completed:
        return "community_agent"
    if "contract_agent" not in completed:
        return "contract_agent"
    if "debate_tribunal" not in completed:
        return "debate_tribunal"
    if "narrative_agent" not in completed:
        return "narrative_agent"
    return "FINISH"


def supervisor_decide(state: AgenticWorkflowState) -> dict[str, Any]:
    """
    Supervisor node: decides which agent to invoke next.

    In LLM mode, uses GPT-4o to analyze the state and pick the optimal
    next step. In deterministic mode, follows the fixed V1 sequence.
    """
    iteration = int(state.get("iteration_count", 0))
    completed = _build_completed_agents(state)
    flags = dict(state.get("missing_data_flags", {}))

    # Safety: force completion if max iterations reached
    if iteration >= MAX_ITERATIONS:
        logger.warning("Max iterations (%d) reached. Forcing narrative_agent.", MAX_ITERATIONS)
        target = "narrative_agent" if "narrative_agent" not in completed else "FINISH"
        return {
            "supervisor_next": target,
            "iteration_count": iteration + 1,
        }

    # Check if we have LLM
    llm = get_supervisor_llm()
    if llm is None:
        target = _deterministic_routing(state)
        logger.info(
            "Supervisor (deterministic) -> %s [iter=%d, completed=%s]",
            target, iteration, completed,
        )
        return {
            "supervisor_next": target,
            "iteration_count": iteration + 1,
            "workflow_mode": "deterministic",
        }

    # LLM-powered Test-Time Compute (MCTS / Tree-of-Thoughts style)
    # We force the LLM to generate 3 alternative hypotheses for the optimal path
    # and self-reflect before making the final decision.
    try:
        MCTS_PROMPT = catalog_prompt("supervisor", SUPERVISOR_SYSTEM_PROMPT) + """

---
SYSTEM 2 TEST-TIME COMPUTE:
Do not answer immediately. Generate an internal `<thought>` block analyzing 3 different multi-step execution plans.
1. Plan A: Greedy/Fast execution.
2. Plan B: Risk-averse/Deep validation.
3. Plan C: Data-first/Exploratory.

Evaluate the current state against each plan.
Finally, select the single best immediate next step from VALID_TARGETS and output it EXACTLY in this format:
<decision>target_agent_name</decision>
"""
        formatted_system = MCTS_PROMPT.format(
            user_prompt=str(state.get("user_prompt", "")),
            scenario_city=str(state.get("scenario_city") or "unresolved"),
            scenario_country=str(state.get("scenario_country") or "unresolved"),
            pipeline_status=str(state.get("pipeline_status", "pending")),
            iteration_count=iteration,
            max_iterations=MAX_ITERATIONS,
            blocking=str(bool(flags.get("blocking", False))),
            completed_agents=", ".join(completed) if completed else "none",
            warnings="; ".join(list(state.get("warnings", []))[:5]) or "none",
            errors="; ".join(list(state.get("errors", []))[:5]) or "none",
        )
        response = llm.invoke([
            SystemMessage(content=[{
                "type": "text",
                "text": formatted_system,
                "cache_control": {"type": "ephemeral"},
            }]),
            HumanMessage(content="Assess the state and execute the MCTS decision protocol."),
        ])

        content = str(response.content)
        
        # Extract decision from the <decision> tags
        if "<decision>" in content and "</decision>" in content:
            raw_target = content.split("<decision>", 1)[1].split("</decision>", 1)[0].strip()
        else:
            parts = content.split()
            raw_target = parts[-1].strip() if parts else ""
        normalized_target = _normalize_supervisor_target(raw_target)
        if normalized_target is None:
            logger.warning(
                "Supervisor LLM returned invalid target '%s' after MCTS. Falling back to deterministic.",
                raw_target,
            )
            target = _deterministic_routing(state)
            warnings = list(state.get("warnings", []))
            warnings.append(f"Supervisor invalid route target ignored: {raw_target}")
        else:
            target = normalized_target
            warnings = list(state.get("warnings", []))

        # Persist the MCTS thought trace for auditability
        thought_trace = ""
        if "<thought>" in content and "</thought>" in content:
            thought_trace = content.split("<thought>")[1].split("</thought>")[0].strip()

        logger.info(
            "Supervisor MCTS (System 2) -> %s [iter=%d, completed=%s]",
            target, iteration, completed,
        )
        return {
            "supervisor_next": target,
            "iteration_count": iteration + 1,
            "workflow_mode": "autonomous_mcts",
            "tool_execution_log": [{
                "agent": "supervisor",
                "protocol": "MCTS_System2",
                "iteration": iteration,
                "decision": target,
                "thought_trace": thought_trace[:2000],
                "plans_evaluated": 3,
            }],
            "warnings": warnings,
        }

    except Exception as exc:
        logger.error("Supervisor LLM failed: %s. Falling back to deterministic.", exc)
        target = _deterministic_routing(state)
        return {
            "supervisor_next": target,
            "iteration_count": iteration + 1,
            "workflow_mode": "deterministic",
            "warnings": [f"Supervisor LLM error: {exc}"],
        }


def supervisor_route(state: AgenticWorkflowState) -> str:
    """
    Routing function for conditional edges.
    Returns the string key of the next node in the graph.
    """
    target = str(state.get("supervisor_next", "FINISH"))
    normalized = _normalize_supervisor_target(target)
    if normalized is None:
        logger.warning("Supervisor route received invalid target '%s'. Routing to FINISH.", target)
        return "FINISH"
    if normalized == "FINISH":
        return "FINISH"
    return normalized
