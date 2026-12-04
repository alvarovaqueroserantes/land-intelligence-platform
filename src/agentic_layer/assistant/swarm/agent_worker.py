"""Agent Worker — a generic ReAct worker for one registry `Agent`.

Parameterised by the agent's system prompt + tool allow-list + a concrete model
(resolved by `model_policy`). Reuses the single-agent machinery
(`AssistantPlan`/`execute_plan`/`plan_input_summary`/`AssistantTools`) so tool
wiring lives in one place. Streams the usual event dicts plus a terminal private
`_agent_done` carrying observations/artifacts/citations for the orchestrator.
"""

from __future__ import annotations

import logging
from collections.abc import Iterator
from typing import Any

from src.agentic_layer.assistant.agent import AssistantPlan, execute_plan, plan_input_summary
from src.agentic_layer.assistant.swarm.registry import Agent
from src.agentic_layer.assistant.tools import AssistantTools

logger = logging.getLogger(__name__)

AGENT_MAX_STEPS = 3


class AgentWorker:
    def __init__(
        self,
        agent: Agent,
        *,
        tools: AssistantTools,
        model: Any,
        model_label: str = "",
        max_steps: int = AGENT_MAX_STEPS,
    ) -> None:
        self.agent = agent
        self.tools = tools
        self._model = model
        self.model_label = model_label
        self.max_steps = max_steps

    def _plan(self, messages: list[dict[str, Any]], objective: str, observations: list[str]) -> AssistantPlan:
        from langchain_core.messages import HumanMessage, SystemMessage

        from src.agentic_layer.assistant.agent import PlatformAssistant

        from src.agentic_layer.assistant.swarm.model_policy import effective_system_prompt

        tool_list = ", ".join(self.agent.tools)
        # Flag-gated catalog governance (REOS_CATALOG_GOVERNS_ASSISTANT): prepends
        # the definition's additive `role` / applies a full prompt override. Flag
        # OFF → the registry prompt unchanged.
        base_prompt = effective_system_prompt(self.agent)
        system = (
            f"{base_prompt}\n\nYou may ONLY use these tools: {tool_list}. "
            "Call ONE tool per step to make progress on your objective, or set tool='final' "
            "when you have gathered enough. Keep 'thought' to one sentence."
        )
        convo = PlatformAssistant._conversation_text(messages)
        findings = "\n\n".join(observations) if observations else "(nothing yet)"
        human = (
            f"Conversation:\n{convo}\n\nYour objective: {objective}\n\n"
            f"What you've gathered so far:\n{findings}\n\nChoose the next tool or 'final'."
        )
        planner = self._model.with_structured_output(AssistantPlan)
        return planner.invoke([SystemMessage(content=system), HumanMessage(content=human)])

    def stream(self, messages: list[dict[str, Any]], objective: str) -> Iterator[dict[str, Any]]:
        observations: list[str] = []
        artifacts: list[dict[str, Any]] = []
        citations: list[dict[str, Any]] = []
        for _ in range(self.max_steps):
            try:
                plan = self._plan(messages, objective, observations)
            except Exception as exc:  # noqa: BLE001 — end this agent gracefully
                logger.warning("Agent %s planner failed: %s", self.agent.name, exc)
                break
            if plan.thought:
                yield {"type": "thought", "text": plan.thought}
            if plan.tool == "final" or plan.tool not in self.agent.tools:
                break
            yield {"type": "tool_call", "tool": plan.tool, "input": plan_input_summary(plan)}
            outcome = execute_plan(self.tools, plan)
            yield {"type": "tool_result", "tool": plan.tool, "summary": outcome["observation"].split("\n", 1)[0]}
            if outcome["artifact"]:
                artifacts.append(outcome["artifact"])
                yield {"type": "artifact", "artifact": outcome["artifact"]}
            citations.extend(outcome["citations"])
            observations.append(f"[{self.agent.name}] {outcome['observation']}")
        yield {
            "type": "_agent_done",
            "observations": observations,
            "artifacts": artifacts,
            "citations": citations,
        }


__all__ = ["AgentWorker", "AGENT_MAX_STEPS"]
