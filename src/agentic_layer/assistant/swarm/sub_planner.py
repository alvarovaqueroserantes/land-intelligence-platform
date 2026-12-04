"""Sub-Planner — one per workflow. Reads its agents' descriptions and emits the
ordered steps for that workflow (one agent per step, each with a complexity tag).
One structured-output call on the workflow's model (DeepSeek V4 Pro by default).
"""

from __future__ import annotations

import logging
from typing import Any

from src.agentic_layer.assistant.swarm.registry import Workflow
from src.agentic_layer.assistant.swarm.schemas import WorkflowPlan

logger = logging.getLogger(__name__)


def _agent_brief(workflow: Workflow) -> str:
    lines = [f"Agents in the '{workflow.label}' workflow (route to one OR MORE; one agent per step):"]
    for a in workflow.agents:
        tools = ", ".join(a.tools)
        lines.append(f"- {a.name} — {a.label}: {a.description} [tools: {tools}]")
    return "\n".join(lines)


class SubPlanner:
    """Builds a `WorkflowPlan` for one workflow. Injectable model for tests."""

    def __init__(self, workflow: Workflow, *, provider: str = "auto", model: Any | None = None) -> None:
        self.workflow = workflow
        self.provider = provider
        self._model = model

    def _build_model(self) -> Any:
        if self._model is None:
            from src.agentic_layer.assistant.model_tiers import build_model_by_id

            self._model = build_model_by_id(self.workflow.model, role=f"subplanner_{self.workflow.name}").model
        return self._model

    def plan(self, messages: list[dict[str, Any]], strategy: str = "") -> WorkflowPlan:
        from langchain_core.messages import HumanMessage, SystemMessage

        from src.agentic_layer.assistant.agent import PlatformAssistant

        convo = PlatformAssistant._conversation_text(messages)
        system = self.workflow.system_prompt + "\n\n" + _agent_brief(self.workflow)
        human = (
            f"Overall strategy: {strategy or '(none)'}\n\nConversation:\n{convo}\n\n"
            "Emit the ordered steps for THIS workflow: each step is one agent (from the list "
            "above) + a self-contained objective + a complexity tag ('high' only when the step "
            "needs the strongest model, e.g. nuanced reasoning or detailed writing). 1-3 steps."
        )
        model = self._build_model().with_structured_output(WorkflowPlan)
        return model.invoke([SystemMessage(content=system), HumanMessage(content=human)])


__all__ = ["SubPlanner"]
