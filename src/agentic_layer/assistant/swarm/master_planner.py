"""Planner Master — reads the workflow descriptions and selects the workflow(s)
(one or more) needed to answer the query. One structured-output call on the
master model (DeepSeek V4 Pro by default — routing is cheap + structured).
"""

from __future__ import annotations

import logging
from typing import Any

from src.agentic_layer.assistant.swarm.registry import get_registry, workflow_catalog
from src.agentic_layer.assistant.swarm.schemas import WorkflowSelection

logger = logging.getLogger(__name__)


def _workflow_brief() -> str:
    lines = ["Workflows you can engage (select one OR MORE that together cover the question):"]
    for w in workflow_catalog():
        lines.append(f"- {w['name']} — {w['label']}: {w['description']}")
    return "\n".join(lines)


class MasterPlanner:
    """Builds a `WorkflowSelection`. Injectable model for tests."""

    def __init__(self, *, provider: str = "auto", model: Any | None = None) -> None:
        self.provider = provider
        self._model = model

    def _build_model(self) -> Any:
        if self._model is None:
            from src.agentic_layer.assistant.model_tiers import build_model_by_id

            self._model = build_model_by_id(get_registry().master.model, role="planner_master").model
        return self._model

    def select(self, messages: list[dict[str, Any]]) -> WorkflowSelection:
        from langchain_core.messages import HumanMessage, SystemMessage

        from src.agentic_layer.assistant.agent import PlatformAssistant

        convo = PlatformAssistant._conversation_text(messages)
        system = get_registry().master.system_prompt + "\n\n" + _workflow_brief()
        human = (
            f"Conversation:\n{convo}\n\nSelect the workflow(s) needed to answer the latest "
            "user question, with a one-line rationale each, and a one-sentence strategy."
        )
        model = self._build_model().with_structured_output(WorkflowSelection)
        return model.invoke([SystemMessage(content=system), HumanMessage(content=human)])


__all__ = ["MasterPlanner"]
