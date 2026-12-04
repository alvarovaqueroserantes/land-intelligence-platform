"""LangGraph durable runtime for the Agent Platform (Phase 1).

Wraps the proven `ConversationOrchestrator` logic as a checkpointed `StateGraph`
(supervisor → specialist loop → synthesis), giving durable, resumable,
interrupt-ready runs while emitting the same event stream. Opt-in via
`REOS_ASSISTANT_RUNTIME=graph`; the `GraphRuntime` falls back to the orchestrator
on any error so enabling it never regresses the working path.
"""

from src.agentic_layer.assistant.graph.runtime import GraphRuntime, build_assistant_graph
from src.agentic_layer.assistant.graph.state import AssistantState

__all__ = ["GraphRuntime", "build_assistant_graph", "AssistantState"]
