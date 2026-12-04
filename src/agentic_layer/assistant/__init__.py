"""Platform Assistant — the agentic conversational surface for the /swarm cockpit.

A tool-calling agent grounded in the cross-run Knowledge Graph + Corporate-KB
RAG that answers free-form questions about the platform, runs multi-step, and
streams its tool steps + chart/graph/report artifacts to the cockpit Assistant
tab. Built on the repo's provider layer (`build_claude_chat_model` /
`build_deepseek_model` + `with_structured_output`) — no raw SDK.
"""

from src.agentic_layer.assistant.agent import PlatformAssistant
from src.agentic_layer.assistant.tools import AssistantTools

__all__ = ["PlatformAssistant", "AssistantTools"]
