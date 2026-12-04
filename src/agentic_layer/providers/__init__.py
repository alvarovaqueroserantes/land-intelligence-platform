"""Provider-agnostic AI layer (Phase 1A — additive foundation).

A neutral, torch-free layer over Anthropic / OpenAI / DeepSeek with native
tool-use, a shared tool loop (native + structured-output fallback), one unified
config, and a LangChain-compat shim. This package does NOT modify any existing
builder, call-site, or agent system — that migration is a later phase.

Quick start::

    from src.agentic_layer.providers import build_provider, run_agent, ToolSpec

    provider = build_provider(role="qualify")          # role → tier → model
    turn = await provider.run_tools(system=..., transcript=[...], tools=[...])
    final = await run_agent(provider, system=..., transcript=[...],
                            tools=[...], dispatch=my_dispatch)
"""

from __future__ import annotations

from src.agentic_layer.providers.agent_loop import run_agent, run_agent_structured
from src.agentic_layer.providers.base import AIProvider, ProviderUnavailable
from src.agentic_layer.providers.factory import build_provider
from src.agentic_layer.providers.tooling import (
    AssistantMsg,
    AssistantTurn,
    ToolCall,
    ToolResult,
    ToolResultsMsg,
    ToolSpec,
    Transcript,
    UserMsg,
)

__all__ = [
    "AIProvider",
    "ProviderUnavailable",
    "build_provider",
    "run_agent",
    "run_agent_structured",
    "ToolSpec",
    "ToolCall",
    "ToolResult",
    "AssistantTurn",
    "UserMsg",
    "AssistantMsg",
    "ToolResultsMsg",
    "Transcript",
]
