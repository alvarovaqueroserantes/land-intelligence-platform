"""A2A Protocol Integration (E2) — architectural scaffolding.

Enables Platform LandIntel agents to discover and delegate tasks to each other
via the Google Agent-to-Agent (A2A) Protocol (2026). Desk agents publish
capabilities as Agent Cards; the supervisor discovers available desks at
runtime and delegates tasks.

Key concepts:
  - Agent Card: JSON metadata describing an agent's capabilities + tools
  - Task: A unit of work delegated from one agent to another
  - SSE streaming: Real-time progress updates during task execution

Dependencies: a2a-sdk (Google), fastapi
Status: Scaffolding — Agent Card is published (E6); full A2A runtime pending
"""
from __future__ import annotations

from src.runtime.agent_card import AGENT_CARD, get_agent_card


def publish_agent_card() -> dict:
    """Publish this platform's Agent Card for A2A discovery."""
    return get_agent_card()


def discover_agents(endpoint: str = "") -> list[dict]:
    """Discover external agents via A2A Agent Discovery endpoint."""
    try:
        import httpx
        resp = httpx.get(
            f"{endpoint}/.well-known/agent.json",
            timeout=5.0,
        )
        if resp.status_code == 200:
            return [resp.json()]
    except Exception:
        pass
    return []


__all__ = ["AGENT_CARD", "publish_agent_card", "discover_agents"]
