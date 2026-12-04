"""Service layer for gated agent actions (`/api/v1/assistant/actions/*`).

Thin wrappers over `agentic_layer.assistant.actions` exposing the
propose → approve → execute flow + the action catalog and recent audit trail.
Read-only paths are safe; execute enforces the kill switch + budget cap + audit.
"""

from __future__ import annotations

from typing import Any

from src.agentic_layer.assistant.actions import (
    action_catalog,
    actions_enabled,
    budget_remaining,
    execute_action,
    propose_action,
    read_audit,
)
from src.agentic_layer.assistant.actions.guardrails import max_actions_per_conversation


def actions_overview(*, conversation_id: str | None = None) -> dict[str, Any]:
    """Catalog + posture for the cockpit (and the Inspector)."""
    return {
        "enabled": actions_enabled(),
        "maxPerConversation": max_actions_per_conversation(),
        "remaining": budget_remaining(conversation_id) if conversation_id else None,
        "actions": action_catalog(),
        "recentAudit": read_audit(conversation_id=conversation_id, limit=25),
    }


def propose(action: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
    return propose_action(action, params or {})


def execute(action: str, params: dict[str, Any] | None = None, *, conversation_id: str | None = None) -> dict[str, Any]:
    return execute_action(action, params or {}, conversation_id=conversation_id)


__all__ = ["actions_overview", "propose", "execute"]
