"""Conversation CRUD/search service for the Assistant tab.

Thin wrappers over the conversation store (`get_default_conversation_store`) that
shape the payloads the cockpit's conversation sidebar consumes. Read paths are
safe on an empty store (return empty lists / None).
"""

from __future__ import annotations

import os
from typing import Any

from src.agentic_layer.assistant.conversation_store import get_default_conversation_store


def _actions_enabled_flag() -> bool:
    """Whether agent actions are enabled (canonical backbone-flag default)."""
    from src.runtime.backbone_flags import backbone_flag_enabled

    return backbone_flag_enabled("REOS_AGENT_ACTIONS_ENABLED")


def list_conversations(*, limit: int = 100) -> dict[str, Any]:
    """Conversation summaries, pinned first then most-recently-updated."""
    store = get_default_conversation_store()
    return {"conversations": store.list_summaries(limit=limit)}


def search_conversations(query: str, *, limit: int = 50) -> dict[str, Any]:
    """Full-text (substring) search over titles + message bodies."""
    store = get_default_conversation_store()
    return {"conversations": store.search(query, limit=limit), "query": query}


def get_conversation(conversation_id: str) -> dict[str, Any] | None:
    """Full conversation (messages + artifacts) for resume."""
    return get_default_conversation_store().get(conversation_id)


def patch_conversation(
    conversation_id: str, *, title: str | None = None, pinned: bool | None = None
) -> dict[str, Any] | None:
    """Rename and/or pin a conversation. Returns the updated record (or None)."""
    store = get_default_conversation_store()
    convo: dict[str, Any] | None = None
    if title is not None:
        convo = store.rename(conversation_id, title)
    if pinned is not None:
        convo = store.set_pinned(conversation_id, pinned)
    if title is None and pinned is None:
        convo = store.get(conversation_id)
    return convo


def delete_conversation(conversation_id: str) -> bool:
    return get_default_conversation_store().delete(conversation_id)


def agent_status() -> dict[str, Any]:
    """Health + observability snapshot for the Agent Platform Inspector: which
    conversation store is active (redis/json) + whether it's reachable + how many
    conversations are stored, the runtime posture, and the live LLM
    cost/token/call metrics. Read-only + fail-soft."""
    store = get_default_conversation_store()
    backend = type(store).__name__.replace("ConversationStore", "").lower() or "json"
    reachable = True
    conversation_count = 0
    try:
        conversation_count = len(store.list_summaries(limit=10000))
    except Exception:  # noqa: BLE001
        reachable = False
    if backend == "redis":
        try:
            store.client.ping()  # type: ignore[attr-defined]
        except Exception:  # noqa: BLE001
            reachable = False

    try:
        from src.runtime.llm_telemetry import get_llm_metrics_snapshot

        llm = get_llm_metrics_snapshot()
    except Exception:  # noqa: BLE001
        llm = {}

    _orch_raw = os.getenv("REOS_ASSISTANT_ORCHESTRATOR", "1").strip().lower()
    orchestrator = _orch_raw not in {"0", "false", "no", "off"}
    orchestrator_mode = "swarm" if _orch_raw == "swarm" else ("multi" if orchestrator else "single")
    runtime_mode = "graph" if os.getenv("REOS_ASSISTANT_RUNTIME", "loop").strip().lower() == "graph" else "loop"

    # MCP host tool catalog + skills registry — the platform's capability surface.
    mcp_tools: list[dict[str, Any]] = []
    try:
        from src.agentic_layer.assistant.mcp_host import get_mcp_host

        mcp_tools = get_mcp_host().list_tools()
    except Exception:  # noqa: BLE001
        mcp_tools = []
    try:
        from src.agentic_layer.assistant.skills import skill_catalog

        skills = skill_catalog()
    except Exception:  # noqa: BLE001
        skills = []
    try:
        from src.agentic_layer.assistant.actions import action_catalog

        actions = action_catalog()
    except Exception:  # noqa: BLE001
        actions = []

    try:
        from src.agentic_layer.assistant.model_tiers import active_tiers

        model_tiers = active_tiers()
    except Exception:  # noqa: BLE001
        model_tiers = {}

    try:
        from src.api.agent_registry_service import swarm_summary

        swarm = swarm_summary()
    except Exception:  # noqa: BLE001
        swarm = {}

    memory_enabled = os.getenv("REOS_AGENT_MEMORY", "0").strip() in {"1", "true", "yes", "on"}
    memory_count = 0
    if memory_enabled:
        try:
            from src.agentic_layer.assistant.memory import get_memory_service

            memory_count = len(get_memory_service().store.all())
        except Exception:  # noqa: BLE001
            memory_count = 0

    return {
        "store": {
            "backend": backend,
            "reachable": reachable,
            "conversationCount": conversation_count,
        },
        "runtime": {
            "orchestrator": orchestrator,
            "orchestratorMode": orchestrator_mode,
            "runtime": runtime_mode,
            "providerDefault": "auto",
            "memoryEnabled": memory_enabled,
            "memoryCount": memory_count,
            "actionsEnabled": _actions_enabled_flag(),
        },
        "capabilities": {
            "mcpTools": mcp_tools,
            "skills": skills,
            "actions": actions,
            "models": model_tiers,
            "swarm": swarm,
        },
        "llm": {
            "totals": llm.get("totals", {}),
            "byProvider": llm.get("by_provider", {}),
            "byRole": llm.get("by_role", {}),
        },
    }


__all__ = [
    "list_conversations",
    "search_conversations",
    "get_conversation",
    "patch_conversation",
    "delete_conversation",
    "agent_status",
]
