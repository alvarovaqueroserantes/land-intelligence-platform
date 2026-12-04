"""Service layer for agent memory (`/api/v1/assistant/memory`).

Lets the cockpit show "what I remember (you · this project)" and edit/forget it.
Read paths are safe when memory is disabled (return empty + `enabled: false`).
"""

from __future__ import annotations

from typing import Any

from src.agentic_layer.assistant.memory import get_memory_service, memory_enabled


def list_memories(*, namespace: str = "project") -> dict[str, Any]:
    """Core profile + long-term memories for the memory surface."""
    if not memory_enabled():
        return {"enabled": False, "core": [], "longTerm": []}
    store = get_memory_service(namespace).store
    records = store.all()
    return {
        "enabled": True,
        "namespace": namespace,
        "core": [m.to_dict() for m in records if m.kind == "core"],
        "longTerm": [m.to_dict() for m in records if m.kind == "long_term"],
    }


def remember(text: str, *, core: bool = False, namespace: str = "project") -> dict[str, Any]:
    if not memory_enabled():
        return {"enabled": False, "error": "Memory is disabled (REOS_AGENT_MEMORY=0)."}
    rec = get_memory_service(namespace).remember(text, core=core, source="user")
    if rec is None:
        return {"ok": False, "error": "Nothing stored (empty text?)."}
    return {"ok": True, "memory": rec.to_dict()}


def forget(memory_id: str, *, namespace: str = "project") -> dict[str, Any]:
    if not memory_enabled():
        return {"enabled": False, "deleted": False}
    return {"ok": True, "deleted": get_memory_service(namespace).forget(memory_id)}


__all__ = ["list_memories", "remember", "forget"]
