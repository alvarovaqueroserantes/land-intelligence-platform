"""Agent memory — long-term + core profile, opt-in (`REOS_AGENT_MEMORY=1`)."""

from src.agentic_layer.assistant.memory.service import (
    MemoryService,
    extraction_enabled,
    get_memory_service,
    memory_enabled,
)
from src.agentic_layer.assistant.memory.store import MemoryRecord, MemoryStore

__all__ = [
    "MemoryService",
    "MemoryStore",
    "MemoryRecord",
    "get_memory_service",
    "memory_enabled",
    "extraction_enabled",
]
