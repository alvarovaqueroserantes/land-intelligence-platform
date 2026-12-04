"""AG-UI protocol layer for the Platform Agent Platform.

Maps the agent's internal event stream to the AG-UI standard (the 2026 protocol
for agent↔frontend communication: real token streaming, tool-call lifecycle,
shared state, generative UI, human-in-the-loop). We keep our custom brand UI and
SSE transport; this just makes the *event vocabulary* standards-aligned so the
frontend (and any AG-UI-compatible client) speaks one protocol.
"""

from src.agentic_layer.assistant.protocol.agui import (
    AGUIEventType,
    AGUIStreamMapper,
)

__all__ = ["AGUIEventType", "AGUIStreamMapper"]
