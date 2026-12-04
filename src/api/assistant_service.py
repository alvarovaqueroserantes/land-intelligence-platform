"""SSE wiring for the Platform Assistant (`POST /api/v1/assistant/chat`).

Bridges the `PlatformAssistant` event stream to Server-Sent Events **and**
persists each turn to the conversation store (Redis / JSON) so threads are
resumable. A `conversation {id, title}` frame is emitted first so the cockpit
can adopt the id immediately (and resume later). The agent's LLM/tool calls are
blocking, so this is a *sync* generator — FastAPI's `StreamingResponse` runs it
in a worker thread.

Event types: ``conversation`` · ``thought`` · ``agent_start`` · ``agent_end`` ·
``tool_call`` · ``tool_result`` · ``artifact`` · ``token`` · ``citations`` ·
``done`` · ``error``. Persistence is best-effort — a storage hiccup never breaks
the stream.
"""

from __future__ import annotations

import json
import os
from collections.abc import Iterator
from typing import Any

from src.config.logger import get_logger

logger = get_logger("api.assistant_service")


def _sse(event: dict[str, Any]) -> bytes:
    return f"data: {json.dumps(event, ensure_ascii=False)}\n\n".encode()


def _orchestrator_mode() -> str:
    """`swarm` · `multi` (default) · `single`, from `REOS_ASSISTANT_ORCHESTRATOR`."""
    raw = os.getenv("REOS_ASSISTANT_ORCHESTRATOR", "1").strip().lower()
    if raw == "swarm":
        return "swarm"
    if raw in {"0", "false", "no", "off"}:
        return "single"
    return "multi"


def _build_agent(provider: str) -> Any:
    """The agent runtime, by precedence:
    - `REOS_ASSISTANT_ORCHESTRATOR=swarm` → the SWARM (lead planner → agents →
      subagents → synthesis); degrades to the supervisor orchestrator if planning fails.
    - else `REOS_ASSISTANT_RUNTIME=graph` → the durable LangGraph runtime
      (checkpointed, resumable); falls back to the orchestrator on any error.
    - else the multi-agent supervisor orchestrator (default), or
    - the single-agent `PlatformAssistant` ("fast" mode).
    All expose `.stream(messages)`."""
    mode = _orchestrator_mode()
    if mode == "swarm":
        try:
            from src.agentic_layer.assistant.swarm import SwarmOrchestrator

            return SwarmOrchestrator(provider=provider)
        except Exception as exc:  # noqa: BLE001 — never block chat on the swarm
            logger.warning("Swarm unavailable (%s); using supervisor orchestrator.", exc)
    if os.getenv("REOS_ASSISTANT_RUNTIME", "loop").strip().lower() == "graph":
        try:
            from src.agentic_layer.assistant.graph import GraphRuntime

            return GraphRuntime(provider=provider)
        except Exception as exc:  # noqa: BLE001 — never block chat on the new runtime
            logger.warning("Graph runtime unavailable (%s); using orchestrator/loop.", exc)
    if mode == "multi":
        from src.agentic_layer.assistant.orchestrator import ConversationOrchestrator

        return ConversationOrchestrator(provider=provider)
    from src.agentic_layer.assistant import PlatformAssistant

    return PlatformAssistant(provider=provider)


def _last_user_message(messages: list[dict[str, Any]]) -> dict[str, Any] | None:
    for msg in reversed(messages):
        if msg.get("role") == "user" and str(msg.get("content") or "").strip():
            return {"role": "user", "content": str(msg["content"])}
    return None


def _inject_memory(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Prepend the agent's memory context (core profile + relevant long-term
    notes) as a leading system message when memory is enabled. No-op + fail-soft
    otherwise — the original messages are returned unchanged."""
    try:
        from src.agentic_layer.assistant.memory import get_memory_service, memory_enabled

        if not memory_enabled():
            return messages
        last = _last_user_message(messages)
        block = get_memory_service().context_block(last["content"] if last else "")
        if not block:
            return messages
        return [{"role": "system", "content": f"[Memory]\n{block}"}, *messages]
    except Exception as exc:  # noqa: BLE001 — memory must never break chat
        logger.warning("Memory injection skipped: %s", exc)
        return messages


def stream_assistant(
    messages: list[dict[str, Any]],
    *,
    provider: str = "auto",
    conversation_id: str | None = None,
    persist: bool = True,
    store: Any | None = None,
) -> Iterator[bytes]:
    """Yield SSE frames for one assistant turn and persist it to the conversation
    store. Defensive: any construction error surfaces as an `error` + `done`
    frame rather than a broken stream."""
    # Resolve / create the conversation up-front so the FE gets its id immediately.
    convo: dict[str, Any] | None = None
    if persist:
        try:
            from src.agentic_layer.assistant.conversation_store import (
                get_default_conversation_store,
            )

            store = store or get_default_conversation_store()
            convo = store.get(conversation_id) if conversation_id else None
            if convo is None:
                convo = store.create(provider=provider)
            yield _sse({"type": "conversation", "id": convo["id"], "title": convo.get("title")})
        except Exception as exc:  # noqa: BLE001 — persistence must never break chat
            logger.warning("Conversation store unavailable; continuing unpersisted: %s", exc)
            convo = None
            store = None

    try:
        agent = _build_agent(provider)
    except Exception as exc:  # noqa: BLE001
        logger.exception("Assistant construction failed")
        yield _sse({"type": "error", "message": str(exc)})
        yield _sse({"type": "done"})
        return

    # Inject long-term + core memory (opt-in, fail-soft) as leading context.
    agent_messages = _inject_memory(messages)

    # Accumulate the assistant turn while streaming, so it can be persisted.
    content_parts: list[str] = []
    tool_steps: list[dict[str, Any]] = []
    artifacts: list[dict[str, Any]] = []
    citations: list[dict[str, Any]] = []
    agent_trace: list[dict[str, Any]] = []

    for event in agent.stream(agent_messages):
        etype = event.get("type")
        if etype == "token":
            content_parts.append(str(event.get("text") or ""))
        elif etype == "artifact" and event.get("artifact"):
            artifacts.append(event["artifact"])
        elif etype == "citations":
            citations = event.get("citations") or []
        elif etype == "tool_call":
            tool_steps.append({"tool": event.get("tool"), "input": event.get("input") or {}})
        elif etype in (
            # Persist the agent/swarm trace so resumed turns rebuild the tree:
            # legacy flat (agent/subagent) + the hierarchical swarm events.
            "agent_start", "agent_end", "subagent_start", "subagent_end",
            "plan", "workflow_start", "workflow_end", "step_start", "step_result",
        ):
            agent_trace.append(event)
        yield _sse(event)

    if convo is not None and store is not None:
        try:
            turns: list[dict[str, Any]] = []
            user_turn = _last_user_message(messages)
            if user_turn is not None:
                turns.append(user_turn)
            turns.append(
                {
                    "role": "assistant",
                    "content": "".join(content_parts),
                    "toolSteps": tool_steps,
                    "artifacts": artifacts,
                    "citations": citations,
                    "agentTrace": agent_trace,
                }
            )
            store.append_turn(convo["id"], *turns)
        except Exception as exc:  # noqa: BLE001
            logger.warning("Failed to persist conversation turn: %s", exc)

    # Best-effort: distil durable memories from the finished exchange. Runs AFTER
    # the answer has streamed, so it never adds visible latency. Fail-soft.
    try:
        from src.agentic_layer.assistant.memory import extraction_enabled, get_memory_service

        if extraction_enabled():
            full = [*messages, {"role": "assistant", "content": "".join(content_parts)}]
            get_memory_service().extract_and_store(full)
    except Exception as exc:  # noqa: BLE001
        logger.warning("Memory extraction skipped: %s", exc)


__all__ = ["stream_assistant"]
