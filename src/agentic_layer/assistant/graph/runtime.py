"""LangGraph durable runtime — supervisor → specialist loop → synthesis.

Reuses the `ConversationOrchestrator` logic (decide / specialist workers /
synthesis) as graph nodes, compiled with a **checkpointer** (SqliteSaver,
durable; MemorySaver fallback) and a per-turn `thread_id`, so runs are
resumable + interrupt-ready (Phase 3 HITL builds on this). Nodes stream the
SAME internal event dicts via `get_stream_writer()`, so the SSE/AG-UI layer is
unchanged.

`GraphRuntime` is a drop-in for the orchestrator (`.stream(messages)`); it falls
back to the orchestrator on any error, so enabling graph mode never regresses.
"""

from __future__ import annotations

import logging
import os
import sqlite3
import uuid
from collections.abc import Iterator
from typing import Any

from src.agentic_layer.assistant.agent import _dedupe_citations, stream_text
from src.agentic_layer.assistant.graph.state import AssistantState
from src.agentic_layer.assistant.orchestrator import ConversationOrchestrator
from src.agentic_layer.assistant.specialists import SPECIALISTS
from src.config.settings import config

logger = logging.getLogger(__name__)

MAX_ROUNDS = 4


def build_checkpointer() -> Any:
    """Durable SqliteSaver (default) or MemorySaver (`REOS_ASSISTANT_CHECKPOINTER=memory`
    / on any sqlite failure). Both enable resume + interrupt; sqlite survives restarts."""
    from langgraph.checkpoint.memory import MemorySaver

    backend = os.getenv("REOS_ASSISTANT_CHECKPOINTER", "sqlite").strip().lower()
    if backend == "memory":
        return MemorySaver()
    try:
        from langgraph.checkpoint.sqlite import SqliteSaver

        path = config.Paths.BASE_DIR / "data" / "runtime" / "agent_checkpoints.sqlite"
        path.parent.mkdir(parents=True, exist_ok=True)
        return SqliteSaver(sqlite3.connect(str(path), check_same_thread=False))
    except Exception as exc:  # noqa: BLE001 — durable is best-effort
        logger.warning("Sqlite checkpointer unavailable (%s); using MemorySaver.", exc)
        return MemorySaver()


def build_assistant_graph(orch: ConversationOrchestrator, *, checkpointer: Any | None = None) -> Any:
    """Compile the supervisor→specialist→synthesis StateGraph around an
    orchestrator instance (its decide/specialist/synthesis logic is reused)."""
    from langgraph.config import get_stream_writer
    from langgraph.graph import END, START, StateGraph

    def supervisor(state: AssistantState) -> dict[str, Any]:
        writer = get_stream_writer()
        rounds = int(state.get("rounds", 0))
        try:
            decision = orch._decide(state["messages"], list(state.get("scratchpad", [])))
        except Exception as exc:  # noqa: BLE001 — degrade to synthesis
            logger.warning("Supervisor node failed (%s); routing to synthesis.", exc)
            return {"next_agent": "final", "instruction": "", "rounds": rounds + 1}
        if decision.thought:
            writer({"type": "thought", "text": decision.thought})
        nxt = decision.next_agent if decision.next_agent in SPECIALISTS else "final"
        if rounds + 1 > MAX_ROUNDS:
            nxt = "final"
        return {"next_agent": nxt, "instruction": decision.instruction or "", "rounds": rounds + 1}

    def route(state: AssistantState) -> str:
        return "specialist" if state.get("next_agent") in SPECIALISTS else "synthesis"

    def specialist(state: AssistantState) -> dict[str, Any]:
        writer = get_stream_writer()
        name = str(state["next_agent"])
        spec = SPECIALISTS[name]
        agent = orch._specialist(name)
        last_user = next(
            (str(m.get("content")) for m in reversed(state["messages"]) if m.get("role") == "user"), ""
        )
        writer({"type": "agent_start", "agent": spec.name, "label": spec.label, "model": agent.model_label})
        observations: list[str] = []
        citations: list[dict[str, Any]] = []
        for ev in agent.stream(state["messages"], state.get("instruction") or last_user):
            if ev.get("type") == "_specialist_done":
                observations = ev.get("observations") or []
                citations = ev.get("citations") or []
            else:
                writer(ev)
        writer({"type": "agent_end", "agent": spec.name})
        return {"scratchpad": observations, "citations": citations}

    def synthesis(state: AssistantState) -> dict[str, Any]:
        writer = get_stream_writer()
        for delta in stream_text(
            orch._synth_model(), orch._synth_messages(state["messages"], list(state.get("scratchpad", [])))
        ):
            writer({"type": "token", "text": delta})
        cits = _dedupe_citations(list(state.get("citations", [])))
        if cits:
            writer({"type": "citations", "citations": cits})
        return {}

    builder = StateGraph(AssistantState)
    builder.add_node("supervisor", supervisor)
    builder.add_node("specialist", specialist)
    builder.add_node("synthesis", synthesis)
    builder.add_edge(START, "supervisor")
    builder.add_conditional_edges("supervisor", route, {"specialist": "specialist", "synthesis": "synthesis"})
    builder.add_edge("specialist", "supervisor")
    builder.add_edge("synthesis", END)
    return builder.compile(checkpointer=checkpointer or build_checkpointer())


class GraphRuntime:
    """Drop-in for `ConversationOrchestrator` — `.stream(messages)` runs the
    durable graph and yields the same internal events. Falls back to the
    orchestrator on any error (enabling graph mode never regresses)."""

    def __init__(
        self,
        *,
        provider: str = "auto",
        tools: Any | None = None,
        orchestrator: ConversationOrchestrator | None = None,
        checkpointer: Any | None = None,
    ) -> None:
        self.provider = provider
        self._orch = orchestrator or ConversationOrchestrator(provider=provider, tools=tools)
        self._checkpointer = checkpointer
        self._graph: Any | None = None

    def _build(self) -> Any:
        if self._graph is None:
            self._graph = build_assistant_graph(self._orch, checkpointer=self._checkpointer)
        return self._graph

    def stream(self, messages: list[dict[str, Any]], *, thread_id: str | None = None) -> Iterator[dict[str, Any]]:
        if not messages or not any(str(m.get("content") or "").strip() for m in messages):
            yield {"type": "error", "message": "Empty message."}
            yield {"type": "done"}
            return
        tid = thread_id or uuid.uuid4().hex
        produced = False
        try:
            graph = self._build()
            config_ = {"configurable": {"thread_id": tid}}
            for ev in graph.stream(
                {"messages": messages, "rounds": 0}, config=config_, stream_mode="custom"
            ):
                if isinstance(ev, dict) and ev.get("type"):
                    produced = True
                    yield ev
            yield {"type": "done"}
        except Exception as exc:  # noqa: BLE001
            if produced:
                logger.warning("Graph runtime errored after partial output: %s", exc)
                yield {"type": "error", "message": str(exc)}
                yield {"type": "done"}
                return
            logger.warning("Graph runtime failed pre-output (%s); falling back to orchestrator.", exc)
            yield from self._orch.stream(messages)


__all__ = ["GraphRuntime", "build_assistant_graph", "build_checkpointer", "MAX_ROUNDS"]
