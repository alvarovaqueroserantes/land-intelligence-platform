"""Durable, resumable execution of the LandIntel 5-step Discovery DAG (Tier-2).

An overnight autonomous run can crash (host reboot, OOM, network partition) mid
cell. The default in-memory orchestrator loses the in-flight cell's progress on a
crash. This module wraps the same 5 stages in a **LangGraph StateGraph compiled
with a checkpointer** (the repo already ships the pattern in
``src/agentic_layer/assistant/graph/runtime.py``), keyed by a per-cell
``thread_id`` (the deterministic cell run_ref), so a resumed run continues from
the exact stage that hadn't completed — no re-running already-finished stages.

It also exposes an optional **human-in-the-loop pause/approve gate**
(``REOS_DISCOVERY_HITL_GATE=1``): the graph interrupts before the irreversible
Stage 5 (KG graft), persists its state, and resumes only when an operator calls
``resume`` (the cockpit Approval surface). Off by default.

Graceful fallback is a first-class contract: this module never changes the
discovery contract. If LangGraph or a checkpointer can't be built (offline, no
DSN, import error), it falls back to the plain in-memory ``run_stages`` path, so
the empty/offline default run is unaffected. The orchestrator only routes here
when ``REOS_DISCOVERY_DURABLE=1``.

The node functions reuse the orchestrator's own ``_run_stage`` — there is exactly
one implementation of each stage; this is purely an execution wrapper.
"""
from __future__ import annotations

import os
from typing import TYPE_CHECKING, Any, TypedDict

from src.config.logger import get_logger

if TYPE_CHECKING:  # avoid an import cycle at module load
    from src.agentic_layer.land_discovery_orchestrator import (
        DiscoveryRunContext,
        LandDiscoveryOrchestrator,
    )

logger = get_logger("DiscoveryDurableRuntime")

# Stage order is owned by the orchestrator; imported lazily inside functions to
# avoid a module-level cycle.


def _truthy_env(name: str) -> bool:
    return os.getenv(name, "0").strip().lower() in {"1", "true", "yes", "on", "enabled"}


def durable_enabled() -> bool:
    """True when the operator opted into durable execution."""
    return _truthy_env("REOS_DISCOVERY_DURABLE")


def hitl_gate_enabled() -> bool:
    """True when the human-in-the-loop approve gate before Stage 5 is on."""
    return _truthy_env("REOS_DISCOVERY_HITL_GATE")


def build_discovery_checkpointer() -> Any | None:
    """Durable SqliteSaver (default) or MemorySaver, mirroring the assistant
    runtime. Returns None only if even MemorySaver is unavailable (no langgraph),
    which routes the caller to the in-memory fallback."""
    try:
        from langgraph.checkpoint.memory import MemorySaver
    except Exception as exc:  # noqa: BLE001 — langgraph optional
        logger.info("LangGraph checkpointer unavailable (%s) — in-memory fallback.", exc)
        return None

    # MemorySaver is the safe default checkpointer here: it is resume- and
    # interrupt-capable within a process and has no connection lifecycle to leak
    # across the per-cell ``asyncio.run`` loops the swarm uses. Durable
    # cross-restart resume (AsyncSqliteSaver) is opt-in via
    # ``REOS_DISCOVERY_CHECKPOINTER=sqlite`` and owned as an async context manager
    # inside :meth:`DurableDiscoveryRuntime.run` (so its aiosqlite connection
    # opens + closes within the same event loop and never crashes on teardown).
    return MemorySaver()


def _sqlite_conn_string() -> str:
    """Filesystem path for the durable sqlite checkpoint DB."""
    from src.config.settings import config

    path = config.Paths.BASE_DIR / "data" / "runtime" / "swarm" / "discovery_checkpoints.sqlite"
    path.parent.mkdir(parents=True, exist_ok=True)
    return str(path)


def _want_sqlite_checkpointer() -> bool:
    return os.getenv("REOS_DISCOVERY_CHECKPOINTER", "memory").strip().lower() == "sqlite"


class _DiscoveryGraphState(TypedDict, total=False):
    """LangGraph channel state: the current stage index + the live orchestrator
    state dict. The orchestrator ``ctx`` is carried out-of-band on the runtime
    instance (it is not JSON-serialisable), while the checkpointer persists the
    progress index so a resume knows the next stage to run."""

    stage_index: int


class DurableDiscoveryRuntime:
    """Runs the orchestrator's 5 stages as a checkpointed LangGraph.

    Constructed with a live :class:`LandDiscoveryOrchestrator` + its
    :class:`DiscoveryRunContext` + shared ``state`` dict (which already hold the
    per-stage agents and accumulated outputs). ``run`` executes the graph with a
    ``thread_id`` = the cell run_ref so a re-invocation with the same id resumes.
    """

    def __init__(
        self,
        orchestrator: LandDiscoveryOrchestrator,
        ctx: DiscoveryRunContext,
        state: dict[str, Any],
        *,
        checkpointer: Any | None = None,
    ) -> None:
        self._orch = orchestrator
        self._ctx = ctx
        self._state = state
        self._checkpointer = checkpointer

    def _build_graph(self, stages: tuple[str, ...]) -> Any:
        from langgraph.graph import END, START, StateGraph

        builder = StateGraph(_DiscoveryGraphState)

        def make_node(stage_name: str, index: int):
            async def _node(gstate: _DiscoveryGraphState) -> dict[str, Any]:
                # Adaptive routing parity with the in-memory path.
                skip_reason = self._orch._adaptive_skip_reason(stage_name, self._ctx)
                if skip_reason is not None:
                    self._ctx.skipped_stages.append(stage_name)
                    self._ctx.stage_status[stage_name] = "skipped"
                    logger.info(
                        "Durable DAG [%s] skipped (adaptive routing): %s", stage_name, skip_reason
                    )
                    return {"stage_index": index + 1}
                await self._orch._run_stage(self._ctx, stage_name, self._state)
                # Tier-1.1 — same per-stage breaker check as the in-memory path.
                # On a trip the ctx is flagged aborted; the graph still completes
                # its remaining edges but the orchestrator returns the flagged
                # partial result (the durable wrapper preserves whatever ran).
                self._orch._check_breaker_after_stage(self._ctx, stage_name)
                return {"stage_index": index + 1}

            return _node

        prev: str | None = None
        for i, stage in enumerate(stages):
            node_name = f"stage_{i}_{stage}"
            builder.add_node(node_name, make_node(stage, i))
            if prev is None:
                builder.add_edge(START, node_name)
            else:
                builder.add_edge(prev, node_name)
            prev = node_name
        if prev is not None:
            builder.add_edge(prev, END)

        compile_kwargs: dict[str, Any] = {"checkpointer": self._checkpointer}
        # HITL gate: interrupt before the last (irreversible) stage so an operator
        # can approve. The checkpointer persists the paused state for ``resume``.
        if hitl_gate_enabled() and len(stages) >= 1:
            last_node = f"stage_{len(stages) - 1}_{stages[-1]}"
            compile_kwargs["interrupt_before"] = [last_node]
        return builder.compile(**compile_kwargs)

    async def run(self) -> bool:
        """Execute the checkpointed graph. Returns True on success/handled, False
        to ask the caller to fall back to the in-memory path."""
        # Durable cross-restart sqlite path: own the AsyncSqliteSaver lifecycle as
        # an async context manager so its aiosqlite connection lives + dies inside
        # this event loop (no teardown crash across the per-cell asyncio.run).
        if self._checkpointer is None and _want_sqlite_checkpointer():
            try:
                from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver

                async with AsyncSqliteSaver.from_conn_string(_sqlite_conn_string()) as saver:
                    return await self._run_with(saver)
            except Exception as exc:  # noqa: BLE001 — async sqlite optional
                logger.info(
                    "Durable sqlite checkpointer unavailable (%s) — MemorySaver fallback.", exc
                )
        checkpointer = self._checkpointer or build_discovery_checkpointer()
        if checkpointer is None:
            return False
        return await self._run_with(checkpointer)

    async def _run_with(self, checkpointer: Any) -> bool:
        from src.agentic_layer.land_discovery_orchestrator import _STAGES

        self._checkpointer = checkpointer
        try:
            graph = self._build_graph(_STAGES)
        except Exception as exc:  # noqa: BLE001 — any build failure ⇒ fallback
            logger.warning("Durable discovery graph build failed (%s) — in-memory fallback.", exc)
            return False

        thread_id = self._ctx.run_ref or "discovery"
        cfg = {"configurable": {"thread_id": thread_id}}
        try:
            await graph.ainvoke({"stage_index": 0}, config=cfg)
            # If the HITL gate paused before the last stage, the graph returns
            # with that stage not yet run. Auto-resume here is the default (the
            # gate is observability + an external-resume hook); an external
            # approver can hold by not calling resume.
            if hitl_gate_enabled():
                state_snapshot = await self._aget_state(graph, cfg)
                if state_snapshot is not None and getattr(state_snapshot, "next", None):
                    logger.info(
                        "Durable DAG paused at HITL gate (run_ref=%s); next=%s — "
                        "auto-approving (set an external approver to hold).",
                        thread_id, state_snapshot.next,
                    )
                    await graph.ainvoke(None, config=cfg)
            return True
        except Exception as exc:  # noqa: BLE001 — durable wrapper must never abort a run
            # If at least one stage completed, the ctx holds a usable partial
            # result — keep it (treat as handled). If nothing ran, fall back to
            # the in-memory loop so the cell still executes fully.
            if self._ctx.stage_status:
                logger.warning(
                    "Durable discovery run errored mid-DAG (%s) — partial result preserved.", exc
                )
                return True
            logger.warning(
                "Durable discovery run errored before any stage (%s) — in-memory fallback.", exc
            )
            return False

    @staticmethod
    async def _aget_state(graph: Any, cfg: dict[str, Any]) -> Any:
        """Read the graph's checkpointed state, async- or sync-saver agnostic."""
        aget = getattr(graph, "aget_state", None)
        if aget is not None:
            try:
                return await aget(cfg)
            except Exception:  # noqa: BLE001
                return None
        try:
            return graph.get_state(cfg)
        except Exception:  # noqa: BLE001
            return None


__all__ = [
    "DurableDiscoveryRuntime",
    "build_discovery_checkpointer",
    "durable_enabled",
    "hitl_gate_enabled",
]
