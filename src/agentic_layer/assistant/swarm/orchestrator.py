"""Hierarchical swarm orchestrator — Planner Master → Sub-Planners → Agents.

Flow: the Master selects workflow(s) → each engaged Sub-Planner emits ordered
steps (one agent per step, complexity-tagged) → the steps are merged and executed
**step by step** (each step = one agent; an agent may span consecutive steps), with
the **result shown after each step** → a final synthesis composes the grounded
answer. Per-step model is resolved dynamically (`model_policy`): DeepSeek V4 Pro by
default, Claude Opus 4.8 for high-complexity steps, explicit override wins.

Streaming events: `plan` (strategy + workflows + steps with model/complexity) ·
`workflow_start`/`workflow_end` · `step_start`/`step_result` · `thought` ·
`tool_call`/`tool_result` · `artifact` · `token` · `citations` · `done`/`error`.
Opt-in (`REOS_ASSISTANT_ORCHESTRATOR=swarm`); **degrades** to the supervisor
orchestrator when planning fails — chat never breaks.
"""

from __future__ import annotations

import logging
from collections.abc import Iterator
from typing import Any

from src.agentic_layer.assistant.agent import _dedupe_citations, stream_text
from src.agentic_layer.assistant.specialists import build_specialist_model
from src.agentic_layer.assistant.swarm.agent_worker import AgentWorker
from src.agentic_layer.assistant.swarm.master_planner import MasterPlanner
from src.agentic_layer.assistant.swarm.model_policy import effective_model_id, resolve_model
from src.agentic_layer.assistant.swarm.registry import get_registry
from src.agentic_layer.assistant.swarm.schemas import PlanStep
from src.agentic_layer.assistant.swarm.sub_planner import SubPlanner
from src.agentic_layer.assistant.tools import AssistantTools

logger = logging.getLogger(__name__)

MAX_WORKFLOWS = 4
MAX_STEPS_PER_WORKFLOW = 3
MAX_TOTAL_STEPS = 6

_SYNTH_SYSTEM = (
    "You are the Platform LandIntel platform assistant. Compose the final answer for "
    "the user — professional, precise, well-structured — grounded ONLY in the swarm's step "
    "findings below. Cite entities and sources by name. Refer to any chart/graph/map/table/"
    "report artifacts produced. Never invent facts, numbers, or capabilities."
)


class SwarmOrchestrator:
    """Planner Master + Sub-Planners + per-step Agent Workers + synthesis.
    Everything is injectable for tests; `stream()` yields the SSE event dicts."""

    def __init__(
        self,
        *,
        provider: str = "auto",
        tools: AssistantTools | None = None,
        master: Any | None = None,
        sub_planners: dict[str, Any] | None = None,
        agent_workers: dict[str, AgentWorker] | None = None,
        synthesizer: Any | None = None,
    ) -> None:
        self.provider = provider
        self.tools = tools or AssistantTools()
        self._master = master or MasterPlanner(provider=provider)
        self._sub_planners = sub_planners
        self._agent_workers = agent_workers
        self._synth = synthesizer

    # builders ----------------------------------------------------------------
    def _sub_planner(self, workflow: Any) -> Any:
        if self._sub_planners and workflow.name in self._sub_planners:
            return self._sub_planners[workflow.name]
        return SubPlanner(workflow, provider=self.provider)

    def _worker(self, agent: Any, complexity: str) -> AgentWorker:
        if self._agent_workers and agent.name in self._agent_workers:
            return self._agent_workers[agent.name]
        tm = resolve_model(agent, complexity)
        return AgentWorker(agent, tools=self.tools, model=tm.model, model_label=tm.label)

    def _synth_model(self) -> Any:
        if self._synth is None:
            self._synth, _ = build_specialist_model("synthesis", self.provider, temperature=0.3)
        return self._synth

    def _synth_messages(self, messages: list[dict[str, Any]], scratchpad: list[str]) -> list[Any]:
        from langchain_core.messages import HumanMessage, SystemMessage

        from src.agentic_layer.assistant.agent import PlatformAssistant

        convo = PlatformAssistant._conversation_text(messages)
        findings = "\n\n".join(scratchpad) if scratchpad else "(no findings — answer from the conversation)"
        human = f"Step findings:\n{findings}\n\nConversation:\n{convo}\n\nWrite the answer now."
        return [SystemMessage(content=_SYNTH_SYSTEM), HumanMessage(content=human)]

    def _degrade(self, messages: list[dict[str, Any]]) -> Iterator[dict[str, Any]]:
        from src.agentic_layer.assistant.orchestrator import ConversationOrchestrator

        yield from ConversationOrchestrator(provider=self.provider, tools=self.tools).stream(messages)

    # plan --------------------------------------------------------------------
    def _build_steps(
        self, messages: list[dict[str, Any]]
    ) -> tuple[str, list[Any], list[PlanStep], dict[str, str]]:
        reg = get_registry()
        selection = self._master.select(messages)
        rationale_by_wf = {c.workflow: c.rationale for c in (selection.workflows or [])}
        workflows = []
        for choice in (selection.workflows or [])[:MAX_WORKFLOWS]:
            wf = reg.workflow(choice.workflow)
            if wf is not None and wf not in workflows:
                workflows.append(wf)

        # Gather each workflow's valid steps first, then merge under the total
        # budget so EVERY selected workflow contributes ≥1 step (round-robin select,
        # then re-group by workflow order). Without this a 4-workflow plan could
        # spend the budget on gathering and never reach the synthesis/writer step.
        per_wf: list[tuple[Any, list[Any]]] = []
        for wf in workflows:
            try:
                wp = self._sub_planner(wf).plan(messages, selection.strategy)
            except Exception as exc:  # noqa: BLE001 — skip a failed sub-planner
                logger.warning("Sub-planner %s failed: %s", wf.name, exc)
                continue
            valid = [
                spec for spec in (wp.steps or [])[:MAX_STEPS_PER_WORKFLOW]
                if reg.agent(spec.agent) is not None and reg.agent(spec.agent).workflow == wf.name
            ]
            if valid:
                per_wf.append((wf, valid))

        selected: list[tuple[int, int, Any, Any]] = []  # (wf_order, within_idx, wf, spec)
        depth = 0
        while len(selected) < MAX_TOTAL_STEPS and any(depth < len(v) for _, v in per_wf):
            for wf_order, (wf, valid) in enumerate(per_wf):
                if depth < len(valid) and len(selected) < MAX_TOTAL_STEPS:
                    selected.append((wf_order, depth, wf, valid[depth]))
            depth += 1
        selected.sort(key=lambda t: (t[0], t[1]))  # regroup by workflow order

        steps = [
            PlanStep(id=f"step-{i + 1}", workflow=wf.name, agent=spec.agent,
                     objective=spec.objective, complexity=(spec.complexity or "normal"))
            for i, (_, _, wf, spec) in enumerate(selected)
        ]
        return selection.strategy, workflows, steps, rationale_by_wf

    # main --------------------------------------------------------------------
    def stream(self, messages: list[dict[str, Any]]) -> Iterator[dict[str, Any]]:
        if not messages or not any(str(m.get("content") or "").strip() for m in messages):
            yield {"type": "error", "message": "Empty message."}
            yield {"type": "done"}
            return

        reg = get_registry()
        try:
            strategy, workflows, steps, rationales = self._build_steps(messages)
        except Exception as exc:  # noqa: BLE001 — planning failed → degrade
            logger.warning("Swarm planning failed (%s); degrading to supervisor orchestrator.", exc)
            yield from self._degrade(messages)
            return
        if not steps:
            logger.info("Swarm produced no steps; degrading.")
            yield from self._degrade(messages)
            return

        yield {
            "type": "plan",
            "strategy": strategy,
            "workflows": [{"workflow": w.name, "label": w.label,
                           "rationale": rationales.get(w.name, "")} for w in workflows],
            "steps": [
                {"id": s.id, "workflow": s.workflow, "agent": s.agent,
                 "label": (reg.agent(s.agent).label if reg.agent(s.agent) else s.agent),
                 "objective": s.objective, "complexity": s.complexity,
                 "model": effective_model_id(reg.agent(s.agent), s.complexity)}
                for s in steps if reg.agent(s.agent)
            ],
        }

        scratchpad: list[str] = []
        citations: list[dict[str, Any]] = []
        current_wf: str | None = None
        try:
            for step in steps:
                agent = reg.agent(step.agent)
                if agent is None:
                    continue
                if step.workflow != current_wf:
                    if current_wf is not None:
                        yield {"type": "workflow_end", "workflow": current_wf}
                    wf = reg.workflow(step.workflow)
                    yield {"type": "workflow_start", "workflow": step.workflow,
                           "label": (wf.label if wf else step.workflow)}
                    current_wf = step.workflow

                worker = self._worker(agent, step.complexity)
                yield {
                    "type": "step_start", "id": step.id, "workflow": step.workflow,
                    "agent": agent.name, "label": agent.label, "objective": step.objective,
                    "complexity": step.complexity, "model": worker.model_label,
                }
                step_artifacts: list[dict[str, Any]] = []
                for ev in worker.stream(messages, step.objective):
                    if ev.get("type") == "_agent_done":
                        scratchpad.extend(ev.get("observations") or [])
                        citations.extend(ev.get("citations") or [])
                        step_artifacts = ev.get("artifacts") or []
                    else:
                        yield ev
                summary = next((o.split("\n", 1)[0] for o in reversed(scratchpad)), "done")
                yield {"type": "step_result", "id": step.id, "summary": summary, "artifacts": step_artifacts}

            if current_wf is not None:
                yield {"type": "workflow_end", "workflow": current_wf}

            for delta in stream_text(self._synth_model(), self._synth_messages(messages, scratchpad)):
                yield {"type": "token", "text": delta}
            if citations:
                yield {"type": "citations", "citations": _dedupe_citations(citations)}
            yield {"type": "done"}
        except Exception as exc:  # noqa: BLE001 — never leak a 500 mid-stream
            logger.exception("Swarm stream failed")
            yield {"type": "error", "message": str(exc)}
            yield {"type": "done"}


__all__ = ["SwarmOrchestrator"]
