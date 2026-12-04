"""Hierarchical swarm orchestrator — Planner Master → Sub-Planners → Agents.

Offline (injected fakes, real registry + tmp KG). Locks: the master selects
workflows, sub-planners emit steps, the plan is streamed with per-step model +
complexity, execution is step-by-step (workflow_start/step_start/step_result/
workflow_end bracket the agent's tool calls), high-complexity steps resolve to
Claude Opus while normal steps stay on DeepSeek V4 Pro, and planning failure /
empty plan / empty input all degrade or terminate cleanly.
"""
from __future__ import annotations

import types
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from src.agentic_layer.assistant.swarm import SwarmOrchestrator
from src.agentic_layer.assistant.swarm.schemas import (
    StepSpec,
    WorkflowChoice,
    WorkflowPlan,
    WorkflowSelection,
)
from src.agentic_layer.assistant.tools import AssistantTools
from src.agentic_layer.services.kg_store import KGStore


class _FakeMaster:
    def __init__(self, selection: WorkflowSelection) -> None:
        self._selection = selection

    def select(self, _messages: list[dict[str, Any]]) -> WorkflowSelection:
        return self._selection


class _BoomMaster:
    def select(self, _messages: list[dict[str, Any]]) -> WorkflowSelection:
        raise RuntimeError("master down")


class _FakeSubPlanner:
    def __init__(self, plan: WorkflowPlan) -> None:
        self._plan = plan

    def plan(self, _messages: list[dict[str, Any]], _strategy: str = "") -> WorkflowPlan:
        return self._plan


class _FakeWorker:
    def __init__(self, model_label: str, events: list[dict[str, Any]], observations: list[str]) -> None:
        self.model_label = model_label
        self._events = events
        self._observations = observations

    def stream(self, _messages: list[dict[str, Any]], _objective: str) -> Iterator[dict[str, Any]]:
        yield from self._events
        yield {"type": "_agent_done", "observations": self._observations, "artifacts": [], "citations": []}


class _FakeSynth:
    def __init__(self, content: str = "Answer.") -> None:
        self.content = content

    def invoke(self, _messages: list[Any]) -> Any:
        return types.SimpleNamespace(content=self.content)


def _tools(tmp_path: Path) -> AssistantTools:
    return AssistantTools(kg_store=KGStore(store_path=tmp_path / "kg.json"))


def test_swarm_master_subplanners_steps_synthesis(tmp_path: Path) -> None:
    selection = WorkflowSelection(
        strategy="Find CountryA industrial land then size it.",
        workflows=[
            WorkflowChoice(workflow="knowledge_discovery", rationale="locate sites"),
            WorkflowChoice(workflow="techno_economic", rationale="simulate yield"),
        ],
    )
    sub_planners = {
        "knowledge_discovery": _FakeSubPlanner(
            WorkflowPlan(steps=[StepSpec(agent="kg_search_analyst", objective="find MY industrial land", complexity="normal")])
        ),
        "techno_economic": _FakeSubPlanner(
            WorkflowPlan(steps=[StepSpec(agent="asset_sim_engineer", objective="simulate blend", complexity="normal")])
        ),
    }
    workers = {
        "kg_search_analyst": _FakeWorker(
            "DeepSeek (deepseek-v4-pro)",
            [{"type": "tool_call", "tool": "kg_search", "input": {}},
             {"type": "tool_result", "tool": "kg_search", "summary": "found 3"}],
            ["[kg_search_analyst] kg_search → 3 entities"],
        ),
        "asset_sim_engineer": _FakeWorker(
            "DeepSeek (deepseek-v4-pro)",
            [{"type": "tool_call", "tool": "simulate_blend", "input": {}},
             {"type": "tool_result", "tool": "simulate_blend", "summary": "yield 16.5"}],
            ["[asset_sim_engineer] simulate_blend → yield 16.5"],
        ),
    }
    orch = SwarmOrchestrator(
        tools=_tools(tmp_path), master=_FakeMaster(selection),
        sub_planners=sub_planners, agent_workers=workers, synthesizer=_FakeSynth("Compared + simulated."),
    )
    events = list(orch.stream([{"role": "user", "content": "compare industrial land + simulate"}]))
    types_ = [e["type"] for e in events]

    assert events[0]["type"] == "plan"
    assert {w["workflow"] for w in events[0]["workflows"]} == {"knowledge_discovery", "techno_economic"}
    assert [s["agent"] for s in events[0]["steps"]] == ["kg_search_analyst", "asset_sim_engineer"]
    assert all(s["model"] == "deepseek-v4-pro" for s in events[0]["steps"])  # normal → DeepSeek

    assert types_.count("workflow_start") == 2 and types_.count("workflow_end") == 2
    assert types_.count("step_start") == 2 and types_.count("step_result") == 2
    assert any(e["type"] == "tool_call" and e["tool"] == "kg_search" for e in events)
    assert any(e["type"] == "tool_call" and e["tool"] == "simulate_blend" for e in events)
    assert not any(e["type"] == "_agent_done" for e in events)  # consumed by the orchestrator
    assert "".join(e["text"] for e in events if e["type"] == "token") == "Compared + simulated."
    assert events[-1]["type"] == "done"


def test_swarm_high_complexity_step_resolves_to_opus(tmp_path: Path) -> None:
    selection = WorkflowSelection(
        strategy="Write a memo.",
        workflows=[WorkflowChoice(workflow="synthesis_reporting", rationale="write")],
    )
    sub_planners = {
        "synthesis_reporting": _FakeSubPlanner(
            WorkflowPlan(steps=[StepSpec(agent="report_writer", objective="write memo", complexity="high")])
        )
    }
    workers = {"report_writer": _FakeWorker("Claude Opus 4.8", [], ["[report_writer] composed"])}
    orch = SwarmOrchestrator(
        tools=_tools(tmp_path), master=_FakeMaster(selection),
        sub_planners=sub_planners, agent_workers=workers, synthesizer=_FakeSynth(),
    )
    events = list(orch.stream([{"role": "user", "content": "memo"}]))
    plan = next(e for e in events if e["type"] == "plan")
    assert plan["steps"][0]["model"] == "claude-opus-4-8"  # high complexity → Opus
    assert plan["steps"][0]["complexity"] == "high"


def test_swarm_planner_failure_degrades(tmp_path: Path) -> None:
    orch = SwarmOrchestrator(tools=_tools(tmp_path), master=_BoomMaster(), synthesizer=_FakeSynth())
    events = list(orch.stream([{"role": "user", "content": "hello"}]))
    assert not any(e["type"] == "plan" for e in events)  # no swarm plan when master fails
    assert events[-1]["type"] == "done"


def test_swarm_empty_plan_degrades(tmp_path: Path) -> None:
    selection = WorkflowSelection(
        strategy="", workflows=[WorkflowChoice(workflow="knowledge_discovery")]
    )
    sub_planners = {"knowledge_discovery": _FakeSubPlanner(WorkflowPlan(steps=[]))}
    orch = SwarmOrchestrator(
        tools=_tools(tmp_path), master=_FakeMaster(selection),
        sub_planners=sub_planners, synthesizer=_FakeSynth(),
    )
    events = list(orch.stream([{"role": "user", "content": "hi"}]))
    assert not any(e["type"] == "plan" for e in events)
    assert events[-1]["type"] == "done"


def test_swarm_empty_input(tmp_path: Path) -> None:
    orch = SwarmOrchestrator(tools=_tools(tmp_path), master=_BoomMaster(), synthesizer=_FakeSynth())
    events = list(orch.stream([{"role": "user", "content": "   "}]))
    assert events[0]["type"] == "error" and events[-1]["type"] == "done"


def test_build_agent_selects_swarm(monkeypatch) -> None:
    monkeypatch.setenv("REOS_ASSISTANT_ORCHESTRATOR", "swarm")
    from src.api.assistant_service import _build_agent

    assert type(_build_agent("auto")).__name__ == "SwarmOrchestrator"
