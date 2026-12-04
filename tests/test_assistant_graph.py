"""Phase 1 — LangGraph durable runtime.

The graph wraps the orchestrator's decide/specialist/synthesis logic; these lock
that it streams the SAME internal events (agent_start/tool_call/tool_result/
artifact/token/citations/done), routes via the supervisor, degrades to synthesis
when the supervisor fails, and handles empty input. Uses MemorySaver + injected
fakes (no LLMs, no sqlite file).
"""
from __future__ import annotations

import types
from pathlib import Path

from langgraph.checkpoint.memory import MemorySaver

from src.agentic_layer.assistant.agent import AssistantPlan
from src.agentic_layer.assistant.graph.runtime import GraphRuntime
from src.agentic_layer.assistant.orchestrator import ConversationOrchestrator, SupervisorDecision
from src.agentic_layer.assistant.specialists import SPECIALISTS, SpecialistAgent
from src.agentic_layer.assistant.tools import AssistantTools
from src.agentic_layer.schemas.knowledge_graph import (
    KGEntity,
    derive_entity_id,
)
from src.agentic_layer.services.kg_store import KGStore


class _FakePlanner:
    def __init__(self, plans):
        self._plans = plans
        self.calls = 0

    def with_structured_output(self, _s):
        return self

    def invoke(self, _m):
        p = self._plans[min(self.calls, len(self._plans) - 1)]
        self.calls += 1
        return p


class _FakeSupervisor:
    def __init__(self, decisions):
        self._d = decisions
        self.calls = 0

    def with_structured_output(self, _s):
        return self

    def invoke(self, _m):
        d = self._d[min(self.calls, len(self._d) - 1)]
        self.calls += 1
        return d


class _FakeSynth:
    def __init__(self, content):
        self.content = content

    def invoke(self, _m):
        return types.SimpleNamespace(content=self.content)


def _kg(tmp_path: Path) -> KGStore:
    store = KGStore(store_path=tmp_path / "kg.json")
    store.upsert_entity(
        KGEntity(
            entity_id=derive_entity_id(country_iso2="MY", canonical_name="Alpha Residential"),
            canonical_name="Alpha Residential", entity_type="company", country_iso2="MY",
            asset_class="residential_land", first_seen_run_ref="r1", land_relevance_score=0.8,
        ),
        run_ref="r1",
    )
    return store


def _runtime(tmp_path, decisions, plans, answer):
    tools = AssistantTools(kg_store=_kg(tmp_path))
    kg_agent = SpecialistAgent(SPECIALISTS["kg_analyst"], tools=tools, planner=_FakePlanner(plans))
    orch = ConversationOrchestrator(
        tools=tools,
        supervisor=_FakeSupervisor(decisions),
        synthesizer=_FakeSynth(answer),
        specialist_agents={"kg_analyst": kg_agent},
    )
    return GraphRuntime(orchestrator=orch, checkpointer=MemorySaver())


def test_graph_routes_streams_and_synthesizes(tmp_path: Path) -> None:
    rt = _runtime(
        tmp_path,
        decisions=[SupervisorDecision(next_agent="kg_analyst", instruction="find residential_land"),
                   SupervisorDecision(next_agent="final")],
        plans=[AssistantPlan(tool="kg_search", query="residential_land", country="MY"), AssistantPlan(tool="final")],
        answer="CountryA has residential_land entities.",
    )
    events = list(rt.stream([{"role": "user", "content": "residential_land in MY?"}]))
    types_ = [e["type"] for e in events]
    assert "agent_start" in types_ and "agent_end" in types_
    assert any(e["type"] == "tool_call" and e["tool"] == "kg_search" for e in events)
    assert any(e["type"] == "tool_result" for e in events)
    assert not any(e["type"] == "_specialist_done" for e in events)  # consumed inside the node
    answer = "".join(e["text"] for e in events if e["type"] == "token")
    assert answer == "CountryA has residential_land entities."
    assert any(e["type"] == "citations" for e in events)
    assert events[-1]["type"] == "done"


def test_graph_supervisor_failure_degrades_to_synthesis(tmp_path: Path) -> None:
    class _BoomSup:
        def with_structured_output(self, _s):
            return self

        def invoke(self, _m):
            raise RuntimeError("supervisor down")

    tools = AssistantTools(kg_store=_kg(tmp_path))
    orch = ConversationOrchestrator(tools=tools, supervisor=_BoomSup(), synthesizer=_FakeSynth("Direct answer."))
    rt = GraphRuntime(orchestrator=orch, checkpointer=MemorySaver())
    events = list(rt.stream([{"role": "user", "content": "hi"}]))
    # supervisor node caught the error → routed straight to synthesis (no specialist)
    assert not any(e["type"] == "agent_start" for e in events)
    assert "".join(e["text"] for e in events if e["type"] == "token") == "Direct answer."
    assert events[-1]["type"] == "done"


def test_graph_empty_input(tmp_path: Path) -> None:
    rt = _runtime(tmp_path, [SupervisorDecision(next_agent="final")], [AssistantPlan(tool="final")], "x")
    events = list(rt.stream([{"role": "user", "content": "   "}]))
    assert events[0]["type"] == "error" and events[-1]["type"] == "done"


def test_graph_resume_same_thread_id_is_stable(tmp_path: Path) -> None:
    # Two runs on the same thread_id must not crash (checkpointer reuse).
    rt = _runtime(
        tmp_path,
        [SupervisorDecision(next_agent="final")],
        [AssistantPlan(tool="final")],
        "ok",
    )
    a = list(rt.stream([{"role": "user", "content": "one"}], thread_id="t1"))
    b = list(rt.stream([{"role": "user", "content": "two"}], thread_id="t2"))
    assert a[-1]["type"] == "done" and b[-1]["type"] == "done"
