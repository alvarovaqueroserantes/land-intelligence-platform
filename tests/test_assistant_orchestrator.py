"""Multi-agent orchestrator — supervisor routing, specialists, new artifact tools.

Injected fake supervisor/planner/synthesizer + a real in-memory KGStore, so the
routing + worker loops + tool dispatch run for real without LLMs or network.
"""
from __future__ import annotations

import sys
import types
from pathlib import Path

from src.agentic_layer.assistant.agent import AssistantPlan
from src.agentic_layer.assistant.orchestrator import (
    ConversationOrchestrator,
    SupervisorDecision,
)
from src.agentic_layer.assistant.specialists import SPECIALISTS, SpecialistAgent
from src.agentic_layer.assistant.tools import AssistantTools
from src.agentic_layer.schemas.knowledge_graph import (
    KGEdge,
    KGEntity,
    derive_edge_id,
    derive_entity_id,
)
from src.agentic_layer.services.kg_store import KGStore


# ── fakes ────────────────────────────────────────────────────────────────────
class _FakePlanner:
    def __init__(self, plans: list[AssistantPlan]) -> None:
        self._plans = plans
        self.calls = 0

    def with_structured_output(self, _schema: object) -> _FakePlanner:
        return self

    def invoke(self, _messages: object) -> AssistantPlan:
        plan = self._plans[min(self.calls, len(self._plans) - 1)]
        self.calls += 1
        return plan


class _FakeSupervisor:
    def __init__(self, decisions: list[SupervisorDecision]) -> None:
        self._d = decisions
        self.calls = 0

    def with_structured_output(self, _schema: object) -> _FakeSupervisor:
        return self

    def invoke(self, _messages: object) -> SupervisorDecision:
        d = self._d[min(self.calls, len(self._d) - 1)]
        self.calls += 1
        return d


class _FakeSynth:
    def __init__(self, content: str) -> None:
        self.content = content

    def invoke(self, _messages: object):
        return types.SimpleNamespace(content=self.content)


def _kg(tmp_path: Path) -> KGStore:
    store = KGStore(store_path=tmp_path / "kg.json")
    a = KGEntity(
        entity_id=derive_entity_id(country_iso2="MY", canonical_name="Alpha Industrial"),
        canonical_name="Alpha Industrial", entity_type="company", country_iso2="MY",
        asset_class="industrial_land", first_seen_run_ref="r1",
        latitude=3.1, longitude=101.6, land_relevance_score=0.8, volume_gdv_known=40.0,
    )
    b = KGEntity(
        entity_id=derive_entity_id(country_iso2="MY", canonical_name="Beta Industrial"),
        canonical_name="Beta Industrial", entity_type="company", country_iso2="MY",
        asset_class="industrial_land", first_seen_run_ref="r2",
    )
    store.upsert_entity(a, run_ref="r1")
    store.upsert_entity(b, run_ref="r2")
    store.upsert_edge(
        KGEdge(
            edge_id=derive_edge_id(
                subject_id=a.entity_id, predicate="ADJACENT_TO", object_id=b.entity_id
            ),
            subject_id=a.entity_id, predicate="ADJACENT_TO", object_id=b.entity_id,
            confidence=0.7, evidence_run_refs=["r2"],
        ),
        run_ref="r2",
    )
    return store


# ── specialists ──────────────────────────────────────────────────────────────
def test_specialist_streams_artifact_and_returns_done(tmp_path: Path) -> None:
    agent = SpecialistAgent(
        SPECIALISTS["kg_analyst"],
        tools=AssistantTools(kg_store=_kg(tmp_path)),
        planner=_FakePlanner([AssistantPlan(tool="kg_subgraph", assetClass="industrial_land"), AssistantPlan(tool="final")]),
    )
    events = list(agent.stream([{"role": "user", "content": "graph?"}], "show industrial-land graph"))
    assert any(e["type"] == "tool_call" and e["tool"] == "kg_subgraph" for e in events)
    assert any(e["type"] == "artifact" and e["artifact"]["type"] == "graph" for e in events)
    done = events[-1]
    assert done["type"] == "_specialist_done"
    assert done["artifacts"][0]["type"] == "graph"


def test_specialist_rejects_off_list_tool(tmp_path: Path) -> None:
    # research may only web_search/rag_retrieve — an off-list KG tool ends it.
    agent = SpecialistAgent(
        SPECIALISTS["research"],
        tools=AssistantTools(kg_store=_kg(tmp_path)),
        planner=_FakePlanner([AssistantPlan(tool="kg_subgraph", assetClass="industrial_land")]),
    )
    events = list(agent.stream([{"role": "user", "content": "x"}], "research"))
    assert not any(e["type"] == "tool_call" for e in events)
    assert events[-1]["type"] == "_specialist_done"


# ── orchestrator ─────────────────────────────────────────────────────────────
def test_orchestrator_routes_streams_and_synthesizes(tmp_path: Path) -> None:
    tools = AssistantTools(kg_store=_kg(tmp_path))
    kg_agent = SpecialistAgent(
        SPECIALISTS["kg_analyst"], tools=tools,
        planner=_FakePlanner([AssistantPlan(tool="kg_search", query="industrial", country="MY"), AssistantPlan(tool="final")]),
    )
    orch = ConversationOrchestrator(
        tools=tools,
        supervisor=_FakeSupervisor(
            [SupervisorDecision(next_agent="kg_analyst", instruction="find industrial land"), SupervisorDecision(next_agent="final")]
        ),
        synthesizer=_FakeSynth("CountryA has industrial-land entities."),
        specialist_agents={"kg_analyst": kg_agent},
    )
    events = list(orch.stream([{"role": "user", "content": "industrial land in MY?"}]))
    types = [e["type"] for e in events]
    assert "agent_start" in types and "agent_end" in types
    start = next(e for e in events if e["type"] == "agent_start")
    assert start["agent"] == "kg_analyst" and start["label"] == "KG Analyst"
    assert any(e["type"] == "tool_call" and e["tool"] == "kg_search" for e in events)
    assert not any(e["type"] == "_specialist_done" for e in events)  # consumed, not forwarded
    answer = "".join(e["text"] for e in events if e["type"] == "token")
    assert answer == "CountryA has industrial-land entities."
    assert any(e["type"] == "citations" for e in events)
    assert events[-1]["type"] == "done"


def test_orchestrator_degrades_to_single_agent(monkeypatch) -> None:
    import src.agentic_layer.assistant.orchestrator as orch_mod

    class _FakeSingle:
        def __init__(self, **_kw): ...
        def stream(self, _messages):
            yield {"type": "token", "text": "fallback"}
            yield {"type": "done"}

    monkeypatch.setattr(orch_mod, "PlatformAssistant", _FakeSingle)

    class _BoomSup:
        def with_structured_output(self, _s): return self
        def invoke(self, _m): raise RuntimeError("supervisor down")

    orch = ConversationOrchestrator(supervisor=_BoomSup(), synthesizer=_FakeSynth("x"))
    events = list(orch.stream([{"role": "user", "content": "hi"}]))
    assert "".join(e["text"] for e in events if e["type"] == "token") == "fallback"
    assert events[-1]["type"] == "done"


def test_orchestrator_empty_input(tmp_path: Path) -> None:
    orch = ConversationOrchestrator(
        supervisor=_FakeSupervisor([SupervisorDecision(next_agent="final")]),
        synthesizer=_FakeSynth("x"),
        tools=AssistantTools(kg_store=_kg(tmp_path)),
    )
    events = list(orch.stream([{"role": "user", "content": "   "}]))
    assert events[0]["type"] == "error" and events[-1]["type"] == "done"


# ── new artifact tools ───────────────────────────────────────────────────────
def test_entities_map_table_and_code_tools(tmp_path: Path) -> None:
    tools = AssistantTools(kg_store=_kg(tmp_path))

    m = tools.entities_map(asset_class="industrial_land")
    assert m["artifact"]["type"] == "map"
    assert any(p["lat"] == 3.1 and p["lon"] == 101.6 for p in m["artifact"]["points"])

    t = tools.compare_entities(country="MY")
    art = t["artifact"]
    assert art["type"] == "table"
    assert {c["key"] for c in art["columns"]} >= {"name", "country", "assetClass"}
    assert len(art["rows"]) == 2

    c = tools.kg_query_artifact(country="MY", asset_class="industrial_land", predicates=["ADJACENT_TO"])
    code = c["artifact"]
    assert code["type"] == "code" and code["language"] == "cypher"
    assert "ADJACENT_TO" in code["source"] and "MY" in code["source"]


def test_web_search_digest(monkeypatch) -> None:
    fake = types.ModuleType("ddgs")

    class _DDGS:
        def __enter__(self): return self
        def __exit__(self, *_a): return False
        def text(self, _q, max_results=5):
            return [{"title": "Servicing costs 2026", "href": "https://x.example", "body": "data"}]

    fake.DDGS = _DDGS  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "ddgs", fake)
    out = AssistantTools().web_search(query="land CountryA", k=3)
    assert out["artifact"] is None
    assert any(c["type"] == "web" and c["id"] == "https://x.example" for c in out["citations"])
