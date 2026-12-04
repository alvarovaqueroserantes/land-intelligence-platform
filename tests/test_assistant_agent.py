"""Platform Assistant — agent loop + tools + SSE framing.

Exercises the structured-output ReAct loop with an injected fake planner
(returns canned `AssistantPlan` steps) + fake synthesizer, against a real
in-memory JSON `KGStore` (so the KG tools run for real without the singleton).
"""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

from src.agentic_layer.assistant.agent import AssistantPlan, PlatformAssistant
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
    """Returns a queued list of AssistantPlan steps (last step repeats)."""

    def __init__(self, plans: list[AssistantPlan]) -> None:
        self._plans = plans
        self.calls = 0

    def with_structured_output(self, _schema: object) -> _FakePlanner:
        return self

    def invoke(self, _messages: object) -> AssistantPlan:
        plan = self._plans[min(self.calls, len(self._plans) - 1)]
        self.calls += 1
        return plan


class _RaisingPlanner:
    def with_structured_output(self, _schema: object) -> _RaisingPlanner:
        return self

    def invoke(self, _messages: object) -> AssistantPlan:
        raise RuntimeError("planner boom")


class _FakeSynth:
    def __init__(self, content: str) -> None:
        self.content = content
        self.calls = 0

    def invoke(self, _messages: object) -> SimpleNamespace:
        self.calls += 1
        return SimpleNamespace(content=self.content)


class _FakeKB:
    def retrieve_passages(self, query: str, *, k: int = 5) -> list[dict]:
        return [{"doc_id": "land_yields.md", "content": f"Industrial parcels yield GDV. q={query}"}]


def _kg(tmp_path: Path) -> KGStore:
    store = KGStore(store_path=tmp_path / "kg.json")
    a = KGEntity(
        entity_id=derive_entity_id(country_iso2="MY", canonical_name="Alpha Industrial"),
        canonical_name="Alpha Industrial", entity_type="company", country_iso2="MY",
        asset_class="industrial_land", first_seen_run_ref="20260101T000000Z",
        latitude=3.1, longitude=101.6, land_relevance_score=0.8,
    )
    b = KGEntity(
        entity_id=derive_entity_id(country_iso2="MY", canonical_name="Beta Industrial"),
        canonical_name="Beta Industrial", entity_type="company", country_iso2="MY",
        asset_class="industrial_land", first_seen_run_ref="20260201T000000Z",
    )
    store.upsert_entity(a, run_ref="20260101T000000Z")
    store.upsert_entity(b, run_ref="20260201T000000Z")
    store.upsert_edge(
        KGEdge(
            edge_id=derive_edge_id(
                subject_id=a.entity_id, predicate="ADJACENT_TO", object_id=b.entity_id
            ),
            subject_id=a.entity_id, predicate="ADJACENT_TO", object_id=b.entity_id,
            confidence=0.7, evidence_run_refs=["20260201T000000Z"],
        ),
        run_ref="20260201T000000Z",
    )
    return store


def _agent(tmp_path: Path, plans: list[AssistantPlan], answer: str) -> tuple[PlatformAssistant, _FakeSynth]:
    tools = AssistantTools(
        kg_store=_kg(tmp_path),
        knowledge_base=_FakeKB(),
        insights_fn=lambda limit=1: {
            "enabled": True, "mode": "shadow", "assetClasses": ["residential_land"], "cycleCount": 2,
            "latest": {"desksRun": 3, "cellsTotal": 4, "spentUsdToday": 1.2, "budgetRemainingUnits": 999},
        },
    )
    synth = _FakeSynth(answer)
    agent = PlatformAssistant(tools=tools, planner=_FakePlanner(plans), synthesizer=synth)
    return agent, synth


# ── agent loop ─────────────────────────────────────────────────────────────
def test_grounds_with_kg_search_then_answers(tmp_path: Path) -> None:
    agent, synth = _agent(
        tmp_path,
        [AssistantPlan(tool="kg_search", query="industrial", country="MY", thought="search"),
         AssistantPlan(tool="final", thought="answer")],
        "CountryA has two industrial-land entities.",
    )
    events = list(agent.stream([{"role": "user", "content": "industrial land in CountryA?"}]))
    types = [e["type"] for e in events]
    assert "tool_call" in types and "tool_result" in types
    tool_call = next(e for e in events if e["type"] == "tool_call")
    assert tool_call["tool"] == "kg_search"
    answer = "".join(e["text"] for e in events if e["type"] == "token")
    assert answer == "CountryA has two industrial-land entities."
    citations = next(e for e in events if e["type"] == "citations")["citations"]
    assert any(c["type"] == "entity" for c in citations)  # kg_search cited entities
    assert events[-1]["type"] == "done"
    assert synth.calls == 1


def test_emits_chart_artifact(tmp_path: Path) -> None:
    agent, _ = _agent(
        tmp_path,
        [AssistantPlan(tool="chart_kg_distribution", dimension="country"),
         AssistantPlan(tool="final")],
        "See the chart.",
    )
    events = list(agent.stream([{"role": "user", "content": "distribution?"}]))
    artifact = next(e for e in events if e["type"] == "artifact")["artifact"]
    assert artifact["type"] == "chart" and artifact["chartKind"] == "bar"
    assert any(p["label"] == "MY" and p["value"] == 2 for p in artifact["series"])


def test_emits_graph_artifact(tmp_path: Path) -> None:
    agent, _ = _agent(
        tmp_path,
        [AssistantPlan(tool="kg_subgraph", assetClass="industrial_land"), AssistantPlan(tool="final")],
        "Here is the graph.",
    )
    events = list(agent.stream([{"role": "user", "content": "show the graph"}]))
    artifact = next(e for e in events if e["type"] == "artifact")["artifact"]
    assert artifact["type"] == "graph"
    assert len(artifact["nodes"]) == 2 and len(artifact["links"]) == 1


def test_rag_retrieve_citations(tmp_path: Path) -> None:
    agent, _ = _agent(
        tmp_path,
        [AssistantPlan(tool="rag_retrieve", query="land yield", k=3), AssistantPlan(tool="final")],
        "Per the KB, industrial parcels yield GDV.",
    )
    events = list(agent.stream([{"role": "user", "content": "yields?"}]))
    citations = next(e for e in events if e["type"] == "citations")["citations"]
    assert any(c["type"] == "passage" and c["id"] == "land_yields.md" for c in citations)


def test_direct_answer_no_tools(tmp_path: Path) -> None:
    agent, synth = _agent(tmp_path, [AssistantPlan(tool="final", thought="greet")], "Hello! I can help.")
    events = list(agent.stream([{"role": "user", "content": "hi"}]))
    assert not any(e["type"] == "tool_call" for e in events)
    assert "".join(e["text"] for e in events if e["type"] == "token") == "Hello! I can help."
    assert synth.calls == 1


def test_planner_failure_degrades_to_synthesis(tmp_path: Path) -> None:
    tools = AssistantTools(kg_store=_kg(tmp_path))
    agent = PlatformAssistant(tools=tools, planner=_RaisingPlanner(), synthesizer=_FakeSynth("Graceful answer."))
    events = list(agent.stream([{"role": "user", "content": "hi"}]))
    assert "".join(e["text"] for e in events if e["type"] == "token") == "Graceful answer."
    assert events[-1]["type"] == "done"
    assert not any(e["type"] == "error" for e in events)


def test_empty_message_is_handled(tmp_path: Path) -> None:
    agent, _ = _agent(tmp_path, [AssistantPlan(tool="final")], "x")
    events = list(agent.stream([{"role": "user", "content": "   "}]))
    assert events[0]["type"] == "error" and events[-1]["type"] == "done"


# ── tools (direct) ───────────────────────────────────────────────────────────
def test_compose_report_artifact() -> None:
    out = AssistantTools().compose_report(
        title="Region A memo", sections=[{"heading": "Summary", "body": "Strong basin."}, {}]
    )
    art = out["artifact"]
    assert art["type"] == "report" and art["title"] == "Region A memo"
    assert art["sections"] == [{"heading": "Summary", "body": "Strong basin."}]  # blank section dropped


def test_swarm_status_tool(tmp_path: Path) -> None:
    tools = AssistantTools(
        insights_fn=lambda limit=1: {"enabled": True, "mode": "live", "assetClasses": ["residential_land"], "cycleCount": 5, "latest": {}}
    )
    out = tools.swarm_status()
    assert "mode=live" in out["observation"] and "cycles=5" in out["observation"]


# ── SSE framing ────────────────────────────────────────────────────────────
def test_stream_assistant_sse_framing(monkeypatch) -> None:
    import src.agentic_layer.assistant as assistant_pkg

    class _FakeAgent:
        def __init__(self, **_kw: object) -> None: ...
        def stream(self, _messages: object):
            yield {"type": "token", "text": "hi"}
            yield {"type": "done"}

    monkeypatch.setattr(assistant_pkg, "PlatformAssistant", _FakeAgent)
    # Single-agent ("fast") path + no persistence, so this asserts pure SSE framing
    # of the agent's events (the orchestrator + conversation store are tested apart).
    monkeypatch.setenv("REOS_ASSISTANT_ORCHESTRATOR", "0")
    from src.api.assistant_service import stream_assistant

    frames = list(stream_assistant([{"role": "user", "content": "x"}], provider="claude", persist=False))
    assert all(f.startswith(b"data: ") and f.endswith(b"\n\n") for f in frames)
    decoded = [json.loads(f[len(b"data: ") : -2]) for f in frames]
    assert decoded[0] == {"type": "token", "text": "hi"} and decoded[-1] == {"type": "done"}
