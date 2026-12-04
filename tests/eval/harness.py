"""Scenario-driven eval harness for the multi-agent orchestrator.

Each `Scenario` pins a question, a seeded KG, the supervisor's routing, the
specialists' canned tool plans, and the grounding we expect. `run_scenario` runs
the **real** `ConversationOrchestrator` (routing → specialist tool loop →
findings → synthesis) with mocked models, and returns what actually happened so
tests can assert:

- **routing/tool selection** — the expected `tool_call`s fired,
- **grounding** — the synthesis received the expected facts in its findings,
- **no hallucination** — the synthesis received ONLY tool findings (the probe
  records exactly what it was given), so the answer can't be invented from
  nowhere.

Everything is offline + deterministic (no LLMs, no network).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from src.agentic_layer.assistant.agent import AssistantPlan
from src.agentic_layer.assistant.orchestrator import ConversationOrchestrator, SupervisorDecision
from src.agentic_layer.assistant.specialists import SPECIALISTS, SpecialistAgent
from src.agentic_layer.assistant.tools import AssistantTools
from src.agentic_layer.schemas.knowledge_graph import KGEntity, derive_entity_id
from src.agentic_layer.services.kg_store import KGStore


@dataclass(frozen=True)
class Scenario:
    name: str
    question: str
    seed: list[dict[str, Any]]
    route: list[str]  # specialist names in order; 'final' is appended automatically
    plans: dict[str, list[AssistantPlan]]  # canned plans per specialist
    expect_tools: set[str]
    expect_grounding: list[str]  # substrings expected in the findings given to synthesis


@dataclass
class EvalResult:
    tools_called: list[str]
    findings_seen: str
    answer: str
    events: list[dict[str, Any]] = field(default_factory=list)

    def grounded_in(self, needle: str) -> bool:
        return needle.lower() in self.findings_seen.lower()


class _Supervisor:
    def __init__(self, decisions: list[SupervisorDecision]) -> None:
        self._d = decisions
        self.calls = 0

    def with_structured_output(self, _s: Any) -> _Supervisor:
        return self

    def invoke(self, _m: Any) -> SupervisorDecision:
        d = self._d[min(self.calls, len(self._d) - 1)]
        self.calls += 1
        return d


class _Planner:
    def __init__(self, plans: list[AssistantPlan]) -> None:
        self._plans = plans
        self.calls = 0

    def with_structured_output(self, _s: Any) -> _Planner:
        return self

    def invoke(self, _m: Any) -> AssistantPlan:
        p = self._plans[min(self.calls, len(self._plans) - 1)]
        self.calls += 1
        return p


class _GroundingProbe:
    """A synth that records exactly the findings it was handed (the last message's
    content) and returns a deterministic answer — so we can assert grounding +
    that nothing beyond tool output reached the writer."""

    def __init__(self) -> None:
        self.findings_seen = ""

    def invoke(self, messages: list[Any]) -> Any:
        import types

        self.findings_seen = str(getattr(messages[-1], "content", ""))
        return types.SimpleNamespace(content="[grounded answer]")


def _seed_store(tmp_path: Path, seed: list[dict[str, Any]]) -> KGStore:
    store = KGStore(store_path=tmp_path / "eval_kg.json")
    for e in seed:
        store.upsert_entity(
            KGEntity(
                entity_id=derive_entity_id(
                    country_iso2=e["country_iso2"], canonical_name=e["canonical_name"]
                ),
                canonical_name=e["canonical_name"],
                entity_type=e.get("entity_type", "company"),
                country_iso2=e["country_iso2"],
                # `asset_class` is the land-domain field; `investment_score` is
                # carried in the stable `land_relevance_score` scalar slot.
                asset_class=e.get("asset_class"),
                first_seen_run_ref="eval",
                land_relevance_score=e.get("investment_score", 0.7),
            ),
            run_ref="eval",
        )
    return store


def run_scenario(scenario: Scenario, tmp_path: Path) -> EvalResult:
    tools = AssistantTools(kg_store=_seed_store(tmp_path, scenario.seed))
    decisions = [SupervisorDecision(next_agent=name, instruction=scenario.question) for name in scenario.route]
    decisions.append(SupervisorDecision(next_agent="final"))
    agents = {
        name: SpecialistAgent(SPECIALISTS[name], tools=tools, planner=_Planner(scenario.plans[name]))
        for name in scenario.route
    }
    probe = _GroundingProbe()
    orch = ConversationOrchestrator(
        tools=tools,
        supervisor=_Supervisor(decisions),
        synthesizer=probe,
        specialist_agents=agents,
    )
    events = list(orch.stream([{"role": "user", "content": scenario.question}]))
    tools_called = [e["tool"] for e in events if e.get("type") == "tool_call"]
    answer = "".join(e["text"] for e in events if e.get("type") == "token")
    return EvalResult(
        tools_called=tools_called, findings_seen=probe.findings_seen, answer=answer, events=events
    )


__all__ = ["Scenario", "EvalResult", "run_scenario"]
