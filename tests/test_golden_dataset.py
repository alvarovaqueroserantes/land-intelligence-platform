"""CI guard for the swarm golden dataset (offline, no LLMs).

Validates that every golden case is well-formed AND references only real
workflows / agents / tools / models from the live registry — so the golden set
can't silently rot as the platform evolves. The *scored* live eval runs via
`scripts/run_golden_eval.py` (real models).
"""
from __future__ import annotations

from typing import get_args

from src.agentic_layer.assistant.agent import ToolName
from src.agentic_layer.assistant.swarm import get_registry
from src.agentic_layer.assistant.swarm.model_policy import AVAILABLE_MODELS
from tests.eval.golden.runner import CaseMetrics, load_dataset, run_case


def test_dataset_loads_with_cases_and_thresholds() -> None:
    d = load_dataset()
    assert d["cases"], "golden dataset has no cases"
    for key in ("workflow_recall", "tool_recall", "grounding_score", "judge_correlation"):
        assert key in d["thresholds"]


def test_case_ids_unique() -> None:
    ids = [c["id"] for c in load_dataset()["cases"]]
    assert len(ids) == len(set(ids))


def test_every_case_references_real_registry() -> None:
    reg = get_registry()
    wf_names = {w.name for w in reg.workflows}
    agent_names = {a.name for a in reg.all_agents()}
    valid_tools = set(get_args(ToolName)) - {"final"}
    valid_models = set(AVAILABLE_MODELS)

    for c in load_dataset()["cases"]:
        assert c.get("id") and c.get("query"), f"{c.get('id')}: missing id/query"
        exp = c.get("expected") or {}
        assert exp.get("workflows"), f"{c['id']}: no expected workflows"
        assert set(exp["workflows"]) <= wf_names, f"{c['id']}: unknown workflow(s)"
        assert set(exp.get("agents", [])) <= agent_names, f"{c['id']}: unknown agent(s)"
        assert set(exp.get("tools", [])) <= valid_tools, f"{c['id']}: unknown tool(s)"
        assert set(exp.get("models_any", [])) <= valid_models, f"{c['id']}: unknown model(s)"


def test_coverage_spans_all_workflows() -> None:
    """The golden set should exercise every workflow at least once."""
    reg = get_registry()
    covered: set[str] = set()
    for c in load_dataset()["cases"]:
        covered |= set(c["expected"]["workflows"])
    assert covered == {w.name for w in reg.workflows}, f"workflows not covered: {covered}"


def test_runner_scores_a_mocked_case() -> None:
    """The scoring logic works end-to-end against a fake orchestrator (no LLMs)."""

    class _FakeOrch:
        def stream(self, _messages):
            yield {"type": "plan", "strategy": "x",
                   "workflows": [{"workflow": "knowledge_discovery"}],
                   "steps": [{"agent": "kg_search_analyst", "complexity": "normal", "model": "deepseek-v4-pro"}]}
            yield {"type": "step_start", "id": "step-1", "agent": "kg_search_analyst"}
            yield {"type": "tool_call", "tool": "kg_search", "input": {}}
            yield {"type": "tool_result", "tool": "kg_search", "summary": "3 entities"}
            yield {"type": "step_result", "id": "step-1", "summary": "3 entities", "artifacts": []}
            yield {"type": "token", "text": "CountryA has residential_land sites."}
            yield {"type": "done"}

    case = {
        "id": "t", "capability": "c", "query": "residential_land in CountryA?",
        "expected": {"workflows": ["knowledge_discovery"], "agents": ["kg_search_analyst"],
                     "tools": ["kg_search"], "models_any": ["deepseek-v4-pro"],
                     "answer_contains_any": ["CountryA", "residential_land"]},
    }
    m: CaseMetrics = run_case(case, {"workflow_recall": 1.0, "tool_recall": 0.5, "grounding_score": 0.5,
                                     "judge_correlation": 0.6}, judge=False, orchestrator=_FakeOrch())
    assert m.workflow_recall == 1.0 and m.tool_recall == 1.0
    assert m.model_policy_ok is True
    assert m.grounding_score == 1.0 and set(m.grounding_hits) == {"CountryA", "residential_land"}
    assert m.engaged_agents == ["kg_search_analyst"]
    assert m.passed is True  # judge skipped → not gating
