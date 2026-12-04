"""Golden-eval runner for the hierarchical swarm — MLflow-style scored evaluation.

For each golden case it runs the **real** `SwarmOrchestrator` in-process, captures
the event stream (plan / step_start / tool_call / step_result / token), and scores:

- **workflow_recall / agent_recall / tool_recall** — did the master/sub-planners
  engage the expected workflows/agents and fire the expected tools?
- **model_policy_ok** — every step's model obeys the policy (high → Claude, normal
  → DeepSeek V4 Pro) AND the expected model(s) appear.
- **grounding_score** — fraction of the case's expected keywords present in the answer.
- **judge_correlation / judge_confidence** — an LLM judge (Claude Opus) rates how
  well the answer addresses the query (0-1) + its confidence (0-1).
- **passed** — all gating metrics meet the dataset thresholds.

This is a *live* eval (real models, needs API keys); drive it via
`scripts/run_golden_eval.py`. The dataset shape is validated separately in CI
(`tests/test_golden_dataset.py`).
"""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

_DATASET = Path(__file__).resolve().parent / "golden_dataset.json"


def load_dataset() -> dict[str, Any]:
    return json.loads(_DATASET.read_text(encoding="utf-8"))


class JudgeScore(BaseModel):
    model_config = ConfigDict(extra="ignore")

    correlation: float = Field(default=0.0, description="0-1: how well the answer addresses the query")
    confidence: float = Field(default=0.0, description="0-1: the judge's confidence in its rating")
    rationale: str = Field(default="", description="one sentence")


@dataclass
class CaseMetrics:
    id: str
    capability: str
    query: str
    engaged_workflows: list[str] = field(default_factory=list)
    engaged_agents: list[str] = field(default_factory=list)
    tools_called: list[str] = field(default_factory=list)
    step_models: list[dict[str, str]] = field(default_factory=list)
    artifacts: list[str] = field(default_factory=list)
    workflow_recall: float = 0.0
    agent_recall: float = 0.0
    tool_recall: float = 0.0
    model_policy_ok: bool = False
    grounding_score: float = 0.0
    grounding_hits: list[str] = field(default_factory=list)
    judge_correlation: float = 0.0
    judge_confidence: float = 0.0
    judge_rationale: str = ""
    answer: str = ""
    duration_s: float = 0.0
    passed: bool = False
    error: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _recall(observed: set[str], expected: list[str]) -> float:
    exp = set(expected or [])
    if not exp:
        return 1.0
    return round(len(observed & exp) / len(exp), 3)


def _agent_complexity_default(agent_name: str) -> str:
    try:
        from src.agentic_layer.assistant.swarm import get_registry

        agent = get_registry().agent(agent_name)
        return agent.complexity_default if agent else "normal"
    except Exception:  # noqa: BLE001
        return "normal"


def _model_policy_ok(steps: list[dict[str, Any]], models_any: list[str]) -> bool:
    """Invariant: a step on Claude must be JUSTIFIED — either the step is tagged
    `high` or the agent's `complexity_default` is `high`. DeepSeek is always fine.
    (The effective complexity, not just the step tag, decides — a high-default
    agent legitimately runs on Claude even on a 'normal'-tagged step.)"""
    if not steps:
        return False
    for s in steps:
        model = str(s.get("model") or "")
        effective_high = (
            str(s.get("complexity") or "normal") == "high"
            or _agent_complexity_default(str(s.get("agent") or "")) == "high"
        )
        if model.startswith("claude") and not effective_high:
            return False  # needlessly expensive: Claude on a genuinely-normal step
        if not model.startswith(("claude", "deepseek")):
            return False
    seen = {str(s.get("model") or "") for s in steps}
    return any(m in seen for m in models_any) if models_any else True


def _grounding(answer: str, keywords: list[str]) -> tuple[float, list[str]]:
    low = (answer or "").lower()
    hits = [k for k in (keywords or []) if k.lower() in low]
    score = round(len(hits) / max(1, len(keywords or [])), 3)
    return score, hits


def _judge(query: str, expected: dict[str, Any], answer: str, judge_model: Any | None) -> JudgeScore:
    if not answer.strip():
        return JudgeScore(correlation=0.0, confidence=1.0, rationale="empty answer")
    try:
        from langchain_core.messages import HumanMessage, SystemMessage

        if judge_model is None:
            from src.agentic_layer.claude_provider import build_claude_chat_model

            judge_model = build_claude_chat_model(model="claude-opus-4-8", temperature=0.0)
        key_points = ", ".join(expected.get("answer_contains_any", []) or [])
        system = (
            "You are an impartial evaluator of an AI assistant for a land-development "
            "siting platform. Rate how well the ANSWER addresses the USER QUERY: "
            "`correlation` 0-1 (1 = fully addresses it, grounded + on-topic), and your "
            "`confidence` 0-1. Be strict but fair; a refusal or off-topic answer scores low."
        )
        human = (
            f"USER QUERY:\n{query}\n\nExpected to touch on: {key_points or '(general)'}\n\n"
            f"ANSWER:\n{answer[:4000]}\n\nReturn correlation, confidence, and a one-sentence rationale."
        )
        model = judge_model.with_structured_output(JudgeScore)
        return model.invoke([SystemMessage(content=system), HumanMessage(content=human)])
    except Exception as exc:  # noqa: BLE001 — judge failure shouldn't crash the run
        return JudgeScore(correlation=0.0, confidence=0.0, rationale=f"judge error: {exc}")


def run_case(
    case: dict[str, Any],
    thresholds: dict[str, float],
    *,
    provider: str = "auto",
    judge: bool = True,
    judge_model: Any | None = None,
    orchestrator: Any | None = None,
) -> CaseMetrics:
    expected = case.get("expected", {}) or {}
    m = CaseMetrics(id=case["id"], capability=case.get("capability", ""), query=case["query"])
    start = time.time()
    try:
        if orchestrator is None:
            from src.agentic_layer.assistant.swarm import SwarmOrchestrator

            orchestrator = SwarmOrchestrator(provider=provider)
        events = list(orchestrator.stream([{"role": "user", "content": case["query"]}]))
    except Exception as exc:  # noqa: BLE001
        m.error = str(exc)
        m.duration_s = round(time.time() - start, 2)
        return m

    plan = next((e for e in events if e.get("type") == "plan"), {})
    plan_steps = plan.get("steps", []) or []
    m.engaged_workflows = sorted({w.get("workflow") for w in plan.get("workflows", []) if w.get("workflow")})
    m.engaged_agents = sorted({s.get("agent") for s in plan_steps if s.get("agent")})
    m.step_models = [{"agent": s.get("agent"), "complexity": s.get("complexity"), "model": s.get("model")}
                     for s in plan_steps]
    m.tools_called = [e.get("tool") for e in events if e.get("type") == "tool_call"]
    m.artifacts = [(e.get("artifact") or {}).get("type") for e in events if e.get("type") == "artifact"]
    m.answer = "".join(e.get("text", "") for e in events if e.get("type") == "token")

    m.workflow_recall = _recall(set(m.engaged_workflows), expected.get("workflows", []))
    m.agent_recall = _recall(set(m.engaged_agents), expected.get("agents", []))
    m.tool_recall = _recall(set(m.tools_called), expected.get("tools", []))
    m.model_policy_ok = _model_policy_ok(plan_steps, expected.get("models_any", []))
    m.grounding_score, m.grounding_hits = _grounding(m.answer, expected.get("answer_contains_any", []))

    if judge:
        score = _judge(case["query"], expected, m.answer, judge_model)
        m.judge_correlation = round(float(score.correlation), 3)
        m.judge_confidence = round(float(score.confidence), 3)
        m.judge_rationale = score.rationale

    m.duration_s = round(time.time() - start, 2)
    m.passed = bool(
        m.workflow_recall >= thresholds.get("workflow_recall", 1.0)
        and m.tool_recall >= thresholds.get("tool_recall", 0.5)
        and m.model_policy_ok
        and m.grounding_score >= thresholds.get("grounding_score", 0.5)
        and (not judge or m.judge_correlation >= thresholds.get("judge_correlation", 0.6))
    )
    return m


def aggregate(results: list[CaseMetrics]) -> dict[str, Any]:
    n = len(results) or 1
    ok = [r for r in results if not r.error]
    return {
        "cases": len(results),
        "passed": sum(1 for r in results if r.passed),
        "pass_rate": round(sum(1 for r in results if r.passed) / n, 3),
        "avg_workflow_recall": round(sum(r.workflow_recall for r in ok) / max(1, len(ok)), 3),
        "avg_tool_recall": round(sum(r.tool_recall for r in ok) / max(1, len(ok)), 3),
        "model_policy_ok_rate": round(sum(1 for r in ok if r.model_policy_ok) / max(1, len(ok)), 3),
        "avg_grounding": round(sum(r.grounding_score for r in ok) / max(1, len(ok)), 3),
        "avg_judge_correlation": round(sum(r.judge_correlation for r in ok) / max(1, len(ok)), 3),
        "avg_judge_confidence": round(sum(r.judge_confidence for r in ok) / max(1, len(ok)), 3),
        "errors": sum(1 for r in results if r.error),
    }


__all__ = ["load_dataset", "run_case", "aggregate", "CaseMetrics", "JudgeScore"]
