"""W12 — Escalation router tests (Haiku → Sonnet only when confidence low)."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import pytest

from src.agentic_layer.services.escalation_router import (
    EscalationResult,
    EscalationRouter,
)


@dataclass
class FakeVerdict:
    confidence_score: float
    qualification_warning: list[str] = None  # type: ignore[assignment]


class FakeClient:
    def __init__(self, verdict: Any):
        self.verdict = verdict
        self.calls = 0
        self.last_messages: list[Any] | None = None

    def invoke(self, messages):
        self.calls += 1
        self.last_messages = list(messages)
        return self.verdict


# ── Routing decisions ──────────────────────────────────────────────────────

def test_haiku_confident_keeps_haiku_result():
    haiku = FakeClient(FakeVerdict(0.85, []))
    sonnet = FakeClient(FakeVerdict(0.99, []))
    router = EscalationRouter(haiku, sonnet)
    result = router.qualify(["msg"])
    assert result.tier_used == "haiku"
    assert haiku.calls == 1
    assert sonnet.calls == 0
    assert result.escalation_triggered is False
    assert result.haiku_confidence == pytest.approx(0.85)


def test_low_confidence_escalates_to_sonnet():
    haiku = FakeClient(FakeVerdict(0.45, []))
    sonnet = FakeClient(FakeVerdict(0.80, []))
    router = EscalationRouter(haiku, sonnet, confidence_threshold=0.60)
    result = router.qualify(["msg"])
    assert result.tier_used == "sonnet"
    assert result.escalation_triggered is True
    assert result.reason == "low_confidence"
    assert haiku.calls == 1
    assert sonnet.calls == 1


def test_too_many_warnings_escalates():
    haiku = FakeClient(FakeVerdict(0.85, ["confidence_exceeds_evidence_envelope", "geocode_outlier"]))
    sonnet = FakeClient(FakeVerdict(0.80, []))
    router = EscalationRouter(haiku, sonnet, warning_threshold=2)
    result = router.qualify(["msg"])
    assert result.tier_used == "sonnet"
    assert result.reason == "many_warnings"
    assert result.haiku_warnings_count == 2


def test_haiku_only_mode_never_escalates():
    haiku = FakeClient(FakeVerdict(0.20, ["a", "b", "c"]))
    sonnet = FakeClient(FakeVerdict(0.99, []))
    router = EscalationRouter(haiku, sonnet, mode="haiku_only")
    result = router.qualify(["msg"])
    assert result.tier_used == "haiku_only"
    assert sonnet.calls == 0


def test_sonnet_only_mode_skips_haiku():
    haiku = FakeClient(FakeVerdict(0.90, []))
    sonnet = FakeClient(FakeVerdict(0.95, []))
    router = EscalationRouter(haiku, sonnet, mode="sonnet_only")
    result = router.qualify(["msg"])
    assert result.tier_used == "sonnet"
    assert haiku.calls == 0
    assert sonnet.calls == 1
    assert result.reason == "forced_sonnet"


def test_no_triage_client_routes_directly_to_sonnet():
    sonnet = FakeClient(FakeVerdict(0.95, []))
    router = EscalationRouter(triage_client=None, expensive_client=sonnet)
    result = router.qualify(["msg"])
    assert result.tier_used == "sonnet"
    assert result.reason == "no_triage_client"


def test_haiku_context_formatter_called_before_escalation():
    haiku = FakeClient(FakeVerdict(0.30, []))
    sonnet = FakeClient(FakeVerdict(0.85, []))
    router = EscalationRouter(haiku, sonnet)

    def formatter(verdict):
        return f"Haiku said conf={verdict.confidence_score}"

    router.qualify(["m1"], haiku_context_formatter=formatter)
    # Sonnet should have received the extra context message
    assert "Haiku said conf=0.3" in sonnet.last_messages[-1]


# ── Token-budget report ────────────────────────────────────────────────────

def test_token_budget_report_aggregates_events(tmp_path):
    import json
    from src.runtime.token_budget_report import build_report

    jsonl = tmp_path / "workflow.jsonl"
    events = [
        {"event": "workflow.token_usage", "payload": {
            "provider": "openai", "model": "gpt-4.1-nano", "stage": "qualify",
            "calls": 1, "tokens_in": 1000, "tokens_out": 200, "cache_hits": 0,
        }},
        {"event": "workflow.token_usage", "payload": {
            "provider": "openai", "model": "gpt-4.1-nano", "stage": "qualify",
            "calls": 1, "tokens_in": 800, "tokens_out": 180, "cache_hits": 1,
        }},
        {"event": "workflow.token_usage", "payload": {
            "provider": "claude", "model": "haiku-4.5", "stage": "triage",
            "calls": 1, "tokens_in": 500, "tokens_out": 100, "cache_hits": 0,
        }},
        {"event": "workflow.phase_completed", "payload": {"phase": "discovery"}},
    ]
    jsonl.write_text("\n".join(json.dumps(e) for e in events), encoding="utf-8")
    report = build_report(jsonl, run_ref="test")
    assert report.total_calls() == 3
    assert report.total_tokens() == 2780  # 1200 + 980 + 600
    assert report.cache_hits() == 1
    assert pytest.approx(report.cache_hit_rate(), abs=1e-3) == 1 / 3
    # Sorted by tokens descending
    assert report.stages[0].stage == "qualify"
