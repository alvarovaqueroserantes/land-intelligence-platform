"""Phase 3 — behavioral tests for the CFO agent (D-051 de-ossification).

Exercises real behavior (verdict parsing, deterministic fallback, exception
recovery) via the FakeLLM harness — no source-text assertions, no live LLM.
This is the pattern that replaces the brittle `*_wiring.py` AGENT_SOURCE checks
and the safety net under the future typed-verdict change (D-012).
"""
from __future__ import annotations

import pytest

import src.agentic_layer.graph.agents.cfo_agent as cfo
from src.agentic_layer.graph.agents.cfo_agent import cfo_argue
from tests._agent_harness import FakeLLM


def _projection(roi_pct: float) -> dict:
    return {"summary": {
        "post_tax_roi_pct": roi_pct,
        "marketability_band": "low_carbon",
    }}


_MASTER = {"financial_projection": {"projected_capex_eur": 1_000_000.0, "projected_revenue_eur": 500_000.0,
                                    "post_tax_profit_eur": 150_000.0}}
_SENS: dict = {}


# ── deterministic path (llm is None) ─────────────────────────────────────────


@pytest.mark.parametrize("roi,expected", [(18.0, "PROCEED"), (5.0, "CONDITIONAL"), (-3.0, "HALT")])
def test_deterministic_recommendation(monkeypatch: pytest.MonkeyPatch, roi: float, expected: str) -> None:
    monkeypatch.setattr(cfo, "get_debate_llm", lambda **_: None)
    out = cfo_argue(_projection(roi), _MASTER, _SENS)
    assert out["recommendation"] == expected
    assert out["analysis_mode"] == "deterministic_v1"


# ── LLM path (verdict parsing) ───────────────────────────────────────────────


@pytest.mark.parametrize("content,expected", [
    ("Strong bull case. [PROCEED]", "PROCEED"),
    ("Too risky. [HALT]", "HALT"),
    ("Balanced, needs more data.", "CONDITIONAL"),  # no marker → CONDITIONAL
])
def test_llm_verdict_parsing(monkeypatch: pytest.MonkeyPatch, content: str, expected: str) -> None:
    fake = FakeLLM(content)
    monkeypatch.setattr(cfo, "get_debate_llm", lambda **_: fake)
    out = cfo_argue(_projection(12.0), _MASTER, _SENS)
    assert out["recommendation"] == expected
    assert out["argument"] == content
    assert out["data_citations"]            # citations populated
    assert fake.call_count == 1


def test_llm_exception_falls_back_to_deterministic(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(cfo, "get_debate_llm", lambda **_: FakeLLM(raises=RuntimeError("boom")))
    out = cfo_argue(_projection(18.0), _MASTER, _SENS)
    assert out["analysis_mode"] == "deterministic_v1"   # recovered, not crashed
    assert out["recommendation"] == "PROCEED"
