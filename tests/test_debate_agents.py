"""Smoke tests for the CFO and Risk tribunal agents.

These tests verify that:
- The agents handle JSON-shaped strings embedded in their `risk_attack` /
  `cfo_argument` inputs without crashing (regression guard for embedded
  JSON breaking the user-message construction).
- The recommendation parser correctly extracts `[PROCEED]` / `[HALT]`
  verdict markers from the LLM response.
- The structured `data_citations` field contains the expected percentile
  reference (ROI P50 for CFO, ROI P10 for Risk).

The agents call `llm.invoke([SystemMessage, HumanMessage])` directly — we
substitute a duck-typed fake LLM via monkeypatch on `get_debate_llm`. The
factory accepts a `temperature` keyword (added in roadmap Step 3) so the
fake factory mirrors that signature.
"""
from __future__ import annotations

from types import SimpleNamespace
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage

from src.agentic_layer.graph.agents import cfo_agent, risk_agent


class _FakeLLM:
    """Minimal duck-typed stand-in for the debate-role LLM.

    Captures the messages it received so tests can assert on the prompt
    construction, and returns a deterministic response from the configured
    text.
    """

    def __init__(self, response_text: str) -> None:
        self.response_text = response_text
        self.received_messages: list[Any] = []

    def invoke(self, messages):
        self.received_messages = list(messages)
        return SimpleNamespace(content=self.response_text)


def _sample_business_projection():
    return {
        "summary": {
            "post_tax_roi_pct": 18.4,
            "marketability_band": "low_carbon",
            "estimated_gdv": 1250000.0,
        }
    }


def _sample_master_plan():
    return {
        "facilities": [{"node_id": "1"}, {"node_id": "2"}],
        "financial_projection": {
            "post_tax_roi_pct": 18.4,
            "projected_capex_eur": 25000000.0,
            "projected_revenue_eur": 8200000.0,
            "post_tax_profit_eur": 2100000.0,
            "total_site_value": 180000.0,
            "stochastic_metrics": {
                "post_tax_roi_P10": 8.0,
                "post_tax_roi_P50": 18.0,
                "post_tax_roi_P90": 26.0,
                "post_tax_profit_P10": 500000.0,
            },
        },
    }


def _sample_sensitivity():
    return {
        "post_tax_roi_P10": 8.0,
        "post_tax_roi_P50": 18.0,
        "post_tax_roi_P90": 26.0,
        "post_tax_roi_std_dev": 4.0,
        "capex_P10_optimistic": 22000000.0,
        "capex_P50_expected": 25000000.0,
        "capex_P90_pessimistic": 31000000.0,
        "post_tax_profit_P10": 500000.0,
        "post_tax_profit_P50": 2100000.0,
        "metadata": {"simulations_run": 1000, "volatility_assumptions": {"ets": 0.25}},
    }


def test_cfo_agent_handles_embedded_json_in_risk_attack(monkeypatch) -> None:
    """CFO agent must splice an embedded-JSON `risk_attack` string into its user
    message without crashing and correctly parse the response."""
    fake_llm = _FakeLLM("[PROCEED] The financial case is robust under all scenarios.")
    monkeypatch.setattr(cfo_agent, "get_debate_llm", lambda *, temperature=None: fake_llm)

    result = cfo_agent.cfo_argue(
        _sample_business_projection(),
        _sample_master_plan(),
        _sample_sensitivity(),
        risk_attack='{"challenge": "prove ROI stability under \\"adverse\\" tail conditions"}',
        round_num=2,
    )

    # Recommendation extracted from the [PROCEED] marker
    assert result["recommendation"] == "PROCEED"
    # CFO's first data citation is always the ROI P50 reference
    assert "ROI P50" in result["data_citations"][0]
    # The LLM saw a system + human pair (verifies the agent constructed messages correctly)
    assert len(fake_llm.received_messages) == 2
    assert isinstance(fake_llm.received_messages[0], SystemMessage)
    assert isinstance(fake_llm.received_messages[1], HumanMessage)
    # The embedded JSON string flowed through into the user message
    human_content = str(fake_llm.received_messages[1].content)
    assert "prove ROI stability" in human_content


def test_risk_agent_handles_embedded_json_in_cfo_argument(monkeypatch) -> None:
    """Risk agent must splice an embedded-JSON `cfo_argument` string into its user
    message without crashing and correctly parse the [HALT] marker."""
    fake_llm = _FakeLLM(
        "[HALT] P10_ROI_NEGATIVE — tail risk remains too high to commit capital."
    )
    monkeypatch.setattr(risk_agent, "get_debate_llm", lambda *, temperature=None: fake_llm)

    result = risk_agent.risk_attack(
        _sample_business_projection(),
        _sample_master_plan(),
        _sample_sensitivity(),
        cfo_argument='{"thesis": "all good", "edge_case": "treats \\"quotes\\" gracefully"}',
        round_num=2,
    )

    assert result["recommendation"] == "HALT"
    # Risk's first data citation is always the ROI P10 reference
    assert "ROI P10" in result["data_citations"][0]
    # The LLM saw a system + human pair
    assert len(fake_llm.received_messages) == 2
    assert isinstance(fake_llm.received_messages[0], SystemMessage)
    assert isinstance(fake_llm.received_messages[1], HumanMessage)
    # The embedded JSON string flowed through into the user message
    human_content = str(fake_llm.received_messages[1].content)
    assert "all good" in human_content


def test_cfo_agent_passes_revision_instructions_into_user_message(monkeypatch) -> None:
    """When the orchestrator passes revision_instructions, CFO must append them
    to the user message (Step 1 Constitutional revision contract)."""
    fake_llm = _FakeLLM("P50 ROI 18%, P10 ROI 8% spread. [PROCEED]")
    monkeypatch.setattr(cfo_agent, "get_debate_llm", lambda *, temperature=None: fake_llm)

    cfo_agent.cfo_argue(
        _sample_business_projection(),
        _sample_master_plan(),
        _sample_sensitivity(),
        risk_attack=None,
        round_num=1,
        revision_instructions="\n\nREVISION REQUIRED — cite an uncertainty band.",
    )

    human_content = str(fake_llm.received_messages[1].content)
    assert "REVISION REQUIRED" in human_content


def test_risk_agent_forwards_temperature_to_factory(monkeypatch) -> None:
    """Risk agent must forward `temperature` to `get_debate_llm` so the
    ensemble (Step 3) sees a distinct sampling regime per run."""
    captured_temperature: dict[str, Any] = {}

    def _capturing_factory(*, temperature=None):
        captured_temperature["value"] = temperature
        return _FakeLLM("P10_ROI_NEGATIVE — capital destruction at P10. [HALT]")

    monkeypatch.setattr(risk_agent, "get_debate_llm", _capturing_factory)

    risk_agent.risk_attack(
        _sample_business_projection(),
        _sample_master_plan(),
        _sample_sensitivity(),
        cfo_argument=None,
        round_num=1,
        temperature=0.42,
    )

    assert captured_temperature["value"] == 0.42
