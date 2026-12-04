"""Tests for the Tribunal Constitutional Critic (roadmap 3.1).

Covers:
  - Pure-function rule detection (TR1 / TR2 / TR3 / TR4)
  - Aggregate evaluate_tribunal_message() across all four rules
  - Revision-instructions builder
  - End-to-end critique-and-revise wiring in `_run_single_tribunal`
"""
from __future__ import annotations

from types import SimpleNamespace

import pytest

from src.agentic_layer.graph.agents import debate_orchestrator as orch
from src.agentic_layer.graph.agents import cfo_agent, risk_agent
from src.agentic_layer.services.tribunal_critic import (
    ALL_RULES,
    CRITICAL_RULES,
    RULE_CFO_UNCERTAINTY,
    RULE_NUMERIC_UNGROUNDED,
    RULE_RISK_HALT_GROUNDING,
    RULE_UNSOURCED_COMPETITOR,
    TribunalCritiqueResult,
    build_revision_instructions,
    evaluate_tribunal_message,
    has_uncertainty_citation,
    risk_halt_is_grounded,
    ungrounded_numerics,
    unsourced_competitor_nouns,
    _extract_numeric_tokens,
    _extract_proper_nouns,
)


# ── TR1: CFO uncertainty citation ───────────────────────────────────────────


@pytest.mark.parametrize(
    "argument,citations,expected",
    [
        # Clean — P-percentile language
        ("P50 ROI is 18%, P10 is 8%.", ["ROI P50: 18%"], True),
        # Clean — ± range
        ("Project NPV is €5M ± 1.2M.", [], True),
        # Clean — std-dev keyword
        ("Standard deviation of ROI = 4pp.", [], True),
        # Clean — scenario language
        ("Pessimistic scenario still returns 6%.", [], True),
        # Violation — bare point estimate
        ("ROI is 18%. The project will succeed.", ["ROI: 18%"], False),
        # Violation — narrative only
        ("Strong fundamentals; proceed.", [], False),
    ],
)
def test_tr1_uncertainty_detection(argument, citations, expected):
    msg = {"argument": argument, "data_citations": citations, "recommendation": "PROCEED"}
    assert has_uncertainty_citation(msg) is expected


def test_tr1_fires_on_cfo_without_uncertainty():
    msg = {"argument": "Strong project, proceed.", "data_citations": ["ROI: 18%"], "recommendation": "PROCEED"}
    result = evaluate_tribunal_message(message=msg, role="cfo", round_num=1)
    assert RULE_CFO_UNCERTAINTY in result.rule_ids()
    assert result.requires_revision


def test_tr1_silent_on_risk_role():
    msg = {"argument": "Strong project.", "data_citations": [], "recommendation": "PROCEED"}
    result = evaluate_tribunal_message(message=msg, role="risk", round_num=1)
    assert RULE_CFO_UNCERTAINTY not in result.rule_ids()


# ── TR2: Risk HALT grounding ────────────────────────────────────────────────


def test_tr2_halt_with_no_citations_violates():
    msg = {
        "argument": "Tail risk is unacceptable. HALT.",
        "data_citations": [],
        "risk_flags": ["P10_ROI_NEGATIVE"],
        "recommendation": "HALT",
    }
    grounded, ev = risk_halt_is_grounded(msg)
    assert grounded is False
    assert ev["data_citations_count"] == 0


def test_tr2_halt_with_citation_but_no_flag_text_violates():
    msg = {
        "argument": "The project carries unacceptable risk and will not be approved.",
        "data_citations": ["P10 ROI: -2.4%"],
        "risk_flags": ["P10_ROI_NEGATIVE"],
        "recommendation": "HALT",
    }
    grounded, ev = risk_halt_is_grounded(msg)
    assert grounded is False
    assert ev["risk_flags_in_argument"] == []


def test_tr2_halt_with_full_grounding_passes():
    msg = {
        "argument": "The P10_ROI_NEGATIVE flag fires — P10 ROI is -2.4%, capital destruction follows.",
        "data_citations": ["P10 ROI: -2.4%"],
        "risk_flags": ["P10_ROI_NEGATIVE"],
        "recommendation": "HALT",
    }
    grounded, _ = risk_halt_is_grounded(msg)
    assert grounded is True
    result = evaluate_tribunal_message(message=msg, role="risk", round_num=1)
    assert RULE_RISK_HALT_GROUNDING not in result.rule_ids()


def test_tr2_silent_on_non_halt_risk_verdict():
    msg = {
        "argument": "Some risk but manageable.",
        "data_citations": [],
        "risk_flags": [],
        "recommendation": "CONDITIONAL",
    }
    result = evaluate_tribunal_message(message=msg, role="risk", round_num=1)
    assert RULE_RISK_HALT_GROUNDING not in result.rule_ids()


def test_tr2_silent_on_cfo_role():
    msg = {
        "argument": "HALT recommended.",
        "data_citations": [],
        "risk_flags": [],
        "recommendation": "HALT",
    }
    result = evaluate_tribunal_message(message=msg, role="cfo", round_num=1)
    assert RULE_RISK_HALT_GROUNDING not in result.rule_ids()


# ── TR3: unsourced competitor claims ────────────────────────────────────────


def test_tr3_fires_on_unsourced_company_with_competitor_verb():
    msg = {
        "argument": "Tropical Holdings Inc operates three palm mills nearby and competes for the same parcel.",
        "recommendation": "CONDITIONAL",
    }
    flagged = unsourced_competitor_nouns(
        msg,
        regional_intelligence_context="Surya Sawit Mill is a 200 t/day prime land producer in the area.",
    )
    assert "Tropical Holdings Inc" in flagged


def test_tr3_silent_when_company_is_sourced():
    msg = {
        "argument": "Surya Sawit Mill operates three palm mills nearby and competes for the same parcel.",
        "recommendation": "CONDITIONAL",
    }
    flagged = unsourced_competitor_nouns(
        msg,
        regional_intelligence_context="Surya Sawit Mill is a 200 t/day prime land producer in the area.",
    )
    assert flagged == []


def test_tr3_silent_when_no_dossier_provided():
    """Rule must fail-open when there is no regional intelligence context."""
    msg = {
        "argument": "Tropical Holdings Inc operates competing facilities.",
        "recommendation": "CONDITIONAL",
    }
    flagged = unsourced_competitor_nouns(msg, regional_intelligence_context="")
    assert flagged == []


def test_tr3_does_not_flag_titlecase_without_competitor_verb():
    msg = {
        "argument": "Tropical Holdings Inc was mentioned in a news article last year.",
        "recommendation": "CONDITIONAL",
    }
    # No competitor verb → rule should not fire
    flagged = unsourced_competitor_nouns(
        msg,
        regional_intelligence_context="Some other company.",
    )
    assert flagged == []


def test_extract_proper_nouns_ignores_stopwords():
    text = "The Investment Tribunal will review Acme Holdings Inc next week."
    nouns = _extract_proper_nouns(text)
    assert "Investment Tribunal" not in nouns
    assert any("Acme" in n for n in nouns)


# ── TR4: numeric grounding ──────────────────────────────────────────────────


def test_tr4_flags_fabricated_currency_figure():
    msg = {
        "argument": "The pipeline will cost €50,000,000 to construct.",
        "recommendation": "PROCEED",
    }
    flagged = ungrounded_numerics(
        msg,
        grounding_text="projected_capex_eur 25000000",
    )
    assert any("50" in t for t in flagged)


def test_tr4_passes_when_number_appears_in_grounding():
    msg = {"argument": "CAPEX of €25,000,000."}
    flagged = ungrounded_numerics(
        msg,
        grounding_text="projected_capex_eur 25000000 something_else",
    )
    assert flagged == []


def test_tr4_silent_when_no_grounding_payloads():
    msg = {
        "argument": "Random number 12,345,678.",
        "recommendation": "PROCEED",
    }
    # No grounding text → rule disabled
    result = evaluate_tribunal_message(
        message=msg, role="cfo", round_num=1,
        grounding_payloads=(),
    )
    assert RULE_NUMERIC_UNGROUNDED not in result.rule_ids()


def test_tr4_warning_not_critical():
    """TR4 violations must not be marked critical (no revision should trigger)."""
    msg = {
        "argument": "P10 P50 P90 spread covers €50,000,000 capital deployment.",
        "data_citations": ["P50 ROI: 18%"],
        "recommendation": "PROCEED",
    }
    result = evaluate_tribunal_message(
        message=msg, role="cfo", round_num=1,
        grounding_payloads=({"projected_capex_eur": 25_000_000},),
    )
    rule_ids = result.rule_ids()
    if RULE_NUMERIC_UNGROUNDED in rule_ids:
        critical = [v.rule_id for v in result.critical_violations]
        assert RULE_NUMERIC_UNGROUNDED not in critical


def test_extract_numeric_tokens_filters_years():
    tokens = _extract_numeric_tokens(
        "Founded in 2019 with €25,000,000 capital deployment in 2025."
    )
    # Year-like 2019 and 2025 should not appear; €25,000,000 should
    flat = " ".join(tokens)
    assert "2019" not in flat
    assert "25,000,000" in flat or "€25,000,000" in flat


# ── Aggregate evaluate_tribunal_message ─────────────────────────────────────


def test_clean_message_passes_no_violations():
    msg = {
        "argument": "Even at P10 (8%) the project clears the hurdle rate. [PROCEED]",
        "data_citations": ["ROI P50: 18%", "ROI P10: 8%"],
        "recommendation": "PROCEED",
    }
    result = evaluate_tribunal_message(message=msg, role="cfo", round_num=1)
    assert result.passed_clean
    assert not result.requires_revision
    assert result.violations == []


def test_multiple_violations_aggregate():
    msg = {
        "argument": "Tropical Holdings Inc owns mills nearby. ROI 18%.",
        "data_citations": ["ROI 18%"],
        "recommendation": "PROCEED",
    }
    result = evaluate_tribunal_message(
        message=msg, role="cfo", round_num=2,
        regional_intelligence_context="Surya Sawit Mill operates in the area.",
    )
    ids = result.rule_ids()
    assert RULE_CFO_UNCERTAINTY in ids
    assert RULE_UNSOURCED_COMPETITOR in ids
    assert result.critical_count() == 2
    assert result.requires_revision


def test_critical_vs_warning_separation():
    msg = {
        "argument": "P10/P50/P90 range justifies €99,999,999 deployment.",
        "data_citations": ["P50 ROI: 18%"],
        "recommendation": "PROCEED",
    }
    result = evaluate_tribunal_message(
        message=msg, role="cfo", round_num=1,
        grounding_payloads=({"projected_capex_eur": 25_000_000},),
    )
    # TR4 might fire (warning) but TR1 is satisfied → no critical violation
    assert RULE_CFO_UNCERTAINTY not in result.rule_ids()
    assert all(v.severity != "critical" or v.rule_id != RULE_NUMERIC_UNGROUNDED
               for v in result.violations)


def test_all_rules_exported():
    assert set(ALL_RULES) == {
        RULE_CFO_UNCERTAINTY,
        RULE_RISK_HALT_GROUNDING,
        RULE_UNSOURCED_COMPETITOR,
        RULE_NUMERIC_UNGROUNDED,
    }
    assert CRITICAL_RULES == {
        RULE_CFO_UNCERTAINTY,
        RULE_RISK_HALT_GROUNDING,
        RULE_UNSOURCED_COMPETITOR,
    }


# ── Revision instructions ───────────────────────────────────────────────────


def test_build_revision_instructions_for_each_rule():
    msg_cfo = {"argument": "ROI 18%.", "data_citations": [], "recommendation": "PROCEED"}
    result = evaluate_tribunal_message(message=msg_cfo, role="cfo", round_num=1)
    instructions = build_revision_instructions(result.violations, role="cfo")
    assert "CONSTITUTIONAL REVISION REQUIRED" in instructions
    assert "TR1" in instructions
    assert "CFO" in instructions


def test_build_revision_instructions_empty_when_no_criticals():
    result = TribunalCritiqueResult(violations=[])
    assert build_revision_instructions(result.violations, role="cfo") == ""


# ── End-to-end wiring: critique-and-revise in the orchestrator ──────────────


class _ScriptedLLM:
    """Returns predetermined content on each successive `invoke()` call."""

    def __init__(self, responses: list[str]) -> None:
        self._responses = list(responses)
        self.calls = 0

    def invoke(self, _messages) -> SimpleNamespace:
        idx = min(self.calls, len(self._responses) - 1)
        self.calls += 1
        return SimpleNamespace(content=self._responses[idx])


def _baseline_payloads():
    business_projection = {
        "summary": {
            "post_tax_roi_pct": 18.0,
            "marketability_band": "low_carbon",
            "estimated_gdv": 1_200_000.0,
        }
    }
    master_plan = {
        "facilities": [{"node_id": "1"}],
        "financial_projection": {
            "projected_capex_eur": 25_000_000.0,
            "projected_revenue_eur": 8_000_000.0,
            "post_tax_profit_eur": 2_100_000.0,
            "post_tax_roi_pct": 18.0,
            "total_site_value": 180_000.0,
            "stochastic_metrics": {
                "post_tax_roi_P10": -2.4,
                "post_tax_roi_P50": 18.0,
                "post_tax_roi_P90": 26.0,
                "post_tax_profit_P10": -120_000.0,
            },
        },
    }
    sensitivity = {
        "post_tax_roi_P10": -2.4,
        "post_tax_roi_P50": 18.0,
        "post_tax_roi_P90": 26.0,
        "capex_P10_optimistic": 22_000_000.0,
        "capex_P50_expected": 25_000_000.0,
        "capex_P90_pessimistic": 30_000_000.0,
        "post_tax_profit_P10": -120_000.0,
        "metadata": {"simulations_run": 1_000},
    }
    return business_projection, master_plan, sensitivity


def test_orchestrator_revises_ungrounded_risk_halt(monkeypatch):
    business_projection, master_plan, sensitivity = _baseline_payloads()
    # CFO: always uncertainty-aware
    cfo_llm = _ScriptedLLM([
        "P50 ROI 18% with P10 8% / P90 26% spread. Project clears the hurdle. [PROCEED]"
    ] * 6)
    # Risk: first call ungrounded HALT, subsequent calls cite the flag
    risk_llm = _ScriptedLLM([
        "Project is too risky. [HALT]",
        "P10_ROI_NEGATIVE flag fires — P10 ROI is -2.4%. Capital destruction. [HALT]",
    ] * 4)
    monkeypatch.setattr(cfo_agent, "get_debate_llm", lambda *, temperature=None: cfo_llm)
    monkeypatch.setattr(risk_agent, "get_debate_llm", lambda *, temperature=None: risk_llm)

    transcript, verdict = orch._run_single_tribunal(
        business_projection=business_projection,
        master_plan=master_plan,
        sensitivity=sensitivity,
        memory_context="",
        regional_intelligence_context="",
        seed_label="critic_e2e",
    )
    # Round 1 risk message should be flagged and revised
    risk_round_1 = next(m for m in transcript if m["round"] == 1 and m["role"] == "risk")
    assert risk_round_1["constitutional_revised"] is True
    pre_rule_ids = [v["rule_id"] for v in risk_round_1["constitutional_violations_pre_revision"]]
    assert RULE_RISK_HALT_GROUNDING in pre_rule_ids
    assert risk_round_1["constitutional_violations_unresolved"] == []

    # Verdict envelope should expose the violation + revision
    assert verdict["constitutional_critic_enabled"] is True
    assert verdict["constitutional_revisions_applied"] >= 1
    assert verdict["constitutional_violations_unresolved"] == []


def test_orchestrator_records_unresolved_when_revision_fails(monkeypatch):
    """When the LLM revision pass still violates, we keep the message and tag it."""
    business_projection, master_plan, sensitivity = _baseline_payloads()
    cfo_llm = _ScriptedLLM(["P50 ROI 18% with P10 8% / P90 26% spread. [PROCEED]"] * 6)
    # Risk LLM never grounds — both pre and post pass should fail TR2.
    risk_llm = _ScriptedLLM(["Project is too risky. [HALT]"] * 8)
    monkeypatch.setattr(cfo_agent, "get_debate_llm", lambda *, temperature=None: cfo_llm)
    monkeypatch.setattr(risk_agent, "get_debate_llm", lambda *, temperature=None: risk_llm)

    transcript, verdict = orch._run_single_tribunal(
        business_projection=business_projection,
        master_plan=master_plan,
        sensitivity=sensitivity,
        memory_context="",
        regional_intelligence_context="",
        seed_label="critic_fail",
    )
    risk_round_1 = next(m for m in transcript if m["round"] == 1 and m["role"] == "risk")
    # Pre-revision violation present
    pre_ids = [v["rule_id"] for v in risk_round_1["constitutional_violations_pre_revision"]]
    assert RULE_RISK_HALT_GROUNDING in pre_ids
    # Unresolved violation persisted
    unresolved_ids = [v["rule_id"] for v in risk_round_1["constitutional_violations_unresolved"]]
    assert RULE_RISK_HALT_GROUNDING in unresolved_ids
    # Verdict envelope shows unresolved count > 0
    assert verdict["constitutional_violations_unresolved"]


def test_orchestrator_critic_disabled_via_env(monkeypatch):
    """When REOS_TRIBUNAL_CRITIC_ENABLED=0, the critic must be a no-op."""
    monkeypatch.setenv("REOS_TRIBUNAL_CRITIC_ENABLED", "0")
    business_projection, master_plan, sensitivity = _baseline_payloads()
    cfo_llm = _ScriptedLLM(["The project is great. ROI 18%. [PROCEED]"] * 6)  # would normally fail TR1
    risk_llm = _ScriptedLLM(["Project is too risky. [HALT]"] * 6)  # would normally fail TR2
    monkeypatch.setattr(cfo_agent, "get_debate_llm", lambda *, temperature=None: cfo_llm)
    monkeypatch.setattr(risk_agent, "get_debate_llm", lambda *, temperature=None: risk_llm)

    transcript, verdict = orch._run_single_tribunal(
        business_projection=business_projection,
        master_plan=master_plan,
        sensitivity=sensitivity,
        memory_context="",
        regional_intelligence_context="",
        seed_label="critic_off",
    )
    assert verdict["constitutional_critic_enabled"] is False
    assert verdict["constitutional_violations"] == []
    # No revision should have been attempted
    assert verdict["constitutional_revisions_applied"] == 0
    for msg in transcript:
        assert msg["constitutional_violations_pre_revision"] == []
        assert msg["constitutional_revised"] is False


def test_orchestrator_skips_revision_in_deterministic_mode():
    """If LLM is unavailable both agents fall back to deterministic mode; the
    critic must record violations but never attempt revision."""
    business_projection, master_plan, sensitivity = _baseline_payloads()
    cfo_agent.get_debate_llm = lambda *, temperature=None: None
    risk_agent.get_debate_llm = lambda *, temperature=None: None

    try:
        transcript, verdict = orch._run_single_tribunal(
            business_projection=business_projection,
            master_plan=master_plan,
            sensitivity=sensitivity,
            memory_context="",
            regional_intelligence_context="",
            seed_label="deterministic",
        )
    finally:
        # Restore the originals so subsequent tests aren't affected.
        from src.agentic_layer.graph.tools.llm_factory import get_debate_llm
        cfo_agent.get_debate_llm = get_debate_llm
        risk_agent.get_debate_llm = get_debate_llm

    # Both agents should be in deterministic mode
    assert all(m["analysis_mode"] == "deterministic_v1" for m in transcript)
    # No revisions attempted (deterministic path cannot revise)
    assert verdict["constitutional_revisions_applied"] == 0
