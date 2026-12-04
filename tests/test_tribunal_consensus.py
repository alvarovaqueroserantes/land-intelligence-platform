"""Tests for the multi-tribunal consensus aggregator (roadmap 3.2)."""
from __future__ import annotations

import pytest

from src.agentic_layer.graph.agents.tribunal_consensus import (
    HIGH_DISAGREEMENT_FLAG,
    compute_tribunal_consensus,
    fold_consensus_into_verdict,
)


def _vote(rec: str, *, consensus: bool = True, rounds: int = 2, flags: tuple[str, ...] = ()) -> dict:
    return {
        "recommendation": rec,
        "consensus_reached": consensus,
        "rounds_completed": rounds,
        "risk_flags": list(flags),
    }


def test_empty_runs_returns_safe_default():
    out = compute_tribunal_consensus([])
    assert out["run_count"] == 0
    assert out["ensemble_recommendation"] == "CONDITIONAL"
    assert out["high_disagreement"] is False
    assert out["consensus_flags"] == []


def test_unanimous_proceed_yields_proceed_no_disagreement():
    runs = [_vote("PROCEED"), _vote("PROCEED"), _vote("PROCEED")]
    out = compute_tribunal_consensus(runs)
    assert out["ensemble_recommendation"] == "PROCEED"
    assert out["ensemble_consensus_reached"] is True
    assert out["high_disagreement"] is False
    assert out["agreement_ratio"] == 1.0
    assert HIGH_DISAGREEMENT_FLAG not in out["consensus_flags"]


def test_majority_proceed_minority_halt_flags_high_disagreement():
    runs = [
        _vote("PROCEED"),
        _vote("PROCEED"),
        _vote("HALT", flags=("P10_ROI_NEGATIVE",)),
    ]
    out = compute_tribunal_consensus(runs)
    assert out["ensemble_recommendation"] == "PROCEED"
    assert out["high_disagreement"] is True
    assert HIGH_DISAGREEMENT_FLAG in out["consensus_flags"]
    assert out["aggregated_risk_flags"] == {"P10_ROI_NEGATIVE": 1}


def test_tie_with_critical_halt_flag_resolves_to_halt():
    # 2 runs each: PROCEED vs HALT-with-critical-flag → HALT wins on conservatism
    runs = [
        _vote("PROCEED", consensus=False),
        _vote("HALT", consensus=False, flags=("P10_ROI_NEGATIVE",)),
    ]
    out = compute_tribunal_consensus(runs)
    # 2 runs => not "high_disagreement" by the ≥3-runs rule; conservative tie-break
    assert out["ensemble_recommendation"] == "HALT"


def test_consensus_weight_boost_for_internally_consistent_runs():
    # 2 CONDITIONAL (one with consensus boost) vs 2 PROCEED (no consensus)
    runs = [
        _vote("CONDITIONAL", consensus=True),
        _vote("CONDITIONAL", consensus=True),
        _vote("PROCEED", consensus=False),
        _vote("PROCEED", consensus=False),
    ]
    out = compute_tribunal_consensus(runs)
    # Weighted: CONDITIONAL=1.25+1.25=2.5; PROCEED=1+1=2 → CONDITIONAL wins.
    assert out["ensemble_recommendation"] == "CONDITIONAL"
    assert out["high_disagreement"] is True


def test_fold_consensus_downgrades_proceed_when_ensemble_says_conditional():
    base = {
        "recommendation": "PROCEED",
        "risk_flags": [],
        "consensus_reached": True,
        "rounds_completed": 2,
        "conditions": [],
    }
    summary = compute_tribunal_consensus(
        [_vote("PROCEED"), _vote("CONDITIONAL"), _vote("CONDITIONAL")]
    )
    folded = fold_consensus_into_verdict(base, summary)
    assert folded["recommendation"] == "CONDITIONAL"
    assert folded["ensemble_recommendation"] == "CONDITIONAL"
    assert folded["ensemble_high_disagreement"] is True
    assert HIGH_DISAGREEMENT_FLAG in folded["risk_flags"]


def test_fold_consensus_keeps_sticky_halt_with_critical_flag():
    base = {
        "recommendation": "HALT",
        "risk_flags": ["P10_ROI_NEGATIVE"],
        "consensus_reached": True,
        "rounds_completed": 1,
        "conditions": [],
    }
    summary = compute_tribunal_consensus(
        [_vote("HALT", flags=("P10_ROI_NEGATIVE",)), _vote("PROCEED"), _vote("PROCEED")]
    )
    folded = fold_consensus_into_verdict(base, summary)
    # Sticky-HALT rule: never upgrade away from HALT-with-critical-flag.
    assert folded["recommendation"] == "HALT"
    assert HIGH_DISAGREEMENT_FLAG in folded["risk_flags"]


def test_fold_consensus_no_op_for_single_run():
    base = {"recommendation": "PROCEED", "risk_flags": ["FOO"]}
    summary = compute_tribunal_consensus([_vote("PROCEED")])
    folded = fold_consensus_into_verdict(base, summary)
    # Single-run ensemble must not mutate the verdict.
    assert folded == base


def test_risk_flag_aggregation_counts_occurrences():
    runs = [
        _vote("CONDITIONAL", flags=("CAPEX_UNCERTAINTY_HIGH",)),
        _vote("CONDITIONAL", flags=("CAPEX_UNCERTAINTY_HIGH", "ROI_SPREAD_EXCESSIVE")),
        _vote("CONDITIONAL"),
    ]
    out = compute_tribunal_consensus(runs)
    assert out["aggregated_risk_flags"] == {
        "CAPEX_UNCERTAINTY_HIGH": 2,
        "ROI_SPREAD_EXCESSIVE": 1,
    }


def test_rounds_dispersion_metrics():
    runs = [
        _vote("PROCEED", rounds=1),
        _vote("PROCEED", rounds=2),
        _vote("PROCEED", rounds=3),
    ]
    out = compute_tribunal_consensus(runs)
    assert out["rounds_completed_mean"] == 2.0
    assert out["rounds_completed_stddev"] == pytest.approx(0.816, abs=0.01)


# ── Ensemble temperature plumbing (Step 3) ──────────────────────────────────


class _RecordingFakeLLM:
    """Fake LLM that records the temperature it was constructed with."""

    def __init__(self, temperature):
        self.temperature = temperature

    def invoke(self, _messages):
        from types import SimpleNamespace
        # Compliant content so the Constitutional critic doesn't trigger revisions
        # (we want one LLM call per agent per round).
        return SimpleNamespace(
            content=(
                "P50 ROI 18% with P10 8% and P90 26% spread. The P10_ROI_NEGATIVE flag "
                "is not present in this scenario. [PROCEED]"
            )
        )


def test_ensemble_temperature_spreads_across_runs(monkeypatch):
    """When ensemble_runs > 1, each run must receive a distinct, monotonically
    increasing debate-LLM temperature. Run 0 keeps the lowest temperature so the
    canonical transcript is the most deterministic of the ensemble.
    """
    import os
    monkeypatch.setenv("REOS_TRIBUNAL_ENSEMBLE_RUNS", "4")

    from src.agentic_layer.graph.agents import cfo_agent, risk_agent
    from src.agentic_layer.graph.agents import debate_orchestrator as orch
    from src.agentic_layer.graph.agents.tribunal_consensus import compute_tribunal_consensus

    recorded_temperatures: list[float | None] = []

    def _factory(*, temperature=None):
        recorded_temperatures.append(temperature)
        return _RecordingFakeLLM(temperature)

    monkeypatch.setattr(cfo_agent, "get_debate_llm", _factory)
    monkeypatch.setattr(risk_agent, "get_debate_llm", _factory)

    business_projection = {"summary": {"post_tax_roi_pct": 18.0}}
    master_plan = {
        "facilities": [{}],
        "financial_projection": {
            "projected_capex_eur": 25e6,
            "projected_revenue_eur": 8e6,
            "post_tax_profit_eur": 2.1e6,
            "post_tax_roi_pct": 18.0,
            "total_buildable_area_sqm": 180_000,
            "stochastic_metrics": {
                "post_tax_roi_P10": 8.0,
                "post_tax_roi_P50": 18.0,
                "post_tax_roi_P90": 26.0,
                "post_tax_profit_P10": 5e5,
            },
        },
    }
    sensitivity = {
        "post_tax_roi_P10": 8.0,
        "post_tax_roi_P50": 18.0,
        "post_tax_roi_P90": 26.0,
        "capex_P10_optimistic": 22e6,
        "capex_P50_expected": 25e6,
        "capex_P90_pessimistic": 30e6,
        "post_tax_profit_P10": 5e5,
        "metadata": {"simulations_run": 1000},
    }

    # Run 4 independent tribunals — recorded_temperatures should contain
    # 4 distinct values (one per run), repeated for each agent invocation.
    distinct_temps_seen: list[float] = []
    for idx in range(4):
        expected = orch._ensemble_temperature(idx)
        distinct_temps_seen.append(expected)

    # Build a state that drives the orchestrator into the ensemble path
    state = {
        "scenario_city": "TestCity",
        "scenario_country": "TestLand",
    }
    # Patch the backend-tool reads so we don't need real artefacts
    from types import SimpleNamespace
    monkeypatch.setattr(orch, "read_business_projection", SimpleNamespace(invoke=lambda _k: business_projection))
    monkeypatch.setattr(orch, "read_master_plan", SimpleNamespace(invoke=lambda _k: master_plan))
    monkeypatch.setattr(orch, "read_sensitivity_frontier", SimpleNamespace(invoke=lambda _k: sensitivity))

    result = orch.debate_tribunal(state)

    # Every run-temperature returned by _ensemble_temperature must be among the
    # captured factory calls (allowing duplicates across rounds + revisions).
    unique_recorded = {round(t, 4) for t in recorded_temperatures if t is not None}
    for expected in distinct_temps_seen:
        assert round(expected, 4) in unique_recorded, (
            f"Expected temperature {expected:.2f} not seen by LLM factory. "
            f"Got: {sorted(unique_recorded)}"
        )

    # Canonical run = run 0 → lowest temperature 0.10 in the primary verdict
    assert result["investment_verdict"]["debate_temperature"] == pytest.approx(0.10)
    # Ensemble metrics surfaced in the audit
    metrics = result["audits"]["optimization"]["metrics"]
    assert metrics["ensemble_runs"] == 4


def test_single_run_passes_none_temperature(monkeypatch):
    """When ensemble_runs == 1, the orchestrator must pass `temperature=None`
    so the LLM factory uses its calibrated default — preserving legacy behaviour.
    """
    import os
    monkeypatch.delenv("REOS_TRIBUNAL_ENSEMBLE_RUNS", raising=False)

    from src.agentic_layer.graph.agents import cfo_agent, risk_agent
    from src.agentic_layer.graph.agents import debate_orchestrator as orch

    recorded: list[float | None] = []

    def _factory(*, temperature=None):
        recorded.append(temperature)
        return _RecordingFakeLLM(temperature)

    monkeypatch.setattr(cfo_agent, "get_debate_llm", _factory)
    monkeypatch.setattr(risk_agent, "get_debate_llm", _factory)

    from types import SimpleNamespace
    monkeypatch.setattr(
        orch, "read_business_projection",
        SimpleNamespace(invoke=lambda _k: {"summary": {"post_tax_roi_pct": 18.0}}),
    )
    monkeypatch.setattr(
        orch, "read_master_plan",
        SimpleNamespace(invoke=lambda _k: {
            "facilities": [{}],
            "financial_projection": {
                "projected_capex_eur": 25e6, "projected_revenue_eur": 8e6,
                "post_tax_profit_eur": 2.1e6, "post_tax_roi_pct": 18.0,
                "total_buildable_area_sqm": 180_000,
                "stochastic_metrics": {"post_tax_roi_P10": 8.0, "post_tax_roi_P50": 18.0, "post_tax_roi_P90": 26.0},
            },
        }),
    )
    monkeypatch.setattr(
        orch, "read_sensitivity_frontier",
        SimpleNamespace(invoke=lambda _k: {
            "post_tax_roi_P10": 8.0, "post_tax_roi_P50": 18.0, "post_tax_roi_P90": 26.0,
            "capex_P10_optimistic": 22e6, "capex_P50_expected": 25e6, "capex_P90_pessimistic": 30e6,
            "metadata": {"simulations_run": 1000},
        }),
    )

    result = orch.debate_tribunal({"scenario_city": "TestCity", "scenario_country": "TestLand"})

    # Every captured temperature must be None (legacy single-run behaviour)
    assert all(t is None for t in recorded), (
        f"Expected all temperatures to be None in single-run mode, got: {recorded}"
    )
    assert result["investment_verdict"]["debate_temperature"] is None


def test_ensemble_temperature_clamps_to_unit_interval():
    """`_ensemble_temperature(i)` must stay within [0, 1] for any non-negative index."""
    from src.agentic_layer.graph.agents.debate_orchestrator import _ensemble_temperature

    for i in range(20):
        t = _ensemble_temperature(i)
        assert 0.0 <= t <= 1.0


def test_get_debate_llm_respects_temperature_override(monkeypatch):
    """`get_debate_llm(temperature=X)` should pass X to `build_debate_model`
    on the legacy path (the provider layer is default-ON now, so pin it off to
    exercise the legacy Claude builder this test covers)."""
    monkeypatch.setenv("REOS_TRIBUNAL_PROVIDER_LAYER", "0")
    from src.agentic_layer.graph.tools import llm_factory

    captured: dict[str, float] = {}

    def _fake_build(*, temperature):
        captured["temperature"] = temperature
        return object()

    monkeypatch.setattr(llm_factory, "has_llm_provider_keys", lambda: True)
    monkeypatch.setattr(llm_factory, "build_debate_model", _fake_build)

    llm_factory.get_debate_llm(temperature=0.42)
    assert captured["temperature"] == pytest.approx(0.42)

    # Override is clamped to [0, 1]
    llm_factory.get_debate_llm(temperature=3.0)
    assert captured["temperature"] == 1.0

    llm_factory.get_debate_llm(temperature=-0.5)
    assert captured["temperature"] == 0.0

    # No override → factory default
    llm_factory.get_debate_llm()
    assert captured["temperature"] == llm_factory.DEFAULT_DEBATE_TEMPERATURE
