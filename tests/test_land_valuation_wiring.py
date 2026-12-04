"""Phase 2 — valuation is computed inside the orchestrator and reaches the KG.

Hermetic (no network, no spend). Guards the fix that makes discovered candidates
carry real economics: the orchestrator scores every candidate with the
asset-class specialist *before* the KG-graft stage, writing the exact keys the
graft persists (``gdv`` / ``investment_score`` / ``valuation_reasoning`` /
``valuation_tier``). Previously valuation lived in the desk, read a
``land_candidates`` key the live discovery result never contains, ran after the
graft, and copied ``confidence`` into ``investment_score``.
"""
from __future__ import annotations

from types import SimpleNamespace

import pytest

from src.agentic_layer.land_discovery_orchestrator import (
    DiscoveryRunContext,
    LandDiscoveryOrchestrator,
)


def _ctx_with_candidates() -> DiscoveryRunContext:
    return DiscoveryRunContext(
        run_ref="t-1",
        country_iso2="MY",
        asset_class="industrial_land",
        land_candidates=[
            {"area_sqm": 10000, "price_per_sqm": 50, "latitude": 1.5, "longitude": 103.7},
            {"area_sqm": 25000, "price_per_sqm": 80, "latitude": 1.4, "longitude": 20.65958},
        ],
    )


def test_value_candidates_sets_real_economics_on_each_candidate() -> None:
    orch = LandDiscoveryOrchestrator()
    ctx = _ctx_with_candidates()
    state: dict = {"land_candidates": ctx.land_candidates}

    orch._value_candidates(ctx, state)

    for c in ctx.land_candidates:
        assert c.get("gdv") is not None and c["gdv"] > 0
        assert c.get("investment_score") is not None
        assert c.get("valuation_reasoning")
        assert c.get("valuation_tier")
    # state mirror updated so the graft stage (reads state["land_candidates"]) sees them
    assert state["land_candidates"] is ctx.land_candidates


def test_investment_score_is_the_computed_score_not_confidence(monkeypatch) -> None:
    """Regression for the desk block's bug: investment_score must be the computed
    score from verdict.inputs, not verdict.confidence."""
    orch = LandDiscoveryOrchestrator()
    ctx = _ctx_with_candidates()

    fake_verdict = SimpleNamespace(
        estimated_gdv=1_000_000.0,
        confidence=0.9,  # deliberately different from the real score
        inputs={"investment_score": 0.31},
        reasoning="because",
        tier=SimpleNamespace(value="scaled_estimate"),
    )
    fake_specialist = SimpleNamespace(estimate_land_value=lambda c: fake_verdict)
    monkeypatch.setattr(orch, "_specialist_for", lambda ac: fake_specialist)

    orch._value_candidates(ctx, {"land_candidates": ctx.land_candidates})

    for c in ctx.land_candidates:
        assert c["investment_score"] == 0.31  # inputs score, NOT confidence 0.9


def test_valuation_opt_out(monkeypatch) -> None:
    monkeypatch.setenv("REOS_DISCOVERY_VALUATION", "0")
    orch = LandDiscoveryOrchestrator()
    ctx = _ctx_with_candidates()
    orch._value_candidates(ctx, {"land_candidates": ctx.land_candidates})
    assert all("gdv" not in c for c in ctx.land_candidates)


def test_value_candidates_is_failsoft_per_candidate(monkeypatch) -> None:
    orch = LandDiscoveryOrchestrator()
    ctx = _ctx_with_candidates()

    def _raises(_c):
        raise RuntimeError("valuation blew up")

    monkeypatch.setattr(
        orch, "_specialist_for", lambda ac: SimpleNamespace(estimate_land_value=_raises)
    )
    # Must not raise — a bad valuation degrades to leaving the candidate unscored.
    orch._value_candidates(ctx, {"land_candidates": ctx.land_candidates})
    assert all(c.get("gdv") is None for c in ctx.land_candidates)


def test_desk_no_longer_reads_phantom_land_candidates_key() -> None:
    """The inert desk valuation block (read a key the live result never contains,
    ran after the graft, mislabelled the score) must be gone."""
    import inspect

    from src.runtime.swarm import asset_class_desk

    src = inspect.getsource(asset_class_desk)
    assert 'result.get("land_candidates"' not in src
    assert "verdict.confidence" not in src  # the mislabel is gone too
