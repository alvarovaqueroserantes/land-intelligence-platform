"""Single-parcel modular-home investment-thesis agent — offline tests.

Verifies: a thesis is produced from the deterministic inputs; money/score fields
are NEVER mutated (the 'no AI calculates money' invariant); no-LLM degrades to
None; and the orchestrator pass is flag-gated and feeds assessment_summary.
"""
from __future__ import annotations

from types import SimpleNamespace

from src.agentic_layer.agents.modular_investment_thesis_agent import ModularInvestmentThesisAgent


class _FakeLLM:
    def __init__(self, text: str):
        self.text = text
        self.seen = None

    def invoke(self, messages):
        self.seen = messages
        return SimpleNamespace(content=self.text)


def _candidate():
    return {
        "cadastral_reference": "CAD-7",
        "land_use_official": "residential",
        "registered_area_sqm": 1200,
        "gdv": 480000.0,
        "investment_score": 0.72,
        "total_asking_price": 210000.0,
        "currency": "EUR",
        "modular_suitability_score": 0.95,
        "modular_suitable": True,
        "modular_suitability_reasons": ["plot 1200 m² in the ideal modular range"],
        "rezoning_probability": 0.3,
        "listing_url": "https://portal.example/listing/7",
    }


def test_generate_thesis_returns_text_and_uses_facts():
    agent = ModularInvestmentThesisAgent()
    fake = _FakeLLM("Strong modular-home candidate: residential zoning, ideal 1200 m² plot, GDV €480k.")
    c = _candidate()
    thesis = agent.generate_thesis(c, llm=fake)
    assert thesis and "modular" in thesis.lower()
    # The prompt carried the deterministic facts (cadastre + financials + suitability).
    user_msg = fake.seen[1].content
    assert "CAD-7" in user_msg and "480000" in user_msg and "1200" in user_msg


def test_thesis_never_mutates_money_or_score_fields():
    agent = ModularInvestmentThesisAgent()
    c = _candidate()
    before = {k: c[k] for k in ("gdv", "investment_score", "total_asking_price")}
    agent.generate_thesis(c, llm=_FakeLLM("thesis text"))
    assert {k: c[k] for k in before} == before  # money/score untouched


def test_no_llm_returns_none(monkeypatch):
    # No injected llm + no configured provider → legacy builder yields None → None
    # (degrade, never raise). Force the offline path hermetically.
    monkeypatch.setenv("REOS_CATALOG_GOVERNS_DISCOVERY", "0")  # skip provider-layer routing
    agent = ModularInvestmentThesisAgent()
    monkeypatch.setattr(agent, "_legacy_llm", lambda: None)
    assert agent.generate_thesis(_candidate(), llm=None) is None


def test_orchestrator_thesis_pass_flag_gated(monkeypatch):
    from src.agentic_layer.land_discovery_orchestrator import LandDiscoveryOrchestrator

    orch = LandDiscoveryOrchestrator()
    ctx = SimpleNamespace(country_iso2="XX")
    state = {"land_candidates": [_candidate()]}

    monkeypatch.setattr(
        ModularInvestmentThesisAgent, "generate_thesis", lambda self, c, llm=None: "WHY HERE: strong."
    )

    monkeypatch.delenv("REOS_DISCOVERY_THESIS", raising=False)
    orch._write_theses(ctx, state)
    assert "investment_thesis" not in state["land_candidates"][0]  # flag off → no-op

    monkeypatch.setenv("REOS_DISCOVERY_THESIS", "1")
    orch._write_theses(ctx, state)
    c = state["land_candidates"][0]
    assert c["investment_thesis"] == "WHY HERE: strong."
    assert c["assessment_summary"] == "WHY HERE: strong."  # thesis feeds the summary
    assert c["gdv"] == 480000.0  # money still intact
