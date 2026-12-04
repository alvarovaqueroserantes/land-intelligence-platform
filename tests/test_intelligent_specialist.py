"""P8 — IntelligentSpecialistAgent regression tests.

Locks the multi-step pipeline:

  1. **KG-prior** emitted when ``entity_capacity_kg`` already has a
     stronger record for this entity. The verdict's ``reasoning`` field
     references the prior run_ref and ``provenance_trail`` carries a
     ``kg_prior_lookup`` row.
  2. **Web-evidence Tier-1** still works (regex). Reasoning explains why.
  3. **Registry enricher** picked up when a subclass supplies one.
  4. **LLM reasoning** consumed via stub; payload-parse path covered.
  5. **Deterministic floor** runs when every higher path misses.

Every test injects controlled stubs so it does NOT require a live LLM or
a populated KG — the unit suite stays fast (< 1 s) and hermetic.
"""
from __future__ import annotations

import json
from typing import Any

import pytest

from src.agentic_layer.specialists._base import (
    ValuationTier,
    LandValuationVerdict,
)
from src.agentic_layer.specialists._intelligent_base import (
    IntelligentSpecialistAgent,
)


# ─────────────────────────────────────────────────────────────────────
# Helper: a minimal subclass that exposes every override the base class
# expects.
# ─────────────────────────────────────────────────────────────────────


class _FakeCommercialLand(IntelligentSpecialistAgent):
    optimizer_category = "commercial_land"
    enable_llm_reasoning = True

    def __init__(self, *, llm_stub=None, enrichers=()):
        self._llm_stub = llm_stub
        self._injected_enrichers = list(enrichers)

    def _load_corpus_block(self) -> dict[str, Any]:
        # This fake specialist runs corpus-absent (no valuation_factors /
        # price_bounds), so the pipeline assertions exercise the raw
        # LLM / registry / deterministic values without a constitutional clamp.
        return {}

    def _resolve_llm(self):
        return self._llm_stub

    def _enrichers(self):
        return list(self._injected_enrichers)

    def _llm_reasoning_prompt(self) -> str:
        return "TEST CATEGORY PROMPT — industrial land"

    def _deterministic_estimate(self, candidate: dict[str, Any]) -> LandValuationVerdict:
        return LandValuationVerdict(
            estimated_gdv=120.0,
            tier=ValuationTier.SCALED_ESTIMATE,
            confidence=0.45,
            citation="test_floor",
            method_detail="test deterministic floor",
            inputs={"path": "test_floor"},
            factor_block={},
        )


# ─────────────────────────────────────────────────────────────────────
# 1 · KG prior path
# ─────────────────────────────────────────────────────────────────────


class _FakeKGRecord:
    canonical_name = "ACME Food Court"
    h3_r10_cell = "8a2a1072b59ffff"
    category = "commercial_land"
    estimated_gdv = 240.0
    confidence = 0.78
    valuation_tier = "public_registry_lookup"
    citation = "AgencyH ledger 2024"
    sources = ("agencyh",)
    run_ref = "prior_run_2026"
    first_seen_utc = "2026-04-15T10:11:12+00:00"
    last_seen_utc = "2026-05-30T22:00:00+00:00"


class _FakeKG:
    def seed_from_kg(self, candidate):
        return _FakeKGRecord()


def test_kg_prior_emits_verdict_with_run_ref_reasoning(monkeypatch):
    monkeypatch.setattr(
        "src.agentic_layer.services.entity_capacity_kg.get_entity_capacity_kg",
        lambda: _FakeKG(),
    )
    specialist = _FakeCommercialLand()
    verdict = specialist.estimate_land_value(
        {"company_name": "ACME Food Court"}, evidence_items=[],
    )
    assert verdict.tier == ValuationTier.PUBLIC_REGISTRY_LOOKUP
    assert verdict.estimated_gdv == 240.0
    assert "prior_run_2026" in verdict.reasoning
    assert "KG prior" in verdict.reasoning
    # The trail must contain the kg_prior_lookup step with `hit`.
    steps = [row.get("step") for row in verdict.provenance_trail]
    assert "kg_prior_lookup" in steps
    hit_row = next(r for r in verdict.provenance_trail if r["step"] == "kg_prior_lookup")
    assert hit_row["result"] == "hit"


def test_kg_prior_miss_falls_through(monkeypatch):
    class _MissKG:
        def seed_from_kg(self, candidate):
            return None
    monkeypatch.setattr(
        "src.agentic_layer.services.entity_capacity_kg.get_entity_capacity_kg",
        lambda: _MissKG(),
    )
    specialist = _FakeCommercialLand()  # no LLM stub → falls to deterministic
    verdict = specialist.estimate_land_value({"company_name": "Mystery"}, evidence_items=[])
    assert verdict.tier == ValuationTier.SCALED_ESTIMATE
    # Trail records the miss + the deterministic floor.
    steps = [row.get("step") for row in verdict.provenance_trail]
    assert "kg_prior_lookup" in steps
    assert "deterministic_factor_floor" in steps


# ─────────────────────────────────────────────────────────────────────
# 2 · Web-evidence Tier-1
# ─────────────────────────────────────────────────────────────────────


def test_web_evidence_tier1_explicit_volume(monkeypatch):
    monkeypatch.setattr(
        "src.agentic_layer.services.entity_capacity_kg.get_entity_capacity_kg",
        lambda: None,
    )
    specialist = _FakeCommercialLand()
    evidence = [{
        "source": "brave",
        "url": "https://example.com/news",
        "snippet": "The collector handles 50 tonnes per day across Region A.",
    }]
    verdict = specialist.estimate_land_value(
        {"company_name": "BigCollector Ltd"}, evidence_items=evidence,
    )
    assert verdict.tier == ValuationTier.WEB_EVIDENCE_CITED
    assert verdict.estimated_gdv is not None
    assert verdict.estimated_gdv > 1000  # 50 t/day × 30
    assert "Cited web-evidence verdict" in verdict.reasoning
    assert verdict.citation and "example.com" in verdict.citation


# ─────────────────────────────────────────────────────────────────────
# 3 · Registry enricher
# ─────────────────────────────────────────────────────────────────────


class _FakeRegistryEnricher:
    def lookup(self, candidate):
        return {
            "gdv": 555.0,
            "confidence": 0.82,
            "citation": "TestRegistry-2024 row #42",
            "registry_source": "TestRegistry-2024",
            "match_quality": "exact",
        }


def test_registry_enricher_emits_tier2_verdict(monkeypatch):
    monkeypatch.setattr(
        "src.agentic_layer.services.entity_capacity_kg.get_entity_capacity_kg",
        lambda: None,
    )
    specialist = _FakeCommercialLand(enrichers=[_FakeRegistryEnricher()])
    verdict = specialist.estimate_land_value(
        {"company_name": "Targeted Co"}, evidence_items=[],
    )
    assert verdict.tier == ValuationTier.PUBLIC_REGISTRY_LOOKUP
    assert verdict.estimated_gdv == 555.0
    assert "Public-registry consensus" in verdict.reasoning
    assert "TestRegistry-2024" in verdict.reasoning


# ─────────────────────────────────────────────────────────────────────
# 4 · LLM reasoning path
# ─────────────────────────────────────────────────────────────────────


class _LLMStubResult:
    def __init__(self, payload: dict):
        self.content = json.dumps(payload)


class _LLMStub:
    def __init__(self, payload: dict):
        self._payload = payload

    def invoke(self, messages):
        return _LLMStubResult(self._payload)


def test_llm_reasoning_path_parses_payload(monkeypatch):
    monkeypatch.setattr(
        "src.agentic_layer.services.entity_capacity_kg.get_entity_capacity_kg",
        lambda: None,
    )
    llm = _LLMStub({
        "estimated_gdv": 380.0,
        "tier": "scaled_estimate",
        "confidence": 0.62,
        "citation": "AgencyH 2024 Annual Report § 4.2",
        "reasoning": (
            "**Catchment analysis.** Restaurant cluster across Example Town-Example Town "
            "with ~120 outlets; per-venue 25 kg/day yields 90 t/month at a "
            "50% capture share — well within the constitutional bound."
        ),
        "method_detail": "catchment density × capture share",
    })
    specialist = _FakeCommercialLand(llm_stub=llm)
    verdict = specialist.estimate_land_value(
        {"company_name": "Example Town Cluster"},
        evidence_items=[{"source": "brave", "url": "x", "snippet": "Example Town food cluster"}],
    )
    assert verdict.tier == ValuationTier.SCALED_ESTIMATE
    assert verdict.estimated_gdv == 380.0
    assert "Example Town" in verdict.reasoning
    assert verdict.citation == "AgencyH 2024 Annual Report § 4.2"
    steps = [row.get("step") for row in verdict.provenance_trail]
    assert "llm_reasoning" in steps


def test_llm_returns_garbage_falls_through_to_floor(monkeypatch):
    monkeypatch.setattr(
        "src.agentic_layer.services.entity_capacity_kg.get_entity_capacity_kg",
        lambda: None,
    )

    class _GarbageLLM:
        def invoke(self, messages):
            class _R:
                content = "not json at all, oops"
            return _R()

    specialist = _FakeCommercialLand(llm_stub=_GarbageLLM())
    verdict = specialist.estimate_land_value(
        {"company_name": "Test"}, evidence_items=[],
    )
    assert verdict.tier == ValuationTier.SCALED_ESTIMATE  # deterministic floor
    assert "Deterministic factor-scaling estimate" in verdict.reasoning


# ─────────────────────────────────────────────────────────────────────
# 5 · LandValuationVerdict reasoning + provenance_trail fields
# ─────────────────────────────────────────────────────────────────────


def test_gdv_verdict_carries_reasoning_and_trail():
    v = LandValuationVerdict(
        estimated_gdv=100.0,
        tier=ValuationTier.SCALED_ESTIMATE,
        confidence=0.5,
        citation="test",
        method_detail="test",
        reasoning="**A brief.**",
        provenance_trail=(
            {"step": "kg_prior_lookup", "result": "miss"},
            {"step": "deterministic_factor_floor", "tier": "scaled_estimate"},
        ),
    )
    audit = v.to_audit_dict()
    assert audit["reasoning"] == "**A brief.**"
    assert len(audit["provenance_trail"]) == 2
    assert audit["provenance_trail"][0]["step"] == "kg_prior_lookup"
