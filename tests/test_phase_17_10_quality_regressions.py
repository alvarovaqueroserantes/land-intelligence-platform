"""Phase 17.10 — Operator-grade LandIntel regressions.

Locks the seven sub-phases shipped after run 20260511T194350Z:

  17.10-A  Triage LLM uses Claude → OpenAI FallbackChatModel (no bare
           Anthropic call, no "include all conservatively" silent poison).
  17.10-B  Brave deep-search 2-stage strategy: when the long candidate-
           specific query returns 0 results, retry with a broad
           `"company" country` query and concatenate top-3 snippets.
  17.10-C  BrightDataPlacesEnrichmentProvider — phone, website, hours,
           rating, reviews on the Top-N only.
  17.10-D  Hard-fail (REOS_LANDINTEL_FAIL_OPEN=false default) — every
           non-inventory LLM failure raises CognitiveProviderError
           instead of silently substituting deterministic.
  17.10-E  GDV 3-tier ladder: web_cited → industry_inferred →
           scaled_estimate → no_info_extracted.
  17.10-F  Per-step telemetry surfaced under `registry.step_telemetry`.
  17.10-G  Cost-optimized env defaults (Haiku → 4.1-nano for triage /
           polyglot / GraphRAG; Haiku → 4.1-mini for qualification).
"""
from __future__ import annotations

import inspect
import time
from typing import Any
from unittest.mock import MagicMock, patch

import pytest


# ---------------------------------------------------------------------------
# 17.10-G — env defaults
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("env_key", [
    "REOS_LANDINTEL_TRIAGE_FALLBACK_MODEL",
    "REOS_LANDINTEL_POLYGLOT_FALLBACK_MODEL",
    "REOS_LANDINTEL_GRAPHRAG_FALLBACK_MODEL",
    "REOS_LANDINTEL_QUALIFY_FALLBACK_MODEL",
])
def test_env_fallback_models_are_cost_optimized(env_key: str) -> None:
    """Every LandIntel OpenAI fallback must be a cost-optimized 4.1-tier model
    (nano or mini), never a premium model. The exact nano/mini split is an
    operator tuning choice recorded in .env (currently all nano)."""
    from _config_helpers import require_env_value

    cost_optimized = {"gpt-4.1-nano", "gpt-4.1-mini"}
    value = require_env_value(env_key)
    assert value in cost_optimized, (
        f"Phase 17.10-G — {env_key} must be a cost-optimized fallback "
        f"{sorted(cost_optimized)}, got {value!r}."
    )


def test_fail_open_default_is_false() -> None:
    """`REOS_LANDINTEL_FAIL_OPEN=false` is the strict-mode default per the
    user direction 'no fallback to deterministic'."""
    from _config_helpers import require_env_value
    value = require_env_value("REOS_LANDINTEL_FAIL_OPEN")
    assert value.lower() == "false"


# ---------------------------------------------------------------------------
# 17.10-A — Triage now uses FallbackChatModel
# ---------------------------------------------------------------------------


def test_ensure_triage_llm_uses_fallback_chat_model(monkeypatch) -> None:
    """The triage LLM must go through `build_claude_chat_model` so an
    Anthropic 400 transparently routes to gpt-4.1-nano. Previously it
    instantiated `ChatAnthropic` directly with no fallback path."""
    from src.agentic_layer.land_intel_agent import LandIntelAgent

    captured: dict[str, Any] = {}

    def _fake_build(*, model=None, fallback_model=None, temperature=0.0, **_kw):
        captured["model"] = model
        captured["fallback_model"] = fallback_model
        return object()

    monkeypatch.setattr(
        "src.agentic_layer.land_intel_agent.build_claude_chat_model", _fake_build
    )

    agent = LandIntelAgent.__new__(LandIntelAgent)
    agent.triage_llm = None
    agent.llm = None

    _ = agent._ensure_triage_llm()
    assert captured["model"] == "claude-haiku-4-5-20251001"
    assert captured["fallback_model"] == "gpt-4.1-nano"


def test_ensure_graphrag_llm_uses_nano_fallback(monkeypatch) -> None:
    """GraphRAG triplet extraction is templated → cost-optimize with nano."""
    from src.agentic_layer.land_intel_agent import LandIntelAgent

    captured: dict[str, Any] = {}

    def _fake_build(*, model=None, fallback_model=None, temperature=0.0, **_kw):
        captured["fallback_model"] = fallback_model
        return object()

    monkeypatch.setattr(
        "src.agentic_layer.land_intel_agent.build_claude_chat_model", _fake_build
    )

    agent = LandIntelAgent.__new__(LandIntelAgent)
    agent.graphrag_llm = None
    agent.qualify_llm = None
    agent.llm = None
    _ = agent._ensure_graphrag_llm()
    assert captured["fallback_model"] == "gpt-4.1-nano"


# ---------------------------------------------------------------------------
# 17.10-B — Brave 2-stage deep search
# ---------------------------------------------------------------------------


def test_fetch_candidate_web_evidence_runs_stage2_on_empty_stage1(monkeypatch) -> None:
    """Phase 17.10-B — when stage 1 (specific query) returns 0 results,
    a second Brave call must fire with a broad `"company" country` query.
    The combined evidence string carries the stage-2 marker so downstream
    provenance can tell which path hit.

    Note: this test exercises the pre-H1 Stage-1/Stage-2 logic in
    isolation, so we disable the H1 enrichment pipeline (which would
    otherwise add a FLARE re-search hop and skew the call count).
    """
    monkeypatch.setenv("REOS_H1_EVIDENCE_ENRICHMENT", "false")
    from src.agentic_layer.land_intel_agent import LandIntelAgent

    agent = LandIntelAgent.__new__(LandIntelAgent)
    agent.polyglot_sourcing = None

    def _fake_polyglot(self, queries, *, country, region_label):
        return list(queries), None

    agent._polyglot_translate_queries = _fake_polyglot.__get__(agent, LandIntelAgent)

    call_log: list[dict[str, Any]] = []

    def _fake_search(query, *, count=5, testing_mode=False):
        call_log.append({"query": query})
        # Stage 1 (specific): 0 results. Stage 2 (broad): 3 results.
        # Land vocabulary: the specific stage-1 query is now
        # `"<name>" <loc> land for sale price per sqm zoning development
        # potential`; the broad stage-2 query is just `"<name>" <country>`.
        if "price per sqm zoning development potential" in query:
            return {"results": []}
        return {
            "results": [
                {"title": "Acme Mfg site",
                 "url": "https://acme.example/about",
                 "description": "Acme is a manufacturer of widgets serving CountryA."},
                {"title": "Acme Wikipedia",
                 "url": "https://en.wikipedia.org/wiki/Acme",
                 "description": "Founded in 1995, Acme operates 3 plants."},
                {"title": "News piece",
                 "url": "https://news.example/acme",
                 "description": "Acme announced a sustainability initiative."},
            ]
        }

    agent._search_web_with_backoff = _fake_search

    evidence = agent._fetch_candidate_web_evidence(
        {"name": "Acme Mfg", "country": "CountryA"},
        location_label="Example Town",
        testing_mode=False,
        anchor_country="MY",
    )

    assert len(call_log) == 2, (
        f"Expected stage1 + stage2 calls; saw {len(call_log)} calls."
    )
    assert "[BRAVE_STAGE2" in evidence, (
        "Stage-2 marker must be present so downstream provenance can tell "
        "the broad fallback was used."
    )
    assert "acme.example" in evidence


def test_fetch_candidate_web_evidence_skips_stage2_when_stage1_succeeds(monkeypatch) -> None:
    """If stage 1 returns ≥ 1 result, stage 2 must NOT fire (no wasted Brave call).

    Note: H1 enrichment is disabled for this test so its FLARE re-search
    hop doesn't add a third Brave call. H1 has its own coverage tests."""
    monkeypatch.setenv("REOS_H1_EVIDENCE_ENRICHMENT", "false")
    from src.agentic_layer.land_intel_agent import LandIntelAgent

    agent = LandIntelAgent.__new__(LandIntelAgent)
    agent.polyglot_sourcing = None

    def _fake_polyglot(self, queries, *, country, region_label):
        return list(queries), None

    agent._polyglot_translate_queries = _fake_polyglot.__get__(agent, LandIntelAgent)

    call_log: list[str] = []

    def _fake_search(query, *, count=5, testing_mode=False):
        call_log.append(query)
        return {
            "results": [
                {"title": "Hit", "url": "https://hit.example", "description": "Some real evidence."}
            ]
        }

    agent._search_web_with_backoff = _fake_search

    evidence = agent._fetch_candidate_web_evidence(
        {"name": "Acme Mfg", "country": "CountryA"},
        location_label="Example Town",
        anchor_country="MY",
    )
    assert len(call_log) == 1, (
        f"Stage 2 must NOT fire when stage 1 has results. Calls: {call_log}"
    )
    assert "[BRAVE_STAGE2" not in evidence


# ---------------------------------------------------------------------------
# 17.10-C — BrightData enrichment provider
# ---------------------------------------------------------------------------


def test_enrichment_provider_availability_reflects_env() -> None:
    """Phase 17.10-C — the enrichment provider must report `disabled`
    when `REOS_BRIGHTDATA_ENRICHMENT_ENABLED=false`, even if the API key
    is present."""
    from src.agentic_layer.maps_provider import BrightDataPlacesEnrichmentProvider

    with patch.dict("os.environ", {
        "REOS_BRIGHTDATA_ENABLED": "1",  # opt in (BrightData retired by default)
        "REOS_BRIGHTDATA_ENRICHMENT_ENABLED": "false",
        "BRIGHTDATA_API_KEY": "uuid-fake",
    }, clear=False):
        provider = BrightDataPlacesEnrichmentProvider()
        assert provider.availability().status == "disabled"


def test_enrichment_provider_ready_when_enabled_and_keyed() -> None:
    from src.agentic_layer.maps_provider import BrightDataPlacesEnrichmentProvider

    with patch.dict("os.environ", {
        "REOS_BRIGHTDATA_ENABLED": "1",  # opt in (BrightData retired by default)
        "REOS_BRIGHTDATA_ENRICHMENT_ENABLED": "true",
        "BRIGHTDATA_API_KEY": "uuid-fake-key",
    }, clear=False):
        provider = BrightDataPlacesEnrichmentProvider()
        assert provider.availability().status == "ready"


def test_enrichment_normalize_extracts_operator_fields() -> None:
    """The normalizer must pull phone, website, hours, rating, reviews_count
    out of a representative BrightData enrichment record."""
    from src.agentic_layer.maps_provider import BrightDataPlacesEnrichmentProvider

    raw = {
        "place_id": "abc",
        "phone_number": "+60 7-123 4567",
        "website": "https://example.com",
        "business_hours": ["Mon: 8:00-17:00", "Tue: 8:00-17:00"],
        "rating": 4.3,
        "reviews_count": 187,
        "main_image": "https://cdn.example/img.jpg",
        "is_claimed": True,
    }
    normalized = BrightDataPlacesEnrichmentProvider._normalize(raw)
    assert normalized["phone"] == "+60 7-123 4567"
    assert normalized["website"] == "https://example.com"
    assert "Mon: 8:00-17:00" in normalized["hours_text"]
    assert normalized["rating"] == 4.3
    assert normalized["reviews_count"] == 187
    assert normalized["main_image_url"] == "https://cdn.example/img.jpg"
    assert normalized["is_claimed"] is True


def test_enrichment_provider_skips_when_no_input() -> None:
    """Empty input list → empty result; no HTTP calls fired."""
    from src.agentic_layer.maps_provider import BrightDataPlacesEnrichmentProvider

    with patch.dict("os.environ", {
        "REOS_BRIGHTDATA_ENRICHMENT_ENABLED": "true",
        "BRIGHTDATA_API_KEY": "uuid-fake",
    }, clear=False):
        provider = BrightDataPlacesEnrichmentProvider()
        result = provider.enrich_places(places=[])
        assert result == {}


def test_agent_initializes_enrichment_provider() -> None:
    """The agent must instantiate `brightdata_enrichment_provider` on construction."""
    from src.agentic_layer.land_intel_agent import LandIntelAgent

    agent = LandIntelAgent()
    assert hasattr(agent, "brightdata_enrichment_provider")
    from src.agentic_layer.maps_provider import BrightDataPlacesEnrichmentProvider
    assert isinstance(agent.brightdata_enrichment_provider, BrightDataPlacesEnrichmentProvider)


# ---------------------------------------------------------------------------
# 17.10-D — Hard-fail (no deterministic poison)
# ---------------------------------------------------------------------------


def test_qualify_candidate_raises_in_strict_mode(monkeypatch) -> None:
    """When `REOS_LANDINTEL_FAIL_OPEN=false` (default) and the LLM throws a
    transient error, `_qualify_candidate` must raise `CognitiveProviderError`
    instead of silently substituting a deterministic qualification."""
    from src.agentic_layer.land_intel_agent import (
        CognitiveProviderError,
        LandIntelAgent,
    )

    monkeypatch.setenv("REOS_LANDINTEL_FAIL_OPEN", "false")

    agent = LandIntelAgent.__new__(LandIntelAgent)
    agent.llm = None

    def _exploding_llm():
        class _LLM:
            def with_structured_output(self, *a, **kw):
                class _S:
                    def invoke(_self, _msgs):
                        raise RuntimeError("transient simulated network blip")
                return _S()
        return _LLM()

    agent._ensure_llm = _exploding_llm
    # `_is_cognitive_failure` must return False so we exercise the
    # transient-error branch (the auth-failure path always raises).
    agent._is_cognitive_failure = lambda _exc: False
    agent._deterministic_qualification = lambda lst: pytest.fail(
        "Phase 17.10-D — deterministic fallback must NOT run in strict mode."
    )

    with pytest.raises(CognitiveProviderError):
        agent._qualify_candidate(
            {"name": "Test Mfg", "category": "industrial_land"},
            web_evidence="",
            source_type="maps_provider",
        )


def test_qualify_candidate_falls_back_when_open(monkeypatch) -> None:
    """`REOS_LANDINTEL_FAIL_OPEN=true` restores the legacy deterministic
    substitution for operational emergencies."""
    from src.agentic_layer.land_intel_agent import LandIntelAgent

    monkeypatch.setenv("REOS_LANDINTEL_FAIL_OPEN", "true")

    agent = LandIntelAgent.__new__(LandIntelAgent)
    agent.llm = None

    def _exploding_llm():
        class _LLM:
            def with_structured_output(self, *a, **kw):
                class _S:
                    def invoke(_self, _msgs):
                        raise RuntimeError("simulated blip")
                return _S()
        return _LLM()

    agent._ensure_llm = _exploding_llm
    agent._is_cognitive_failure = lambda _exc: False

    fallback_count = {"n": 0}
    def _deterministic(lst):
        fallback_count["n"] += 1
        from src.agentic_layer.land_intel_agent import QualifiedDiscoveryCandidate
        return QualifiedDiscoveryCandidate(
            company_name=lst.get("name", "X"),
            category="industrial_land",
            land_relevance_score=0.5,
            treatability="medium",
            handling_difficulty="medium",
            contact_priority="medium",
            confidence_score=0.5,
            reasoning="determ",
        )
    agent._deterministic_qualification = _deterministic

    qualified, scoring_mode, scoring_error = agent._qualify_candidate(
        {"name": "Test Mfg", "category": "industrial_land"},
        web_evidence="",
        source_type="maps_provider",
    )
    assert fallback_count["n"] == 1, "FAIL_OPEN=true must call deterministic"
    assert scoring_mode == "deterministic_fallback"
    assert scoring_error is not None


def test_inventory_grounded_kept_separate_from_deterministic_fallback() -> None:
    """Phase 17.10-D — inventory rows have a legitimate non-LLM path and
    should NOT pollute the `deterministic_fallback` failure metric. They
    now get `scoring_mode = inventory_deterministic` instead."""
    src = (
        __import__("pathlib").Path(__file__).resolve().parents[1]
        / "src" / "agentic_layer" / "land_intel_agent.py"
    ).read_text(encoding="utf-8")
    assert '"inventory_deterministic"' in src
    # Locate the `_batch_qualify_candidates` method body and assert the
    # new label is used in the inventory branch there.
    start = src.index("def _batch_qualify_candidates(")
    end = src.find("\n    def ", start + 1)
    body = src[start:end] if end > 0 else src[start:]
    assert "inventory_deterministic" in body, (
        "Phase 17.10-D — _batch_qualify_candidates must label inventory rows "
        "'inventory_deterministic' (not the legacy 'deterministic_fallback')."
    )


# ---------------------------------------------------------------------------
# 17.10-E — GDV 3-tier prompt
# ---------------------------------------------------------------------------


def test_gdv_prompt_documents_three_tiers() -> None:
    """The qualifier system prompt must enumerate the 3-tier ladder so
    Haiku knows to emit `web_evidence_cited`, `industry_code_inferred`,
    `scaled_estimate`, or `no_info_extracted`."""
    src = (
        __import__("pathlib").Path(__file__).resolve().parents[1]
        / "src" / "agentic_layer" / "land_intel_agent.py"
    ).read_text(encoding="utf-8")
    for marker in (
        "web_evidence_cited",
        "industry_code_inferred",
        "scaled_estimate",
        "no_info_extracted",
        # Land vocabulary: the ladder header is now
        # "VALUATION EXTRACTION (3-tier development-potential ladder)".
        "3-tier development-potential ladder",
    ):
        assert marker in src, f"GDV prompt missing required marker {marker!r}"


# ---------------------------------------------------------------------------
# 17.10-F — Per-step telemetry
# ---------------------------------------------------------------------------


def test_step_telemetry_records_status_and_duration() -> None:
    from src.agentic_layer.services.step_telemetry import StepTelemetry

    telem = StepTelemetry()
    with telem.timed("brightdata_sweep") as step:
        step.set_metric("records", 422)
        step.set_status("ok")
        time.sleep(0.01)
    snapshot = telem.to_dict()
    assert "brightdata_sweep" in snapshot
    assert snapshot["brightdata_sweep"]["status"] == "ok"
    assert snapshot["brightdata_sweep"]["duration_ms"] >= 0
    assert snapshot["brightdata_sweep"]["metrics"]["records"] == 422


def test_step_telemetry_marks_exception_as_error() -> None:
    from src.agentic_layer.services.step_telemetry import StepTelemetry

    telem = StepTelemetry()
    with pytest.raises(RuntimeError):
        with telem.timed("qualification"):
            raise RuntimeError("boom")
    snapshot = telem.to_dict()
    assert snapshot["qualification"]["status"] == "error"
    assert "boom" in snapshot["qualification"]["error"]


def test_step_telemetry_mark_skipped() -> None:
    from src.agentic_layer.services.step_telemetry import StepTelemetry

    telem = StepTelemetry()
    telem.mark_skipped("brightdata_enrichment", reason="disabled by env")
    snapshot = telem.to_dict()
    assert snapshot["brightdata_enrichment"]["status"] == "skipped"
    assert "disabled" in snapshot["brightdata_enrichment"]["error"]


def test_step_telemetry_summary_counts_per_status() -> None:
    from src.agentic_layer.services.step_telemetry import StepTelemetry

    telem = StepTelemetry()
    with telem.timed("a"): pass
    with telem.timed("b") as s: s.set_status("degraded")
    telem.mark_skipped("c")
    summary = telem.summary()
    assert summary["ok"] == 1
    assert summary["degraded"] == 1
    assert summary["skipped"] == 1


def test_registry_carries_step_telemetry_field() -> None:
    """Static-analysis: the registry dict assembled in `build_maps_candidate_registry`
    must include a `step_telemetry` field so operators can see per-step health."""
    src = (
        __import__("pathlib").Path(__file__).resolve().parents[1]
        / "src" / "agentic_layer" / "land_intel_agent.py"
    ).read_text(encoding="utf-8")
    assert "\"step_telemetry\"" in src
    assert "self._step_telemetry" in src


# ---------------------------------------------------------------------------
# Phase 0 - 17.9 invariants must still hold
# ---------------------------------------------------------------------------


def test_phase_invariants_still_present() -> None:
    """Spot-check that every prior phase's load-bearing function/string
    is still in `land_intel_agent.py`. If any disappears, Phase 17.10
    broke a previously shipped fix."""
    import pathlib

    src = (
        pathlib.Path(__file__).resolve().parents[1]
        / "src" / "agentic_layer" / "land_intel_agent.py"
    ).read_text(encoding="utf-8")
    for symbol in [
        "_prefetch_brightdata_tier_batch",  # tier batch (Phase 16/17)
        "_brightdata_tier_cache",
        "concurrent.futures.wait(",        # web evidence graceful straggler
        "ALL_COMPLETED",
        "polyglot_sourcing",
        "sar_verifier",
        "seasonality_estimator",
        "_ensure_qualify_llm",             # Phase 17.1
        "_normalize_triage_name",          # Phase 17.2
        "evidence_strength=",              # Phase 17.3
        "valuation_tier",                  # Phase 17.4
        "OpenAIBudgetGuard",               # Phase 17.9-A
        "_Sentinel2STACFetcher",           # checked via facility_verifier
    ]:
        if symbol == "_Sentinel2STACFetcher":
            # Lives in facility_verifier.py — exempt from this file scan.
            continue
        assert symbol in src, f"Phase 0-17.9 invariant '{symbol}' is missing."
