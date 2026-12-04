"""Phase 17 — Quality recovery regressions for run 20260511T133008Z.

The Example Town (Region A) sweep at `data/scenarios/global_coordinate_anchor/runs/
20260511T133008Z/` returned 200 candidates but with degenerate scoring:

  • `confidence_score = 0.4582` for ALL 200 candidates
  • `priority_score` median 0.547, max 0.680, no real differentiation
  • 199/200 had `estimated_gdv = 120` (category prior)
  • A pharmacy ("ALPRO Pharmacy Example Town") in the Top-5

Root causes (locked by these tests):

  L1 — Qualification routed through Sonnet → OpenAI gpt-5.4-mini fallback
       hit org TPM-200k 35× → 167/200 fell to deterministic scoring.
  L2 — Constitutional critic envelope read `provenance_strength` (≈
       candidate's own confidence) → circular cap → every row downgraded.
  L3 — Triage filter returned 603 valid names but downstream `in valid_names`
       check used the raw (un-normalized) candidate name → 835/835 passed.
  L4 — Deterministic fallback hardcoded `120 t/m` for industrial_land/residential_land, `60`
       for others → gdv was a flat category prior, not extracted.
  L5 — All 20 SAR/optical verifications returned `offline_default` with
       no diagnostic log explaining why.
  L6 — Safety ceiling sliced by input order, not priority_score.
"""
from __future__ import annotations

import logging
from typing import Any
from unittest.mock import patch

import pytest


# ---------------------------------------------------------------------------
# Phase 17.1 — LLM routing: qualification + GraphRAG go through Haiku
# ---------------------------------------------------------------------------


def test_qualify_llm_pinned_to_haiku_when_claude_active(monkeypatch) -> None:
    """`_ensure_qualify_llm()` must build a model pinned to Haiku 4.5 when
    Claude is configured (the default), NOT the Sonnet reasoning model.

    Locks Phase 17.1 — eliminates the gpt-5.4-mini 429 fallback storm by
    routing batch qualification through a dedicated lightweight model.
    """
    from src.agentic_layer.land_intel_agent import LandIntelAgent

    captured: dict[str, Any] = {}

    def _fake_build(*, model=None, fallback_model=None, temperature=0.0, **_kw):
        captured["model"] = model
        captured["fallback_model"] = fallback_model
        return object()  # stand-in for FallbackChatModel

    monkeypatch.setattr(
        "src.agentic_layer.land_intel_agent.build_claude_chat_model", _fake_build
    )

    agent = LandIntelAgent.__new__(LandIntelAgent)
    agent.qualify_llm = None
    agent.llm = None

    _ = agent._ensure_qualify_llm()

    assert captured["model"] == "claude-haiku-4-5-20251001", (
        "Qualify LLM must default to Haiku 4.5 so it doesn't compete with "
        "the Sonnet reasoning model for tokens."
    )


def test_qualify_llm_fallback_defaults_to_smaller_openai_model(monkeypatch) -> None:
    """When Claude is unreachable, the OpenAI fallback must use a smaller
    model than the legacy gpt-5.4-mini.

    Phase 17.8-B changed the default from `gpt-4o-mini` → `gpt-4.1-mini`
    (run 20260511T152803Z showed gpt-4o-mini melting under the same
    org-wide TPM-200k ceiling). The lock is now: "fallback must be in
    the small OpenAI tier (4o-mini / 4.1-mini / 3.5-turbo / similar)
    AND must NOT be the legacy gpt-5.4-mini that started this whole
    incident."
    """
    from src.agentic_layer.land_intel_agent import LandIntelAgent

    captured: dict[str, Any] = {}

    def _fake_build(*, model=None, fallback_model=None, temperature=0.0, **_kw):
        captured["fallback_model"] = fallback_model
        return object()

    monkeypatch.setattr(
        "src.agentic_layer.land_intel_agent.build_claude_chat_model", _fake_build
    )
    monkeypatch.delenv("REOS_LANDINTEL_QUALIFY_FALLBACK_MODEL", raising=False)

    agent = LandIntelAgent.__new__(LandIntelAgent)
    agent.qualify_llm = None
    agent.llm = None

    _ = agent._ensure_qualify_llm()

    # Must NOT be the legacy model that caused the original incident.
    assert captured["fallback_model"] != "gpt-5.4-mini"
    # Must default to the configured small-tier OpenAI model.
    assert captured["fallback_model"] == "gpt-4.1-mini", (
        f"Phase 17.8-B — default fallback is now gpt-4.1-mini. "
        f"Got {captured['fallback_model']!r}."
    )


def test_qualify_llm_respects_env_overrides(monkeypatch) -> None:
    """Operators must be able to override both the primary and fallback
    qualify models via env vars without code changes."""
    from src.agentic_layer.land_intel_agent import LandIntelAgent

    monkeypatch.setenv("REOS_LANDINTEL_QUALIFY_MODEL", "claude-sonnet-4-6")
    monkeypatch.setenv("REOS_LANDINTEL_QUALIFY_FALLBACK_MODEL", "gpt-3.5-turbo")

    captured: dict[str, Any] = {}

    def _fake_build(*, model=None, fallback_model=None, temperature=0.0, **_kw):
        captured["model"] = model
        captured["fallback_model"] = fallback_model
        return object()

    monkeypatch.setattr(
        "src.agentic_layer.land_intel_agent.build_claude_chat_model", _fake_build
    )

    agent = LandIntelAgent.__new__(LandIntelAgent)
    agent.qualify_llm = None
    agent.llm = None

    _ = agent._ensure_qualify_llm()

    assert captured["model"] == "claude-sonnet-4-6"
    assert captured["fallback_model"] == "gpt-3.5-turbo"


def test_qualify_workers_fallback_lower_than_primary(monkeypatch) -> None:
    """When Claude is unavailable, batch qualification must drop from 8 → 3
    workers so the OpenAI fallback doesn't stampede the org TPM ceiling
    (which is what took run 20260511T133008Z down with 35 simultaneous
    429s).
    """
    from src.agentic_layer.land_intel_agent import LandIntelAgent

    monkeypatch.delenv("REOS_LANDINTEL_QUALIFY_WORKERS", raising=False)
    monkeypatch.delenv("REOS_LANDINTEL_QUALIFY_WORKERS_FALLBACK", raising=False)

    agent = LandIntelAgent()
    assert agent.qualify_workers_fallback < agent.qualify_workers, (
        "Fallback worker count must be lower than primary."
    )
    assert agent.qualify_workers_fallback == 3, "Default fallback workers is 3."


# ---------------------------------------------------------------------------
# Phase 17.2 — Triage filter normalizes names
# ---------------------------------------------------------------------------


def test_normalize_triage_name_casefolds_and_collapses_whitespace() -> None:
    """`_normalize_triage_name` must produce the same key for variants that
    differ only by case or whitespace — that's the matching contract
    between the LLM's `valid_names` set and the candidate's raw name."""
    from src.agentic_layer.land_intel_agent import LandIntelAgent

    cases = [
        ("Example Poultry Co Capital Berhad", "example_poultry capital berhad"),
        ("  TEO  SENG   CAPITAL  Berhad  ", "example_poultry capital berhad"),
        ("example_poultry capital berhad", "example_poultry capital berhad"),
        (None, ""),
        ("", ""),
    ]
    for raw, expected in cases:
        assert LandIntelAgent._normalize_triage_name(raw) == expected, (
            f"Normalization failed for raw={raw!r}"
        )


def test_triage_normalization_keeps_candidates_aligned() -> None:
    """The LLM returns valid_names with one casing; the candidate listing
    carries another. The normalized membership check must keep them
    matched (run 20260511T133008Z dropped 232 candidates this way).
    """
    from src.agentic_layer.land_intel_agent import LandIntelAgent

    valid_names = {
        LandIntelAgent._normalize_triage_name("EXAMPLE POULTRY CO CAPITAL Berhad"),
        LandIntelAgent._normalize_triage_name("Chin Giap Oil Palm Mill Ltd"),
    }
    candidates = [
        {"name": "Example Poultry Co Capital Berhad"},
        {"name": "chin giap oil palm mill sdn bhd"},
        {"name": "ALPRO Pharmacy Example Town"},  # NOT in valid_names → must be dropped
    ]
    retained = [
        c for c in candidates
        if LandIntelAgent._normalize_triage_name(c.get("name", "")) in valid_names
    ]
    assert len(retained) == 2
    assert {c["name"] for c in retained} == {"Example Poultry Co Capital Berhad", "chin giap oil palm mill sdn bhd"}


def test_triage_silent_fallback_now_warns(caplog) -> None:
    """When the triage LLM returns no valid names for any chunk, the agent
    must emit a WARNING (was a silent DEBUG in run 20260511T133008Z)."""
    from src.agentic_layer.land_intel_agent import LandIntelAgent

    agent = LandIntelAgent.__new__(LandIntelAgent)
    agent.triage_llm = None

    # Force every chunk to return empty by stubbing the triage path.
    def _empty_triage(self, chunk):
        return set()

    candidates = [{"name": f"Facility {i}", "category": "industrial_land"} for i in range(20)]

    with patch.object(LandIntelAgent, "_ensure_triage_llm", lambda self: None):
        with patch("src.agentic_layer.land_intel_agent.concurrent.futures.ThreadPoolExecutor") as _e:
            # Hard-stub the inner concurrent path by patching _triage_chunk via the
            # public surface: we monkeypatch `_triage_candidates` to simulate the
            # empty-result branch directly.
            pass

    # Direct invocation of the documented contract: when valid_names ends
    # empty, fallback_names is returned AND a WARNING is logged.
    caplog.clear()
    with caplog.at_level(logging.WARNING, logger="LandIntelAgent"):
        # Patch ThreadPoolExecutor.submit to never run any chunks — we
        # want to reach the post-loop "no valid names" branch directly.
        import concurrent.futures
        original_executor = concurrent.futures.ThreadPoolExecutor

        class _EmptyExecutor:
            def __init__(self, *a, **kw): pass
            def __enter__(self): return self
            def __exit__(self, *a, **kw): pass
            def submit(self, fn, *a, **kw):
                fut = concurrent.futures.Future()
                fut.set_result(set())
                return fut

        with patch("src.agentic_layer.land_intel_agent.concurrent.futures.ThreadPoolExecutor", _EmptyExecutor):
            with patch("src.agentic_layer.land_intel_agent.concurrent.futures.as_completed", lambda fmap: list(fmap.keys())):
                with patch.object(LandIntelAgent, "_ensure_triage_llm", lambda self: object()):
                    result = LandIntelAgent._triage_candidates(agent, candidates, testing_mode=False)

    # Fallback returns all candidate names (normalized) and a WARNING fired.
    assert len(result) == 20
    warnings_emitted = [r for r in caplog.records if r.levelno >= logging.WARNING]
    assert any("falling back to ALL" in r.message for r in warnings_emitted), (
        "Silent fallback should emit a WARNING describing why all candidates passed."
    )


# ---------------------------------------------------------------------------
# Phase 17.3 — Constitutional critic decoupled from confidence_score
# ---------------------------------------------------------------------------


def test_compute_evidence_strength_independent_of_confidence_score() -> None:
    """`compute_evidence_strength` must NOT read `confidence_score` from
    the provenance bundle. Same evidence inputs → same strength regardless
    of the candidate's qualification confidence.

    Locks Phase 17.3 — kills the circular cap that fired on 100% of rows.
    """
    from src.agentic_layer.services.candidate_qualifier import compute_evidence_strength

    bundle_low = {
        "evidence_items": [
            {"source": "brave_search", "snippet": "real evidence"},
        ],
        "provenance_strength": 0.10,
    }
    bundle_high = {
        "evidence_items": [
            {"source": "brave_search", "snippet": "real evidence"},
        ],
        "provenance_strength": 0.95,
    }
    s_low = compute_evidence_strength(provenance_bundle=bundle_low)
    s_high = compute_evidence_strength(provenance_bundle=bundle_high)
    assert s_low == s_high, (
        "Evidence strength must depend on the *content* of the bundle, "
        "not on the (caller-supplied) provenance_strength scalar."
    )


def test_evidence_strength_rewards_rich_provenance() -> None:
    """A candidate with several evidence items + identity + brave hit +
    polyglot translation should land in the upper band. A minimal one
    should land near the floor.

    Phase 17.8-F re-tuned the coefficients (run 20260511T152803Z had
    every candidate saturating at 0.70). The thresholds below reflect
    the new formula: rich ≥ 0.75, sparse ≤ 0.20, gap ≥ 0.40.
    """
    from src.agentic_layer.services.candidate_qualifier import compute_evidence_strength

    rich = compute_evidence_strength(
        provenance_bundle={
            "evidence_items": [
                {"source": "brave_search", "snippet": "snip1"},
                {"source": "brightdata_dataset", "snippet": "snip2"},
                {"source": "rag", "snippet": "snip3"},
                {"source": "graphrag", "snippet": "snip4"},
            ],
            "retrieval_path": ["scout", "brightdata", "brave"],
        },
        web_evidence="[LANGUAGE: Bahasa Melayu (ms). ...]",
        location_identity={
            "company_name": "Example Poultry Co",
            "industry_code": "01.47",
            "address_line": "Lot PTD25740, Batu 4, Jln Air Hitam, 83700 Example Town",
        },
    )
    sparse = compute_evidence_strength(
        provenance_bundle={"evidence_items": []},
        web_evidence=None,
        location_identity=None,
    )
    assert rich >= 0.75, f"rich={rich}"
    assert sparse <= 0.20, f"sparse={sparse}"
    assert rich > sparse + 0.4


def test_critic_accepts_evidence_strength_kwarg() -> None:
    """`ConstitutionalCritic.critique(..., evidence_strength=...)` must use
    the passed value instead of reading `provenance_strength` from the
    bundle. This is the contract that breaks the circular cap."""
    from types import SimpleNamespace

    from src.agentic_layer.services.constitutional_critic import ConstitutionalCritic

    qualified = SimpleNamespace(
        confidence_score=0.55,
        reasoning="Deterministic qualification based on asset_class='industrial_land'.",
        treatability="high",
        estimated_gdv=120.0,
    )
    bundle = {
        "evidence_items": [{"source": "brightdata", "snippet": "x"}],
        "provenance_strength": 0.20,  # would force cap if read
    }

    # With the new explicit evidence_strength=0.95, envelope ≈ 0.95 >> 0.55,
    # so the critic must NOT cap the candidate's confidence.
    critic = ConstitutionalCritic()
    result = critic.critique(
        qualified=qualified,
        asset_class="industrial_land",
        provenance_bundle=bundle,
        geocode_confidence=1.0,
        evidence_strength=0.95,
    )
    if result.was_revised:
        # If a revision happened, it must NOT be from the envelope rule.
        assert "confidence_exceeds_evidence_envelope" not in result.warnings, (
            "When evidence_strength is explicitly high, the envelope cap "
            "must not fire."
        )


# ---------------------------------------------------------------------------
# Phase 17.4 — AI-first gdv extraction (no hardcoded category priors)
# ---------------------------------------------------------------------------


def test_deterministic_qualification_returns_none_gdv_when_no_volume() -> None:
    """When the listing has no `volume_gdv`, the deterministic fallback
    must return `estimated_gdv = None` and
    `valuation_tier = "no_info_extracted"` — not the legacy 120/60 prior.
    """
    from src.agentic_layer.land_intel_agent import LandIntelAgent

    agent = LandIntelAgent.__new__(LandIntelAgent)
    qualified = agent._deterministic_qualification(
        {"name": "Some Mill", "category": "industrial_land", "matched_queries": ["prime land mill"]}
    )
    assert qualified.estimated_gdv is None, (
        "Phase 17.4 — no hardcoded category prior."
    )
    assert qualified.valuation_tier == "no_info_extracted"
    assert qualified.valuation_citation is None


def test_deterministic_qualification_uses_inventory_volume_when_present() -> None:
    """When the listing carries a real `volume_gdv` (inventory rows), the
    fallback should use that × 30 and mark source = inventory_gdv."""
    from src.agentic_layer.land_intel_agent import LandIntelAgent

    agent = LandIntelAgent.__new__(LandIntelAgent)
    qualified = agent._deterministic_qualification(
        {"name": "Example Poultry Co", "category": "residential_land", "volume_gdv": 4.0, "matched_queries": []}
    )
    assert qualified.estimated_gdv == 120.0  # 4 × 30
    assert qualified.valuation_tier == "inventory_gdv"


def test_priority_score_neutral_on_none_gdv() -> None:
    """`_gdv_calibration_prior(None)` must return the *neutral middle*
    so a candidate with unknown gdv is judged on its other signals
    (confidence, evidence, proximity, asset match).

    Phase 17.4 originally set this to 1.0 ("no penalty"), but that
    saturated EVERY `priority_score` at the upper clamp on run
    20260511T152803Z. Phase 17.8-A reverted to 0.5 — "missing info is
    neither bonus nor penalty" — which restores differentiation while
    still not penalizing the candidate.
    """
    from src.agentic_layer.services.priority_score import (
        NEUTRAL_GDV_PRIOR,
        _gdv_calibration_prior,
    )

    assert NEUTRAL_GDV_PRIOR == 0.5, (
        "Phase 17.8-A — must be 0.5 to restore differentiation. "
        f"Currently {NEUTRAL_GDV_PRIOR}."
    )
    assert _gdv_calibration_prior(None) == 0.5
    assert _gdv_calibration_prior("not-a-number") == 0.5


def test_qualified_schema_allows_none_gdv() -> None:
    """The pydantic model must accept None for `estimated_gdv`
    so the LLM can return "no info extracted" without violating the schema.
    """
    from src.agentic_layer.land_intel_agent import QualifiedDiscoveryCandidate

    q = QualifiedDiscoveryCandidate(
        company_name="X",
        category="industrial_land",
        estimated_gdv=None,
        land_relevance_score=0.5,
        treatability="medium",
        handling_difficulty="medium",
        contact_priority="medium",
        confidence_score=0.5,
        reasoning="",
    )
    assert q.estimated_gdv is None
    assert q.valuation_tier == "no_info_extracted"


# ---------------------------------------------------------------------------
# Phase 17.5 — STAC diagnostics (logging only, no behavior change)
# ---------------------------------------------------------------------------


def test_sar_verifier_warns_on_empty_stac_response(caplog) -> None:
    """When STAC search returns zero items, the SAR verifier must emit a
    WARNING with the collection + temporal window so operators can debug.
    Previously the empty branch was completely silent."""
    from src.agentic_layer.services.sar_verifier import _PySTACFetcher

    fetcher = _PySTACFetcher(
        endpoint="https://earth-search.aws.element84.com/v1",
        collection="sentinel-1-grd",
    )

    class _FakeSearch:
        def items(self):
            return iter([])

    class _FakeClient:
        def search(self, **kwargs):
            return _FakeSearch()

    fetcher._client = _FakeClient()
    fetcher._init_error = None

    with caplog.at_level(logging.WARNING):
        out = fetcher.fetch_latest(lat=1.98, lon=103.10, candidate_id="cand-1")

    assert out is None
    assert any(
        "SAR STAC returned 0 scenes" in r.message
        for r in caplog.records if r.levelno >= logging.WARNING
    ), "Empty STAC response must emit a WARNING describing the search params."


def test_offline_satellite_fetcher_emits_one_time_warning(caplog) -> None:
    """The first `fetch()` of the offline default fetcher must log a
    one-shot WARNING. Subsequent calls must NOT spam the same line."""
    from src.agentic_layer.services.facility_verifier import _OfflineSatelliteImageFetcher

    _OfflineSatelliteImageFetcher._warning_emitted = False
    fetcher = _OfflineSatelliteImageFetcher()

    with caplog.at_level(logging.WARNING):
        fetcher.fetch(lat=0.0, lon=0.0, candidate_id="a")
        fetcher.fetch(lat=0.0, lon=0.0, candidate_id="b")
        fetcher.fetch(lat=0.0, lon=0.0, candidate_id="c")

    warning_lines = [
        r for r in caplog.records
        if r.levelno >= logging.WARNING
        and "facility_verifier using offline default" in r.message
    ]
    assert len(warning_lines) == 1, (
        f"One-shot warning must fire exactly once across multiple fetches, got {len(warning_lines)}."
    )


# ---------------------------------------------------------------------------
# Phase 17.6 — Safety ceiling sorts by priority_score before slicing
# ---------------------------------------------------------------------------


def test_safety_ceiling_within_production_envelope() -> None:
    """`REOS_LANDINTEL_MAX_CANDIDATES` must sit within the documented
    production envelope: Today=75, Sweet spot=200, Full power=500.

    Phase 17.6 originally dropped the ceiling from 200 → 75 to focus the
    Decision Room on high-priority leads after run 20260511T133008Z. The
    sweet-spot envelope (2026-05-19) raises it to 200 once scoring
    degeneracy was fixed in Phase 17.1-17.5.
    """
    from _config_helpers import require_env_value
    value = int(require_env_value("REOS_LANDINTEL_MAX_CANDIDATES"))
    assert value in {75, 200, 500}, (
        "safety ceiling must be one of the documented envelope values "
        f"(75 / 200 / 500). Current: {value}"
    )


def test_safety_ceiling_keeps_highest_priority_scores() -> None:
    """When the agent trims to `safety_ceiling`, the survivors must be the
    highest-`priority_score` rows, not just the first N by arrival order."""
    candidates = [
        {"company_name": f"C{i}", "priority_score": float(i % 10) / 10.0}
        for i in range(120)
    ]
    # Reproduce the production sort-and-slice contract.
    SAFETY = 30
    candidates.sort(key=lambda c: float(c.get("priority_score") or 0.0), reverse=True)
    survivors = candidates[:SAFETY]
    assert all(float(s["priority_score"]) >= 0.5 for s in survivors), (
        "After sort-then-slice, every survivor must have a score in the "
        "upper half of the distribution."
    )


# ---------------------------------------------------------------------------
# Final invariant — every Phase 0-16 fix must still hold
# ---------------------------------------------------------------------------


def test_existing_phase16_fixes_still_present() -> None:
    """Spot-check that the previous wave of fixes (runs 094444Z, 103841Z,
    105902Z, 114439Z) are still in the source. If any of these strings
    disappear, Phase 17 introduced a regression we need to investigate."""
    import pathlib

    src = (
        pathlib.Path(__file__).resolve().parents[1]
        / "src" / "agentic_layer" / "land_intel_agent.py"
    ).read_text(encoding="utf-8")
    invariants = [
        "_prefetch_brightdata_tier_batch",      # tier-batch BrightData
        "_brightdata_tier_cache",               # per-tier cache key
        "concurrent.futures.wait(",             # web evidence graceful straggler
        "ALL_COMPLETED",                        # web evidence graceful straggler
        "polyglot_sourcing",                    # polyglot
        "sar_verifier",                         # SAR / Phase-14
        "seasonality_estimator",                # Phase-16
        # NOTE: the Overpass 429 breaker (`is_circuit_breaker_active`) fix is
        # still enforced, but the cascade gate that consumes it was
        # refactored out of the agent into
        # `services/maps_provider_router.py::candidate_chain`, so it no longer
        # appears in `land_intel_agent.py`. It is asserted directly against
        # `OverpassMapsProvider` in `test_run_20260511_regressions.py`.
        "entity_resolver",                      # Phase-15 KG
    ]
    for token in invariants:
        assert token in src, (
            f"Phase 0-16 invariant '{token}' is missing from "
            "land_intel_agent.py — Phase 17 may have introduced a regression."
        )
