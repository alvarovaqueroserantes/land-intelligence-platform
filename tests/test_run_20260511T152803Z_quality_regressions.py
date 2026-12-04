"""Phase 17.8 — Quality recovery batch 2 (run 20260511T152803Z).

The first Phase 17 sweep proved that the *wiring* works (triage
normalization, top-75 trim, decoupled critic, AI-first gdv,
STAC diagnostics). Run `20260511T152803Z` then exposed six new failure
modes the wiring alone couldn't fix:

  L1 — Anthropic credit balance depleted → every Haiku call 400'd → the
       Phase-17.1 fallback ladder routed everything through gpt-4o-mini
       → org-wide TPM-200k ceiling melted with ~17 429s.
  L2 — `NEUTRAL_GDV_PRIOR = 1.0` (Phase 17.4) saturated every
       `priority_score` at 1.0 — destroyed all differentiation.
  L3 — BrightData 100km tier snapshot ran past 900s and contributed 0
       records; no partial-fetch fallback when in-progress rows exist.
  L4 — OpenAI fallback concurrency dropped only when `resolve_claude_api_key()`
       returned None — but a *depleted* key is still "present", so we
       fan-out at 8 workers and the org TPM dies.
  L5 — Overpass 504 storms re-engage the breaker but the cascade still
       hammers the same mirror twice before the breaker fires.
  L6 — GraphRAG triplet `llm.invoke` blocked on a read timeout that
       langchain didn't surface — KG never accumulated.

Plus L7 (cosmetic): `_compute_evidence_strength` saturated at 0.70 for
all 75 candidates; the previous coefficients capped too quickly.
"""
from __future__ import annotations

import os
import time
from typing import Any
from unittest.mock import patch

import pytest


# ---------------------------------------------------------------------------
# 17.8-A — GDV prior reverted to 0.5
# ---------------------------------------------------------------------------


def test_neutral_gdv_prior_is_05_not_10() -> None:
    """Run 20260511T152803Z showed every `priority_score` saturated at
    1.0 because `NEUTRAL_GDV_PRIOR=1.0` (Phase 17.4) combined with
    every other positive component pushed the sum past the clamp.
    The revert keeps unknown gdv neutral but doesn't bonus it."""
    from src.agentic_layer.services.priority_score import (
        NEUTRAL_GDV_PRIOR,
        _gdv_calibration_prior,
    )

    assert NEUTRAL_GDV_PRIOR == 0.5, (
        "Phase 17.8-A — must be 0.5 to restore priority_score differentiation."
    )
    assert _gdv_calibration_prior(None) == 0.5
    assert _gdv_calibration_prior("nope") == 0.5
    # In-band gdv still scores 1.0
    assert _gdv_calibration_prior(500.0) == 1.0


def test_priority_score_now_differentiates_with_neutral_prior() -> None:
    """End-to-end: feed two candidates with identical inputs except for
    `land_relevance_score` (0.6 vs 0.9). After Phase 17.8-A their
    priority_scores must differ — pre-fix they both clamped at 1.0."""
    from src.agentic_layer.services.priority_score import compute_priority_score

    high_score, _ = compute_priority_score(
        land_relevance_score=0.9,
        confidence_score=0.7,
        geocode_confidence=1.0,
        provenance_strength=0.6,
        candidate_asset_role="greenfield",
        target_asset_role="greenfield",
        distance_km=5.0,
        estimated_gdv=None,
        is_duplicate=False,
        qualification_warning_count=0,
    )
    low_score, _ = compute_priority_score(
        land_relevance_score=0.6,
        confidence_score=0.7,
        geocode_confidence=1.0,
        provenance_strength=0.6,
        candidate_asset_role="greenfield",
        target_asset_role="greenfield",
        distance_km=5.0,
        estimated_gdv=None,
        is_duplicate=False,
        qualification_warning_count=0,
    )
    assert high_score > low_score, (
        f"Priority differentiation broken — high={high_score} low={low_score}. "
        "Phase 17.8-A revert should restore the gap."
    )


# ---------------------------------------------------------------------------
# 17.8-B — Fallback ladder + dynamic concurrency
# ---------------------------------------------------------------------------


def test_qualify_fallback_default_is_gpt_41_mini(monkeypatch) -> None:
    """gpt-4.1-mini is the new default fallback (run 20260511T152803Z's
    gpt-4o-mini melted under the same TPM-200k ceiling). The 4.1
    family is newer + has more reliable structured output."""
    from src.agentic_layer.land_intel_agent import LandIntelAgent

    monkeypatch.delenv("REOS_LANDINTEL_QUALIFY_FALLBACK_MODEL", raising=False)
    captured: dict[str, Any] = {}

    def _fake_build(*, model=None, fallback_model=None, temperature=0.0, **_kw):
        captured["fallback_model"] = fallback_model
        return object()

    monkeypatch.setattr(
        "src.agentic_layer.land_intel_agent.build_claude_chat_model", _fake_build
    )

    agent = LandIntelAgent.__new__(LandIntelAgent)
    agent.qualify_llm = None
    agent.llm = None
    _ = agent._ensure_qualify_llm()

    assert captured["fallback_model"] == "gpt-4.1-mini"


def test_qualify_concurrency_drops_when_probe_chunk_hits_openai_fallback() -> None:
    """The probe-then-bulk pattern: if the FIRST chunk routes through
    OpenAI fallback, remaining chunks run at `qualify_workers_fallback`
    (3) instead of `max_workers` (8). This eliminates the stampede that
    burned ~17 429s on run 20260511T152803Z."""
    from types import SimpleNamespace

    from src.agentic_layer.land_intel_agent import LandIntelAgent

    agent = LandIntelAgent.__new__(LandIntelAgent)
    agent.qualify_workers_fallback = 3

    # Tag every candidate so we can identify chunks in the call log.
    candidates = [(f"src{i}", f"prov{i}", {"name": f"f{i}"}, "evidence") for i in range(30)]
    chunks_observed: list[int] = []

    def _fake_batch(chunk):
        chunks_observed.append(len(chunk))
        # Probe chunk → openai_fallback. Subsequent chunks → claude.
        is_probe = len(chunks_observed) == 1
        scoring_mode = "openai_fallback" if is_probe else "claude_haiku_batch"
        return [
            ("src", "prov", c[2], SimpleNamespace(company_name=c[2]["name"]), scoring_mode, None)
            for c in chunk
        ]

    agent._batch_qualify_candidates = _fake_batch

    captured: dict[str, Any] = {}
    original_executor = __import__("concurrent.futures", fromlist=["ThreadPoolExecutor"]).ThreadPoolExecutor

    class _CapturingExecutor(original_executor):
        def __init__(self, max_workers, *args, **kwargs):
            captured.setdefault("max_workers_seen", []).append(max_workers)
            super().__init__(max_workers, *args, **kwargs)

    with patch(
        "src.agentic_layer.land_intel_agent.concurrent.futures.ThreadPoolExecutor",
        _CapturingExecutor,
    ):
        _ = agent._qualify_all_candidates_concurrent(candidates, max_workers=8)

    assert captured["max_workers_seen"], "Executor must be constructed at least once."
    assert max(captured["max_workers_seen"]) <= 3, (
        f"Phase 17.8-B — after probe revealed OpenAI fallback, executor must "
        f"cap workers at qualify_workers_fallback (3). Saw {captured['max_workers_seen']}."
    )


def test_qualify_concurrency_stays_high_on_happy_path() -> None:
    """When the probe chunk succeeds on Claude, remaining chunks dispatch
    at the full `max_workers` — no spurious throttling.

    100 candidates → BATCH_SIZE=10 → 10 chunks → 9 remaining. The
    executor will allocate min(max_workers=8, 9) = 8 workers on the
    happy path and min(fallback=3, 9) = 3 on the degraded path. We
    assert that the happy-path allocation is strictly greater than the
    fallback ceiling.
    """
    from types import SimpleNamespace

    from src.agentic_layer.land_intel_agent import LandIntelAgent

    agent = LandIntelAgent.__new__(LandIntelAgent)
    agent.qualify_workers_fallback = 3

    candidates = [(f"src{i}", f"prov{i}", {"name": f"f{i}"}, "ev") for i in range(100)]

    def _fake_batch(chunk):
        return [
            ("src", "prov", c[2], SimpleNamespace(company_name=c[2]["name"]),
             "claude_haiku_batch", None)
            for c in chunk
        ]

    agent._batch_qualify_candidates = _fake_batch

    captured: dict[str, Any] = {}
    original_executor = __import__("concurrent.futures", fromlist=["ThreadPoolExecutor"]).ThreadPoolExecutor

    class _CapturingExecutor(original_executor):
        def __init__(self, max_workers, *args, **kwargs):
            captured.setdefault("max_workers_seen", []).append(max_workers)
            super().__init__(max_workers, *args, **kwargs)

    with patch(
        "src.agentic_layer.land_intel_agent.concurrent.futures.ThreadPoolExecutor",
        _CapturingExecutor,
    ):
        _ = agent._qualify_all_candidates_concurrent(candidates, max_workers=8)

    assert max(captured["max_workers_seen"]) > agent.qualify_workers_fallback, (
        f"Happy-path probe must NOT trigger throttling. Saw {captured['max_workers_seen']}."
    )


# ---------------------------------------------------------------------------
# 17.8-C — Overpass 5xx → short breaker
# ---------------------------------------------------------------------------


def test_overpass_engages_short_breaker_on_consecutive_5xx() -> None:
    """After two 5xx responses, the breaker engages for the configured
    short cooldown — preventing the cascade from hammering the same
    overloaded mirror twice in a row (which was the 504 pattern on
    runs 20260511T133008Z and 20260511T152803Z)."""
    import httpx

    from src.agentic_layer.maps_provider import OverpassMapsProvider

    # Reset the cross-instance breaker state.
    OverpassMapsProvider._rate_limited_until = 0.0

    provider = OverpassMapsProvider()

    # Build a mock httpx client that returns 504 twice.
    class _FakeResponse:
        def __init__(self, status):
            self.status_code = status
            self.text = ""

        def json(self):
            return {"elements": []}

        def raise_for_status(self):
            if 400 <= self.status_code < 600:
                raise httpx.HTTPStatusError(
                    "fake", request=None, response=self  # type: ignore[arg-type]
                )

    class _FakeClient:
        def __init__(self, *a, **kw): pass
        def __enter__(self): return self
        def __exit__(self, *a, **kw): pass
        def post(self, *a, **kw):
            return _FakeResponse(504)

    bbox = {"south": 1.0, "west": 100.0, "north": 2.0, "east": 101.0}
    with patch("src.agentic_layer.maps_provider.httpx.Client", _FakeClient):
        out = provider.search_osm(bbox=bbox, query="prime land mill")

    # Breaker should be engaged after two 5xx responses.
    assert out["status"] == "rate_limited", (
        f"Two 5xx responses must engage the short breaker. Got status={out['status']}."
    )
    assert OverpassMapsProvider.is_circuit_breaker_active(), (
        "Class-level breaker state must reflect engagement."
    )


# ---------------------------------------------------------------------------
# 17.8-D — BrightData partial-fetch fallback
# ---------------------------------------------------------------------------


def test_brightdata_max_wait_seconds_bumped_to_1500() -> None:
    """`.env` was updated from 900 → 1500 — run 20260511T152803Z's 100km
    tier needed at least 16 min on the largest snapshots."""
    from _config_helpers import require_env_value
    value = int(require_env_value("REOS_BRIGHTDATA_MAX_WAIT_SECONDS"))
    assert value >= 1500, f"Phase 17.8-D — max_wait must be ≥ 1500s. Found {value}."


def test_brightdata_poll_ready_accepts_partial_after_min_wait(monkeypatch) -> None:
    """When the snapshot has been running ≥ `partial_fetch_after_seconds`
    AND `rows_collected > 0`, `_poll_ready` returns True so the caller
    downloads what's accumulated rather than timing out at 0 records."""
    from src.agentic_layer.maps_provider import BrightDataDatasetProvider

    monkeypatch.setenv("REOS_BRIGHTDATA_PARTIAL_FETCH_AFTER_SECONDS", "1")
    monkeypatch.setenv("BRIGHTDATA_API_KEY", "fake-key")
    monkeypatch.setenv("REOS_BRIGHTDATA_MAX_WAIT_SECONDS", "30")
    provider = BrightDataDatasetProvider()
    provider.poll_interval = 0.1

    call_count = {"n": 0}

    class _FakeResponse:
        def __init__(self, payload):
            self.payload = payload
        def json(self):
            return self.payload
        def raise_for_status(self):
            return None

    class _FakeClient:
        def __init__(self, *a, **kw): pass
        def __enter__(self): return self
        def __exit__(self, *a, **kw): pass
        def get(self, *a, **kw):
            call_count["n"] += 1
            # Always report "running" with rows accumulating.
            return _FakeResponse({"status": "running", "rows_collected": 150})

    with patch("src.agentic_layer.maps_provider.httpx.Client", _FakeClient):
        # Sleep past the partial-fetch threshold during the poll loop.
        time.sleep(1.2)
        is_ready = provider._poll_ready("sd_fake_snapshot")

    assert is_ready is True, (
        "Phase 17.8-D — partial-fetch path must accept in-flight snapshots "
        "once min wait elapsed and rows_collected > 0."
    )


# ---------------------------------------------------------------------------
# 17.8-E — GraphRAG triplet has explicit timeout + retry
# ---------------------------------------------------------------------------


def test_compile_regional_dossier_has_triplet_timeout() -> None:
    """Static-analysis lock: the triplet extraction block must wrap the
    `triplet_llm.invoke(...)` call in a ThreadPoolExecutor with an
    explicit timeout (was bare `invoke` in run 20260511T152803Z and
    blocked on a read timeout that crashed the dossier path)."""
    import pathlib

    src = (
        pathlib.Path(__file__).resolve().parents[1]
        / "src" / "agentic_layer" / "land_intel_agent.py"
    ).read_text(encoding="utf-8")
    # Find the _compile_regional_dossier definition and assert the
    # triplet timeout pattern appears in its body.
    start = src.index("def _compile_regional_dossier(")
    # End at the next sibling method.
    end = src.find("\n    def ", start + 1)
    body = src[start:end] if end > 0 else src[start:]
    assert "REOS_GRAPHRAG_TRIPLET_TIMEOUT_SECONDS" in body, (
        "Triplet block must read its timeout from a configurable env var."
    )
    assert "future.result(timeout=triplet_timeout_seconds)" in body, (
        "Triplet block must enforce the timeout via Future.result(timeout=...)."
    )
    assert "triplet_retries" in body, (
        "Triplet block must implement a retry loop (1 retry by default)."
    )


# ---------------------------------------------------------------------------
# 17.8-F — Finer evidence_strength granularity
# ---------------------------------------------------------------------------


def test_evidence_strength_distribution_is_finer_grained() -> None:
    """The Phase-17.3 formula saturated at 0.70 for the modal candidate.
    The Phase-17.8-F formula should produce a wider distribution: a
    bundle with ONLY brave_search lands near 0.30, a typical 2-item
    bundle with brave+identity lands near 0.40-0.50, and a maximal
    bundle (6 items + identity + address + polyglot + multi-hop +
    brightdata + rag + graphrag) approaches 1.0."""
    from src.agentic_layer.services.candidate_qualifier import compute_evidence_strength

    # Sparse bundle — bare baseline.
    sparse = compute_evidence_strength(
        provenance_bundle={"evidence_items": [], "retrieval_path": []},
        web_evidence=None,
        location_identity=None,
    )

    # Modal bundle: 2 items (brave + brightdata), identity + address.
    modal = compute_evidence_strength(
        provenance_bundle={
            "evidence_items": [
                {"source": "brave_search", "snippet": "real evidence here"},
                {"source": "brightdata_dataset", "snippet": "row"},
            ],
            "retrieval_path": ["scout", "brightdata_dataset"],
        },
        web_evidence="[LANGUAGE: ms]",
        location_identity={
            "company_name": "Example Poultry Co",
            "industry_code": "01.47",
            "address_line": "Lot PTD25740, Batu 4, Jln Air Hitam, 83700 Example Town",
        },
    )

    # Maximal bundle: 6+ items, every signal flips on.
    maximal = compute_evidence_strength(
        provenance_bundle={
            "evidence_items": [
                {"source": "brave_search", "snippet": "x"},
                {"source": "brightdata_dataset", "snippet": "y"},
                {"source": "rag", "snippet": "z"},
                {"source": "graphrag", "snippet": "a"},
                {"source": "brave_search", "snippet": "b"},  # 5th item
                {"source": "brave_search", "snippet": "c"},  # 6th item
            ],
            "retrieval_path": ["scout", "brave", "brightdata"],
        },
        web_evidence="[LANGUAGE: ms]",
        location_identity={
            "company_name": "X",
            "industry_code": "01.47",
            "address_line": "A real street address ≥25 chars long",
        },
    )

    assert sparse < 0.20, f"sparse={sparse}"
    assert 0.30 < modal < 0.75, (
        f"modal={modal} — should sit in the meaningful middle (not 0.70 "
        f"like every candidate in run 20260511T152803Z)."
    )
    assert maximal > 0.85, f"maximal={maximal}"
    # The three buckets must be visibly separated.
    assert maximal - modal > 0.15
    assert modal - sparse > 0.15


def test_evidence_strength_unchanged_by_provenance_strength_field() -> None:
    """Lock the Phase 17.3 contract: the helper still must not read
    `provenance_strength` from the bundle (preventing the circular cap)."""
    from src.agentic_layer.services.candidate_qualifier import compute_evidence_strength

    low = compute_evidence_strength(
        provenance_bundle={
            "evidence_items": [{"source": "brave_search", "snippet": "x"}],
            "provenance_strength": 0.10,
        },
    )
    high = compute_evidence_strength(
        provenance_bundle={
            "evidence_items": [{"source": "brave_search", "snippet": "x"}],
            "provenance_strength": 0.95,
        },
    )
    assert low == high


# ---------------------------------------------------------------------------
# Invariant — Phase 0 - 17.7 must still hold
# ---------------------------------------------------------------------------


def test_phase_17_1_to_17_7_invariants_present() -> None:
    """Spot-check that the previous wave (Phases 17.1 - 17.7) is still
    in place. If any of these strings disappear, Phase 17.8 broke a fix
    we already shipped."""
    import pathlib

    src = (
        pathlib.Path(__file__).resolve().parents[1]
        / "src" / "agentic_layer" / "land_intel_agent.py"
    ).read_text(encoding="utf-8")
    invariants = [
        "_ensure_qualify_llm",                   # 17.1
        "_normalize_triage_name",                # 17.2
        "evidence_strength=",                    # 17.3 (kwarg plumbing)
        "valuation_tier",                        # 17.4
        "LandIntel qualification complete",      # 17.5 (log line — renamed
                                                 # from "LandIntel qualification LLM"
                                                 # during the post-17.10 factory
                                                 # refactor; the qualification
                                                 # log is still present)
        "sort(",                                 # 17.6 (sort-before-slice)
    ]
    for token in invariants:
        assert token in src, f"Phase 17.1-17.7 invariant '{token}' missing."
