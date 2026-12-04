"""Phase 17.11 — Polish pass after run 20260512T070102Z.

Five F-fixes against the live run:

  F1  BrightData enrichment now uses `type=url_collection` (was
      `type=enrichment` which the dataset's validator rejected with
      HTTP 400 — 0/75 candidates enriched in the prior run).
  F2  Step telemetry timers wrap the actual work (begin() moved BEFORE
      tier_controller.run / triage threadpool / qualification probe).
      Durations now reflect real wall time, not 0 ms.
  F3  `speculative sourcing` log distinguishes distinct triaged NAMES
      from candidate ROWS (multiple BrightData records can share the
      same normalized name — that's not a triage bug).
  F4  `build_claude_chat_model` accepts a `timeout_seconds` kwarg.
      `_ensure_qualify_llm` passes 90 s by default so 10-candidate
      batches stop falling into individual-call fallback on slow Haiku
      edges.
  F5  Qualifier prompt asks for ≥ 800-char Executive Briefs across the
      three documented sections (Evidence / Biochemical / Conclusion).
"""
from __future__ import annotations

import time
from unittest.mock import patch

import pytest


# ---------------------------------------------------------------------------
# F1 — BrightData enrichment trigger
# ---------------------------------------------------------------------------


def test_enrichment_provider_uses_url_collection_trigger() -> None:
    """`type=url_collection` is the only enrichment-compatible trigger on
    dataset `gd_m8ebnr0q2qlklc02fz` (validator response from run
    20260512T070102Z). The provider source must use that exact string."""
    import pathlib
    src = (
        pathlib.Path(__file__).resolve().parents[1]
        / "src" / "agentic_layer" / "maps_provider.py"
    ).read_text(encoding="utf-8")
    # Locate the BrightDataPlacesEnrichmentProvider class body.
    start = src.index("class BrightDataPlacesEnrichmentProvider")
    end = src.find("\nclass ", start + 1)
    body = src[start:end] if end > 0 else src[start:]
    assert '"type": "url_collection"' in body, (
        "Phase 17.11-F1 — enrichment trigger type must be 'url_collection'."
    )
    # Lock-out for the legacy bug: the rejected `type=enrichment` must
    # NOT appear in the provider body.
    assert '"type": "enrichment"' not in body, (
        "Legacy 'type=enrichment' (rejected by BrightData validator) must "
        "not appear in the enrichment provider body."
    )


def test_enrichment_provider_builds_url_inputs_from_evidence_link() -> None:
    """`enrich_places` must build `[{"url": <google_maps_url>}]` inputs
    derived from each place's `map_link` / `evidence_link` / `url`."""
    from src.agentic_layer.maps_provider import BrightDataPlacesEnrichmentProvider

    captured: dict[str, object] = {}

    class _FakeResp:
        status_code = 200
        text = "[]"
        def json(self):
            return []

    class _FakeClient:
        def __init__(self, *a, **kw): pass
        def __enter__(self): return self
        def __exit__(self, *a, **kw): pass
        def post(self, url, *, headers, params, json):
            captured["params"] = dict(params)
            captured["body"] = dict(json)
            return _FakeResp()

    with patch.dict("os.environ", {
        "REOS_BRIGHTDATA_ENRICHMENT_ENABLED": "true",
        "BRIGHTDATA_API_KEY": "uuid-fake",
    }, clear=False):
        provider = BrightDataPlacesEnrichmentProvider()
        with patch("src.agentic_layer.maps_provider.httpx.Client", _FakeClient):
            provider.enrich_places(places=[
                {"evidence_link": "https://www.google.com/maps/place/Foo/data=!"},
                {"map_link": "https://www.google.com/maps/place/Bar/data=!"},
                {"url": "https://www.google.com/maps/place/Baz/data=!"},
                {"name": "no-url-skip"},  # gets dropped
            ])
    assert captured["params"]["type"] == "url_collection"
    inputs = captured["body"]["input"]
    assert len(inputs) == 3, f"Expected 3 URL inputs; got {len(inputs)}."
    assert all("url" in i and i["url"].startswith("https://") for i in inputs)


# ---------------------------------------------------------------------------
# F2 — Step telemetry real durations
# ---------------------------------------------------------------------------


def test_step_telemetry_begin_then_work_then_commit_records_real_duration() -> None:
    """When the producer calls `begin()` BEFORE its work and `commit()`
    AFTER, the recorded `duration_ms` must reflect the actual elapsed
    time (not ~0 like the placed-after-work pattern)."""
    from src.agentic_layer.services.step_telemetry import StepTelemetry

    telem = StepTelemetry()
    step = telem.begin("qualification")
    time.sleep(0.05)  # simulate work
    step.set_status("ok")
    telem.commit(step)
    entry = telem.to_dict()["qualification"]
    assert entry["duration_ms"] >= 40, (
        f"Expected ≥ 40 ms (work was 50 ms); got {entry['duration_ms']}."
    )


def test_qualification_step_starts_timer_before_probe() -> None:
    """Static-analysis lock: `_qualify_all_candidates_concurrent` must
    call `step_telemetry.begin('qualification')` BEFORE the probe chunk
    fires. Otherwise duration_ms collapses to ~0 ms."""
    import pathlib
    src = (
        pathlib.Path(__file__).resolve().parents[1]
        / "src" / "agentic_layer" / "land_intel_agent.py"
    ).read_text(encoding="utf-8")
    start = src.index("def _qualify_all_candidates_concurrent(")
    end = src.find("\n    def ", start + 1)
    body = src[start:end] if end > 0 else src[start:]
    # Look for the `begin("qualification")` BEFORE the `probe_chunk` line.
    begin_idx = body.find('begin("qualification")')
    probe_idx = body.find("probe_chunk = chunks[0]")
    assert begin_idx != -1 and probe_idx != -1
    assert begin_idx < probe_idx, (
        "Phase 17.11-F2 — qualification timer must START BEFORE the probe chunk."
    )


def test_brightdata_sweep_step_starts_timer_before_tier_controller() -> None:
    """`brightdata_sweep` begin() must precede `tier_controller.run(...)`."""
    import pathlib
    src = (
        pathlib.Path(__file__).resolve().parents[1]
        / "src" / "agentic_layer" / "land_intel_agent.py"
    ).read_text(encoding="utf-8")
    begin_idx = src.find('begin("brightdata_sweep")')
    run_idx = src.find("tier_batch_result = tier_controller.run(")
    assert begin_idx != -1 and run_idx != -1
    assert begin_idx < run_idx, (
        "Phase 17.11-F2 — sweep timer must START BEFORE tier_controller.run()."
    )


def test_triage_step_starts_timer_before_threadpool() -> None:
    """`triage` begin() must precede the ThreadPoolExecutor that fires
    the per-chunk Haiku triage calls."""
    import pathlib
    src = (
        pathlib.Path(__file__).resolve().parents[1]
        / "src" / "agentic_layer" / "land_intel_agent.py"
    ).read_text(encoding="utf-8")
    start = src.index("def _triage_candidates(")
    end = src.find("\n    def ", start + 1)
    body = src[start:end]
    begin_idx = body.find('begin("triage")')
    threadpool_idx = body.find("ThreadPoolExecutor(max_workers=actual_workers)")
    assert begin_idx != -1 and threadpool_idx != -1
    assert begin_idx < threadpool_idx, (
        "Phase 17.11-F2 — triage timer must START BEFORE the ThreadPoolExecutor."
    )


# ---------------------------------------------------------------------------
# F3 — Triage log clarity
# ---------------------------------------------------------------------------


def test_triage_log_distinguishes_names_from_rows() -> None:
    """The `speculative sourcing` log line must print BOTH the row count
    and the distinct-name count, because they diverge when BrightData
    returns multiple records for the same business."""
    import pathlib
    src = (
        pathlib.Path(__file__).resolve().parents[1]
        / "src" / "agentic_layer" / "land_intel_agent.py"
    ).read_text(encoding="utf-8")
    # Source file may split the log format across Python-string
    # concatenation lines; assert both halves are present.
    assert "triage_retained_rows=%s/%s" in src, (
        "Phase 17.11-F3 — log must reference triage_retained_rows."
    )
    assert "distinct_names_kept=%d" in src, (
        "Phase 17.11-F3 — log must reference distinct_names_kept."
    )


# ---------------------------------------------------------------------------
# F4 — Qualify LLM timeout kwarg
# ---------------------------------------------------------------------------


def test_build_claude_chat_model_accepts_timeout_seconds_kwarg() -> None:
    """`build_claude_chat_model(timeout_seconds=...)` must apply the
    override to the underlying `ChatAnthropic.timeout` field."""
    import inspect

    from src.agentic_layer import claude_provider

    sig = inspect.signature(claude_provider.build_claude_chat_model)
    assert "timeout_seconds" in sig.parameters, (
        "Phase 17.11-F4 — build_claude_chat_model must accept timeout_seconds."
    )


def test_qualify_llm_uses_extended_timeout_by_default(monkeypatch) -> None:
    """`_ensure_qualify_llm` must forward an extended timeout to
    `build_claude_chat_model` (Phase 17.11-F4 set 90 s; Phase 17.12-D
    raised the default to 120 s after the parallel-load run on
    2026-05-12 showed Haiku queueing past 90 s ~3% of the time).
    """
    from src.agentic_layer.land_intel_agent import LandIntelAgent

    monkeypatch.delenv("REOS_LANDINTEL_QUALIFY_TIMEOUT_SECONDS", raising=False)
    captured: dict[str, object] = {}

    def _fake_build(*, model=None, fallback_model=None, temperature=0.0,
                    timeout_seconds=None, **_kw):
        captured["timeout_seconds"] = timeout_seconds
        return object()

    monkeypatch.setattr(
        "src.agentic_layer.land_intel_agent.build_claude_chat_model", _fake_build
    )

    agent = LandIntelAgent.__new__(LandIntelAgent)
    agent.qualify_llm = None
    agent.llm = None
    _ = agent._ensure_qualify_llm()
    assert captured["timeout_seconds"] >= 90.0, (
        f"Phase 17.11-F4 — qualify LLM must default to ≥ 90s timeout; "
        f"got {captured.get('timeout_seconds')}."
    )


def test_qualify_llm_timeout_respects_env_override(monkeypatch) -> None:
    from src.agentic_layer.land_intel_agent import LandIntelAgent

    monkeypatch.setenv("REOS_LANDINTEL_QUALIFY_TIMEOUT_SECONDS", "120")
    captured: dict[str, object] = {}

    def _fake_build(*, model=None, fallback_model=None, temperature=0.0,
                    timeout_seconds=None):
        captured["timeout_seconds"] = timeout_seconds
        return object()

    monkeypatch.setattr(
        "src.agentic_layer.land_intel_agent.build_claude_chat_model", _fake_build
    )

    agent = LandIntelAgent.__new__(LandIntelAgent)
    agent.qualify_llm = None
    agent.llm = None
    _ = agent._ensure_qualify_llm()
    assert captured["timeout_seconds"] == 120.0


# ---------------------------------------------------------------------------
# F5 — Reasoning ≥ 800 chars
# ---------------------------------------------------------------------------


def test_qualifier_prompt_requests_800_char_reasoning() -> None:
    """The qualifier system prompt must instruct Haiku to produce at
    least 800 characters of reasoning across the three documented
    Executive Brief sections."""
    import pathlib
    src = (
        pathlib.Path(__file__).resolve().parents[1]
        / "src" / "agentic_layer" / "land_intel_agent.py"
    ).read_text(encoding="utf-8")
    # The prompt text spans multiple Python string literals; assert the
    # depth marker is present and the explicit "800" threshold appears.
    assert "REASONING DEPTH" in src, (
        "Phase 17.11-F5 — qualifier prompt must include a REASONING DEPTH section."
    )
    assert "800 characters" in src, (
        "Phase 17.11-F5 — qualifier prompt must request ≥ 800-char reasoning."
    )
    # All three required sections must appear in the prompt. Land
    # vocabulary: the middle section is a "Development Assessment"
    # (buildable area, FAR, price/sqm, rezoning) — the land analogue of
    # the retired legacy "Biochemical Assessment".
    for section in ("Evidence:", "Development Assessment:", "Conclusion:"):
        assert section in src, f"Prompt must reference '{section}' section."


# ---------------------------------------------------------------------------
# Phase 0-17.10 invariants must still hold
# ---------------------------------------------------------------------------


def test_phase_invariants_still_present() -> None:
    """Every prior phase's load-bearing string must still be in the agent."""
    import pathlib
    src = (
        pathlib.Path(__file__).resolve().parents[1]
        / "src" / "agentic_layer" / "land_intel_agent.py"
    ).read_text(encoding="utf-8")
    for token in [
        "_prefetch_brightdata_tier_batch",
        "_brightdata_tier_cache",
        "concurrent.futures.wait(",
        "ALL_COMPLETED",
        "polyglot_sourcing",
        "sar_verifier",
        "seasonality_estimator",
        "_ensure_qualify_llm",
        "_normalize_triage_name",
        "evidence_strength=",
        "valuation_tier",
        "OpenAIBudgetGuard",
        "_step_telemetry",
        "brightdata_enrichment_provider",
        "inventory_deterministic",
    ]:
        assert token in src, f"Phase invariant '{token}' missing."
