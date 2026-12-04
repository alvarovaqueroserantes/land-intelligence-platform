"""Phase 17.9 — Quality recovery batch 3 (run 20260511T162007Z).

Three real defects exposed by the Example Town (Region A) sweep:

  L1 — gpt-4.1-mini ALSO melts under org-wide TPM-200k ceiling:
       ~40 consecutive 429s after the probe-then-bulk strategy missed
       degradation (the probe rode on Claude before its credit balance
       was exhausted; meanwhile OpenAI was getting hammered).
  L2 — Frontend `line-clamp-2` clipped reasoning to ~120 chars; backend
       wrote median 1202 chars — user thought reasoning was missing.
  L3 — Satellite verification stuck on `offline_default` for every
       candidate because no fetcher was wired even though
       `pystac_client` was available.

Plus latent bug discovered:

  L4 — Some candidates returned `land_relevance_score = 8.0` because
       the LLM interpreted "0-1 scale" as "0-10 scale". That blew
       through priority_score and clamped 38/75 candidates at 1.0
       (no differentiation in the Top-N).

This file locks the Phase-17.9 fixes:

  • OpenAIBudgetGuard rate limits & flips degraded on 429
  • `_Sentinel2STACFetcher` auto-wires when pystac_client is present
  • QualifiedDiscoveryCandidate validator clamps 0-10 → 0-1
"""
from __future__ import annotations

import time
from typing import Any
from unittest.mock import MagicMock, patch

import pytest


# ---------------------------------------------------------------------------
# 17.9-A — OpenAI budget guard
# ---------------------------------------------------------------------------


def test_budget_guard_singleton_reset_per_run() -> None:
    from src.agentic_layer.services.openai_budget_guard import OpenAIBudgetGuard

    OpenAIBudgetGuard.reset_for_tests()
    g1 = OpenAIBudgetGuard.instance()
    g2 = OpenAIBudgetGuard.instance()
    assert g1 is g2, "Guard must be process-wide singleton."

    g1.mark_degraded(retry_after_seconds=5.0)
    assert g1.is_degraded()

    g1.reset()
    assert not g1.is_degraded()


def test_budget_guard_acquire_admits_under_cap() -> None:
    from src.agentic_layer.services.openai_budget_guard import OpenAIBudgetGuard

    g = OpenAIBudgetGuard(tokens_per_minute=200_000)
    # First call admitted immediately.
    t0 = time.monotonic()
    g.acquire(estimated_tokens=50_000)
    assert (time.monotonic() - t0) < 0.5
    # Second call also admitted (cumulative 100k, still under cap).
    g.acquire(estimated_tokens=50_000)
    assert g.current_usage() == 100_000


def test_budget_guard_acquire_sleeps_when_cap_reached() -> None:
    """When the cap would be breached, `acquire` must SLEEP rather than
    proceed. The test asserts the sleep happened, NOT the precise duration
    (we keep timing flexible to avoid flaky CI)."""
    from src.agentic_layer.services.openai_budget_guard import OpenAIBudgetGuard

    g = OpenAIBudgetGuard(tokens_per_minute=20_000, window_seconds=2)
    g.acquire(estimated_tokens=15_000)  # fills 75%
    # Next 10k would exceed → guard must sleep at least ~1s for the
    # window to clear. We cap `max_wait_seconds` so the test bounds
    # are explicit.
    t0 = time.monotonic()
    g.acquire(estimated_tokens=10_000, max_wait_seconds=3.0)
    elapsed = time.monotonic() - t0
    # Either the guard slept (preferred), or it max-waited and charged.
    # Either way it took longer than an immediate admission would have.
    assert elapsed >= 0.4, f"Guard must throttle when over cap, got {elapsed:.2f}s."


def test_budget_guard_mark_degraded_flips_flag() -> None:
    from src.agentic_layer.services.openai_budget_guard import OpenAIBudgetGuard

    g = OpenAIBudgetGuard()
    assert not g.is_degraded()
    g.mark_degraded(retry_after_seconds=2.0)
    assert g.is_degraded()
    # The degraded window leaves a remaining cool-down so subsequent
    # callers can pause appropriately.
    assert g.degraded_window_remaining() > 0.0


def test_estimate_tokens_for_qualify_batch_scales_with_inputs() -> None:
    from src.agentic_layer.services.openai_budget_guard import (
        estimate_tokens_for_qualify_batch,
    )

    small = estimate_tokens_for_qualify_batch(2, evidence_chars=200)
    medium = estimate_tokens_for_qualify_batch(10, evidence_chars=1000)
    large = estimate_tokens_for_qualify_batch(10, evidence_chars=2500)
    assert small < medium < large


# ---------------------------------------------------------------------------
# 17.9-A — Qualifier picks up degraded flag and shrinks
# ---------------------------------------------------------------------------


def test_batch_qualify_uses_smaller_evidence_when_degraded() -> None:
    """When the budget guard is degraded, the per-facility evidence
    snippet in the user prompt must be truncated to ≤ 400 chars."""
    import inspect

    from src.agentic_layer.land_intel_agent import LandIntelAgent

    source = inspect.getsource(LandIntelAgent._batch_qualify_candidates)
    # The source must reference an `evidence_char_cap` selection based on
    # the guard's degraded state.
    assert "evidence_char_cap" in source
    assert "guard.is_degraded()" in source
    # And the truncation must be applied to the web_evidence text.
    assert "[:evidence_char_cap]" in source


def test_batch_qualify_marks_guard_on_429() -> None:
    """When the qualifier sees a 429 from OpenAI, it must call
    `guard.mark_degraded(retry_after_seconds=...)` extracted from the
    error message. Lock the regex pattern."""
    import inspect

    from src.agentic_layer.land_intel_agent import LandIntelAgent

    source = inspect.getsource(LandIntelAgent._batch_qualify_candidates)
    assert 'mark_degraded' in source
    assert 'try again in' in source.lower()  # regex pattern


# ---------------------------------------------------------------------------
# 17.9-B — Sentinel-2 STAC fetcher
# ---------------------------------------------------------------------------


def test_sentinel2_fetcher_auto_wires_when_pystac_available() -> None:
    """`build_default_satellite_fetcher()` should pick a Sentinel-2-class
    fetcher when `pystac_client` is importable AND no env override is
    set. This is the "free, opt-in by dependency" contract.

    Note: post-Step-9 the auto path wraps the STAC fetcher in a cassette-
    aware cache (`sentinel2_cached`); either Sentinel-2 variant satisfies
    the contract — what matters is that the offline-default isn't used.
    """
    from src.agentic_layer.services import facility_verifier

    with patch("os.getenv") as mock_getenv:
        mock_getenv.return_value = ""
        with patch.dict("sys.modules", {"pystac_client": MagicMock()}):
            fetcher = facility_verifier.build_default_satellite_fetcher()
            assert fetcher.name in {"sentinel2_stac", "sentinel2_cached"}


def test_offline_fetcher_used_when_pystac_missing() -> None:
    """If `pystac_client` is unimportable, the offline default is wired —
    the one-shot warning explains why."""
    from src.agentic_layer.services import facility_verifier

    import sys
    saved = sys.modules.get("pystac_client")
    if saved is not None:
        sys.modules.pop("pystac_client", None)
    try:
        # Force import to fail by inserting a sentinel that raises on use.
        # The simplest path: clear the env so auto-detect runs, then mock
        # `import pystac_client` to ImportError via patching builtins.
        original_import = __builtins__["__import__"] if isinstance(__builtins__, dict) else __builtins__.__import__

        def _fake_import(name, *args, **kwargs):
            if name == "pystac_client":
                raise ImportError("simulated missing pystac")
            return original_import(name, *args, **kwargs)

        with patch("os.getenv", return_value=""):
            with patch("builtins.__import__", side_effect=_fake_import):
                fetcher = facility_verifier.build_default_satellite_fetcher()
                assert fetcher.name == "offline_default"
    finally:
        if saved is not None:
            sys.modules["pystac_client"] = saved


def test_sentinel2_fetcher_respects_env_override() -> None:
    """Explicit `REOS_FACILITY_VERIFIER_FETCHER=offline_default` must
    override the auto-detection even when pystac_client is present."""
    from src.agentic_layer.services import facility_verifier

    with patch.dict("sys.modules", {"pystac_client": MagicMock()}):
        with patch("os.getenv") as mock_getenv:
            mock_getenv.side_effect = lambda key, default=None: (
                "offline_default" if key == "REOS_FACILITY_VERIFIER_FETCHER" else (default or "")
            )
            fetcher = facility_verifier.build_default_satellite_fetcher()
            assert fetcher.name == "offline_default"


def test_sentinel2_fetcher_picks_lowest_cloud_scene() -> None:
    """Given multiple STAC items, the fetcher must return the one with
    the lowest `eo:cloud_cover` (best image for VLM detection)."""
    from src.agentic_layer.services.facility_verifier import _Sentinel2STACFetcher

    fetcher = _Sentinel2STACFetcher()

    class _FakeAsset:
        def __init__(self, href: str):
            self.href = href

    class _FakeItem:
        def __init__(self, id: str, cc: float):
            self.id = id
            self.properties = {"eo:cloud_cover": cc, "datetime": "2024-01-15T10:00:00Z"}
            self.assets = {"visual": _FakeAsset(f"https://example.com/{id}.jpg")}

    class _FakeSearch:
        def items(self):
            return iter([
                _FakeItem("cloudy", 65.0),
                _FakeItem("clear", 5.0),
                _FakeItem("medium", 25.0),
            ])

    class _FakeClient:
        def search(self, **kwargs):
            return _FakeSearch()

    fetcher._client = _FakeClient()
    fetcher._init_error = None

    img = fetcher.fetch(lat=1.98, lon=103.10, candidate_id="test")
    assert img is not None
    assert img.image_id == "clear", "Should pick the lowest-cloud-cover scene."
    assert img.thumbnail_url == "https://example.com/clear.jpg"


# ---------------------------------------------------------------------------
# 17.9-D — Score clamping
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("raw,expected", [
    (0.5, 0.5),
    (1.0, 1.0),
    (0.0, 0.0),
    (8.0, 0.8),       # 1-10 scale → /10
    (10.0, 1.0),      # boundary → /10
    (50.0, 0.5),      # percent scale → /100
    (95.0, 0.95),
    (-0.5, 0.0),      # clamp negative
    (200.0, 1.0),     # clamp overflow
    ("not-a-num", 0.0),
    (None, 0.0),
])
def test_score_validator_clamps_to_unit_range(raw: Any, expected: float) -> None:
    """Phase 17.9-D — the LLM occasionally emits 1-10 or 0-100 scales
    even when the prompt says (0-1). The validator must normalize ALL
    of these to the unit range."""
    from src.agentic_layer.land_intel_agent import QualifiedDiscoveryCandidate

    c = QualifiedDiscoveryCandidate(
        company_name="X",
        category="industrial_land",
        land_relevance_score=raw,
        treatability="medium",
        handling_difficulty="medium",
        contact_priority="medium",
        confidence_score=raw,
        reasoning="",
    )
    assert c.land_relevance_score == expected
    assert c.confidence_score == expected


# ---------------------------------------------------------------------------
# 17.9-F — GraphRAG skipped when degraded
# ---------------------------------------------------------------------------


def test_graphrag_triplet_skipped_when_budget_degraded() -> None:
    """When the budget guard is degraded, the triplet extraction inside
    `_compile_regional_dossier` must not even attempt the LLM call."""
    import inspect

    from src.agentic_layer.land_intel_agent import LandIntelAgent

    src = inspect.getsource(LandIntelAgent._compile_regional_dossier)
    assert "OpenAIBudgetGuard" in src
    assert "_graphrag_budget_degraded" in src
    assert "GraphRAG triplet extraction SKIPPED" in src


# ---------------------------------------------------------------------------
# 17.9-C — Frontend reasoning display
#
# The per-candidate Decision-Room `site/DiscoveryPanel.tsx` component (with the
# expandable "AI Reasoning" block) was deliberately removed in commit 09654e10
# ("reduce to /swarm cockpit only + Platform rebrand"). The Platform LandIntel frontend
# is now the single `/swarm` cockpit (Map · Monitor · Graph · Report ·
# Assistant), which has no land analogue for this legacy-era panel. The obsolete
# `test_frontend_discovery_panel_uses_expandable_reasoning` test was therefore
# deleted rather than fabricated against a component that no longer exists.
# ---------------------------------------------------------------------------
