"""Phase 4 (G-08) — `sweep_multi_anchor` cross-target concurrency tests.

Locks the four documented invariants:
  • All anchors run in parallel via a thread pool.
  • One anchor's failure (CognitiveProviderError or otherwise) does NOT
    poison the others.
  • Per-anchor results are returned in input order regardless of completion order.
  • The aggregate counts (`succeeded_count`, `failed_count`) match.

All tests stub the inner `build_maps_candidate_registry` so no real sweep
runs. The thread-pool dispatch + per-anchor isolation is what's under test.
"""
from __future__ import annotations

import threading
import time
from typing import Any

import pytest


def _agent():
    """Construct a fresh LandIntelAgent. The .env autoload is unaffected by
    a fresh instance — we are not exercising the live sweep path."""
    from src.agentic_layer.land_intel_agent import LandIntelAgent

    return LandIntelAgent()


def _anchor(run_ref: str, lat: float = 1.8, lon: float = 20.65958) -> dict[str, Any]:
    return {
        "run_dir": f"/tmp/{run_ref}",
        "run_ref": run_ref,
        "anchor_lat": lat,
        "anchor_lon": lon,
        "radius_km": 50.0,
    }


def test_runs_every_anchor_and_returns_results_in_input_order(monkeypatch: pytest.MonkeyPatch) -> None:
    agent = _agent()
    invocations: list[str] = []

    def stub(self, *, run_dir, run_ref, anchor_lat, anchor_lon, radius_km, **_):
        invocations.append(run_ref)
        return {"status": "completed", "run_ref": run_ref, "candidates": []}

    from src.agentic_layer.land_intel_agent import LandIntelAgent
    monkeypatch.setattr(LandIntelAgent, "build_maps_candidate_registry", stub)

    anchors = [_anchor("R1"), _anchor("R2"), _anchor("R3"), _anchor("R4")]
    summary = agent.sweep_multi_anchor(anchors=anchors)

    assert summary["anchor_count"] == 4
    assert summary["succeeded_count"] == 4
    assert summary["failed_count"] == 0
    # Results returned in input order (R1, R2, R3, R4) regardless of completion order.
    assert [r["run_ref"] for r in summary["results"]] == ["R1", "R2", "R3", "R4"]
    # Every anchor was invoked.
    assert sorted(invocations) == ["R1", "R2", "R3", "R4"]


def test_one_anchor_failure_does_not_poison_others(monkeypatch: pytest.MonkeyPatch) -> None:
    """Simulate R2 raising CognitiveProviderError; R1, R3, R4 must still complete."""
    agent = _agent()
    from src.agentic_layer.land_intel_agent import CognitiveProviderError, LandIntelAgent

    def stub(self, *, run_dir, run_ref, anchor_lat, anchor_lon, radius_km, **_):
        if run_ref == "R2":
            raise CognitiveProviderError(f"all LLM providers failed for {run_ref}")
        return {"status": "completed", "run_ref": run_ref, "candidates": []}

    monkeypatch.setattr(LandIntelAgent, "build_maps_candidate_registry", stub)

    anchors = [_anchor("R1"), _anchor("R2"), _anchor("R3"), _anchor("R4")]
    summary = agent.sweep_multi_anchor(anchors=anchors)

    assert summary["anchor_count"] == 4
    assert summary["succeeded_count"] == 3
    assert summary["failed_count"] == 1
    statuses = {r["run_ref"]: r["status"] for r in summary["results"]}
    assert statuses == {"R1": "completed", "R2": "failed", "R3": "completed", "R4": "completed"}

    # The R2 result records the cognitive-failure error message.
    r2 = next(r for r in summary["results"] if r["run_ref"] == "R2")
    assert r2["registry"] is None
    assert "COGNITIVE_API_UNAVAILABLE" in r2["error"]


def test_generic_exception_is_captured_per_anchor(monkeypatch: pytest.MonkeyPatch) -> None:
    """Non-cognitive exceptions are still isolated to the failing anchor."""
    agent = _agent()
    from src.agentic_layer.land_intel_agent import LandIntelAgent

    def stub(self, *, run_dir, run_ref, anchor_lat, anchor_lon, radius_km, **_):
        if run_ref == "R-bad":
            raise RuntimeError("transient network glitch")
        return {"status": "completed", "run_ref": run_ref, "candidates": []}

    monkeypatch.setattr(LandIntelAgent, "build_maps_candidate_registry", stub)

    summary = agent.sweep_multi_anchor(
        anchors=[_anchor("R-good"), _anchor("R-bad"), _anchor("R-good-2")]
    )
    assert summary["succeeded_count"] == 2
    assert summary["failed_count"] == 1
    bad = next(r for r in summary["results"] if r["run_ref"] == "R-bad")
    assert "transient network glitch" in bad["error"]


def test_anchors_run_concurrently(monkeypatch: pytest.MonkeyPatch) -> None:
    """If the four anchors run sequentially, total wall-time ≥ 4 × per-anchor
    sleep. Concurrent execution finishes in close to one per-anchor sleep."""
    agent = _agent()
    from src.agentic_layer.land_intel_agent import LandIntelAgent
    barrier = threading.Barrier(4)

    def stub(self, *, run_dir, run_ref, anchor_lat, anchor_lon, radius_km, **_):
        # All four threads must reach the barrier — proves they run in parallel.
        barrier.wait(timeout=5.0)
        return {"status": "completed", "run_ref": run_ref, "candidates": []}

    monkeypatch.setattr(LandIntelAgent, "build_maps_candidate_registry", stub)

    anchors = [_anchor(f"R{i}") for i in range(4)]
    t0 = time.time()
    summary = agent.sweep_multi_anchor(anchors=anchors, max_workers=4)
    elapsed = time.time() - t0
    # If sequential, the 5-second barrier timeout would dominate (failed barrier).
    assert summary["succeeded_count"] == 4
    # Concurrency proven by completion under the barrier deadline.
    assert elapsed < 5.0


def test_common_kwargs_merge_with_anchor_specific_overrides(monkeypatch: pytest.MonkeyPatch) -> None:
    agent = _agent()
    captured_kwargs: list[dict[str, Any]] = []
    from src.agentic_layer.land_intel_agent import LandIntelAgent

    def stub(self, **kwargs):
        captured_kwargs.append(kwargs)
        return {"status": "completed", "run_ref": kwargs.get("run_ref"), "candidates": []}

    monkeypatch.setattr(LandIntelAgent, "build_maps_candidate_registry", stub)

    anchors = [
        {**_anchor("R1"), "radius_km": 100.0},  # anchor wins
        _anchor("R2"),  # falls back to common
    ]
    agent.sweep_multi_anchor(
        anchors=anchors,
        common_kwargs={"radius_km": 60.0, "tier_schedule_km": (25.0, 50.0)},
    )
    by_run_ref = {k["run_ref"]: k for k in captured_kwargs}
    assert by_run_ref["R1"]["radius_km"] == 100.0
    assert by_run_ref["R2"]["radius_km"] == 50.0  # anchor's own value
    # tier_schedule_km comes from common_kwargs.
    assert by_run_ref["R1"]["tier_schedule_km"] == (25.0, 50.0)
    assert by_run_ref["R2"]["tier_schedule_km"] == (25.0, 50.0)


def test_zero_anchors_returns_empty_summary() -> None:
    agent = _agent()
    summary = agent.sweep_multi_anchor(anchors=[])
    assert summary == {
        "anchor_count": 0,
        "succeeded_count": 0,
        "failed_count": 0,
        "results": [],
    }
