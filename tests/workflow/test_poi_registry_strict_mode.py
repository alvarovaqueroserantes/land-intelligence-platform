"""Strict-mode tests for :class:`src.spatial_metric.poi_registry.PoiRegistryBuilder`.

The plan's acceptance criterion for Unit 1 says:
  ``Running the pipeline orchestrator without setting
   REOS_MAPS_CANDIDATE_REGISTRY fails at Sub-Phase 1.1B with a clear
   error message.``

These tests cover that contract without spinning up the full pipeline:
they construct the builder directly and assert the raise/no-raise
behaviour under each combination of the strict flag.
"""
from __future__ import annotations

from pathlib import Path

import pytest


def _builder(workflow_run_context):
    """Helper: construct a PoiRegistryBuilder rooted at the test run context."""
    from src.spatial_metric.poi_registry import PoiRegistryBuilder

    return PoiRegistryBuilder(run_context=workflow_run_context)


def test_strict_mode_raises_when_registry_missing(workflow_run_context, monkeypatch):
    monkeypatch.setenv("REOS_REQUIRE_APPROVED_REGISTRY", "1")
    monkeypatch.delenv("REOS_MAPS_CANDIDATE_REGISTRY", raising=False)
    builder = _builder(workflow_run_context)
    # Don't pass a graph; the strict check happens before any graph load.
    with pytest.raises(RuntimeError, match="REOS_MAPS_CANDIDATE_REGISTRY"):
        builder.execute(graph=object())


def test_strict_mode_raises_when_registry_path_does_not_exist(workflow_run_context, monkeypatch, tmp_path):
    bogus = tmp_path / "not_here.json"
    monkeypatch.setenv("REOS_REQUIRE_APPROVED_REGISTRY", "1")
    monkeypatch.setenv("REOS_MAPS_CANDIDATE_REGISTRY", str(bogus))
    builder = _builder(workflow_run_context)
    with pytest.raises(FileNotFoundError, match="not_here.json"):
        builder.execute(graph=object())


def test_non_strict_mode_delegates_to_legacy(workflow_run_context, monkeypatch):
    """When the flag is off, the legacy delegate is invoked and we get a
    DeprecationWarning. We intercept the delegate so the test runs in
    milliseconds and doesn't hit the network."""
    monkeypatch.delenv("REOS_REQUIRE_APPROVED_REGISTRY", raising=False)
    monkeypatch.delenv("REOS_MAPS_CANDIDATE_REGISTRY", raising=False)

    delegate_called = {}

    def _fake_legacy(**kwargs):
        delegate_called.update(kwargs)
        return {"status": "ok-fake", "sites": []}

    monkeypatch.setattr(
        "src.spatial_metric.legacy.landintel_inline_fallback.run_land_intel_discovery_legacy",
        _fake_legacy,
    )

    builder = _builder(workflow_run_context)
    # Direct unit call into the private shim — the goal here is to
    # verify the routing decision, not a full execute() round-trip.
    result = builder._run_land_intel_discovery(
        graph=object(),
        named_sites=[],
        parcel_nodes={},
        secondary_nodes={},
        parsing={},
        allow_inventory_fallback=False,
    )
    assert result == {"status": "ok-fake", "sites": []}
    # The delegate must have received the run-context-derived params.
    assert delegate_called["anchor_radius_km"] == workflow_run_context.anchor_radius_km
