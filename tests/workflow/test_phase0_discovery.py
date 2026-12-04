"""Unit tests for :mod:`src.phase0_discovery` and :mod:`src.agentic_layer.landintel_runner`.

The real ``LandIntelAgent.build_maps_candidate_registry`` performs
network I/O against BrightData / Brave / OpenAI / Anthropic. We mock
it out at the import boundary so the tests are deterministic and run
in milliseconds.
"""
from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import patch

import pytest

from src.agentic_layer.landintel_runner import DiscoverySpec, DiscoveryResult, LandIntelRunner
from src.phase0_discovery import DiscoveryOrchestrator


class _FakeAgent:
    """Minimal stand-in for :class:`LandIntelAgent`.

    Writes a deterministic registry to disk so the runner has something
    to read after the call. Captures the invocation count so tests can
    assert the agent ran exactly once per orchestrator invocation.
    """

    instances: list["_FakeAgent"] = []

    def __init__(self):
        _FakeAgent.instances.append(self)
        self.calls = 0

    def build_maps_candidate_registry(self, *, run_dir, run_ref, anchor_lat, anchor_lon, radius_km, **kwargs):
        self.calls += 1
        out = Path(run_dir) / "04_agentic"
        out.mkdir(parents=True, exist_ok=True)
        (out / "maps_candidate_registry.json").write_text(
            json.dumps(
                {
                    "status": "completed",
                    "run_ref": run_ref,
                    "cognitive_failure": False,
                    "candidates": [
                        {"candidate_id": "c1", "optimizer_category": "industrial_land"},
                        {"candidate_id": "c2", "optimizer_category": "residential_land"},
                    ],
                    "counts": {"total_candidates": 2, "by_category": {"industrial_land": 1, "residential_land": 1}},
                    "provider": {"status": "ok"},
                }
            ),
            encoding="utf-8",
        )


@pytest.fixture(autouse=True)
def _reset_fakes(monkeypatch):
    _FakeAgent.instances.clear()
    monkeypatch.setattr("src.agentic_layer.land_intel_agent.LandIntelAgent", _FakeAgent)


def test_runner_invokes_agent_once_and_stamps_fingerprint(workflow_run_context):
    spec = DiscoverySpec(anchor_lat=10.02976, anchor_lon=20.85758, radius_km=50.0)
    runner = LandIntelRunner(workflow_run_context)
    result = runner.execute(spec)
    assert isinstance(result, DiscoveryResult)
    assert result.total_candidates == 2
    assert not result.cognitive_failure
    assert not result.cache_hit
    payload = json.loads(result.registry_path.read_text(encoding="utf-8"))
    assert payload["discovery_spec_fingerprint"] == spec.fingerprint()


def test_runner_is_idempotent_via_cache_hit(workflow_run_context):
    spec = DiscoverySpec(anchor_lat=10.02976, anchor_lon=20.85758, radius_km=50.0)
    runner = LandIntelRunner(workflow_run_context)
    r1 = runner.execute(spec)
    assert not r1.cache_hit
    assert len(_FakeAgent.instances) == 1

    r2 = runner.execute(spec)
    assert r2.cache_hit, "second invocation must reuse the on-disk registry"
    # Only one agent should ever have been constructed.
    assert len(_FakeAgent.instances) == 1


def test_different_spec_invalidates_cache(workflow_run_context):
    spec_a = DiscoverySpec(anchor_lat=10.02976, anchor_lon=20.85758, radius_km=50.0)
    spec_b = DiscoverySpec(anchor_lat=10.02976, anchor_lon=20.85758, radius_km=75.0)  # changed radius
    runner = LandIntelRunner(workflow_run_context)
    runner.execute(spec_a)
    runner.execute(spec_b)
    assert len(_FakeAgent.instances) == 2


def test_runner_propagates_cognitive_failure_when_agent_raises(workflow_run_context, monkeypatch):
    class _BoomAgent:
        def build_maps_candidate_registry(self, **kwargs):
            raise RuntimeError("Anthropic 400")

    monkeypatch.setattr("src.agentic_layer.land_intel_agent.LandIntelAgent", _BoomAgent)
    spec = DiscoverySpec(anchor_lat=10.02976, anchor_lon=20.85758, radius_km=50.0)
    runner = LandIntelRunner(workflow_run_context)
    result = runner.execute(spec)
    assert result.cognitive_failure
    assert "Anthropic 400" in (result.error or "")
    payload = json.loads(result.registry_path.read_text(encoding="utf-8"))
    assert payload["cognitive_failure"] is True


def test_discovery_orchestrator_logs_phase_boundary(workflow_run_context):
    spec = DiscoverySpec(anchor_lat=10.02976, anchor_lon=20.85758, radius_km=50.0)
    result = DiscoveryOrchestrator(workflow_run_context, spec).execute()
    assert result.total_candidates == 2
    # The orchestrator should always set elapsed_seconds at the phase
    # boundary even if the runner thought it was a cache hit.
    assert result.elapsed_seconds >= 0.0
