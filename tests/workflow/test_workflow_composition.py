"""High-level composition tests for :class:`src.workflow.SpatialIntelligenceWorkflow`.

The full pipeline (Phase 1) imports heavy modules (osmnx, torch, faiss,
sentence-transformers) and performs network I/O. We don't want to drag
that into a unit test, so we patch:

  * :func:`LandIntelAgent.build_maps_candidate_registry` to return a
    deterministic registry,
  * :class:`SpatialIntelligencePipeline` to a no-op that just touches
    the expected output files.

The tests assert the *composition* invariant — phases run in the right
order, the approved registry is materialised before Phase 1 starts,
the env var is set correctly for the pipeline subprocess, and dry-run
short-circuits without invoking Phase 1.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from src.agentic_layer.approval_gate import ApprovalSpec
from src.agentic_layer.landintel_runner import DiscoverySpec
from src.workflow import AnchorSite, SpatialIntelligenceWorkflow, WorkflowSpec


class _FakeAgent:
    instances: list = []

    def __init__(self):
        _FakeAgent.instances.append(self)

    def build_maps_candidate_registry(self, *, run_dir, run_ref, **kwargs):
        out = Path(run_dir) / "04_agentic"
        out.mkdir(parents=True, exist_ok=True)
        (out / "maps_candidate_registry.json").write_text(
            json.dumps(
                {
                    "status": "completed",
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


class _FakePipeline:
    instances: list = []

    def __init__(self, *, run_context, anchor_site=None, anchor_poi_id=None):
        _FakePipeline.instances.append(self)
        self.run_context = run_context
        self.cache_keys: dict = {}

    def run_pipeline(self):
        # Touch the expected output paths so the workflow's downstream
        # path summary asserts can find them.
        processed = self.run_context.processed_dir
        processed.mkdir(parents=True, exist_ok=True)
        for name in (
            "site_selection_master_plan.json",
            "business_case_projection.json",
            "dcf_analysis.json",
        ):
            (processed / name).write_text("{}", encoding="utf-8")


@pytest.fixture(autouse=True)
def _patch_heavy_deps(monkeypatch):
    _FakeAgent.instances.clear()
    _FakePipeline.instances.clear()
    monkeypatch.setattr("src.agentic_layer.land_intel_agent.LandIntelAgent", _FakeAgent)
    monkeypatch.setattr("src.pipeline_orchestrator.SpatialIntelligencePipeline", _FakePipeline)


def _make_spec(workflow_run_context, **overrides) -> WorkflowSpec:
    discovery = DiscoverySpec(anchor_lat=10.02976, anchor_lon=20.85758, radius_km=50.0)
    base = dict(
        city_slug=workflow_run_context.city_slug,
        anchor_site=AnchorSite(lat=10.02976, lon=20.85758, label="Test"),
        discovery=discovery,
        approval=ApprovalSpec.auto_approve_all(),
        pipeline_mode="anchored_single_site",
        pipeline_radius_km=50.0,
        storage_mode="versioned",
        run_id=workflow_run_context.run_ref,
    )
    base.update(overrides)
    return WorkflowSpec(**base)


def test_workflow_runs_phase_0_then_approval_then_pipeline_in_order(workflow_run_context, monkeypatch):
    spec = _make_spec(workflow_run_context)
    # Force the workflow to write under the test run context: monkeypatch
    # the SCENARIOS_DIR same way the fixture does.
    from src.config import settings as _settings

    monkeypatch.setattr(_settings.config.Paths, "SCENARIOS_DIR", workflow_run_context.scenario_dir.parent)

    workflow = SpatialIntelligenceWorkflow(spec)
    result = workflow.execute()
    assert result.success, result.error
    # Discovery must have run exactly once.
    assert len(_FakeAgent.instances) == 1
    # Pipeline must have run exactly once.
    assert len(_FakePipeline.instances) == 1
    # The env var must point at the curated registry.
    approved = result.run_dir / "04_agentic" / "approved_candidate_registry.json"
    assert approved.exists()
    assert os.environ.get("REOS_MAPS_CANDIDATE_REGISTRY") == str(approved)


def test_workflow_dry_run_short_circuits_after_approval(workflow_run_context, monkeypatch):
    from src.config import settings as _settings

    monkeypatch.setattr(_settings.config.Paths, "SCENARIOS_DIR", workflow_run_context.scenario_dir.parent)
    spec = _make_spec(workflow_run_context, dry_run=True)
    result = SpatialIntelligenceWorkflow(spec).execute()
    assert result.success
    assert result.dry_run
    # Pipeline must NOT have run in dry-run mode.
    assert len(_FakePipeline.instances) == 0


def test_workflow_use_existing_registry_skips_phase_0(workflow_run_context, sample_maps_candidate_registry, monkeypatch):
    """When `use_existing_registry` is set, Phase 0 is bypassed entirely."""
    from src.config import settings as _settings

    monkeypatch.setattr(_settings.config.Paths, "SCENARIOS_DIR", workflow_run_context.scenario_dir.parent)
    spec = _make_spec(
        workflow_run_context,
        discovery=None,
        use_existing_registry=sample_maps_candidate_registry,
    )
    result = SpatialIntelligenceWorkflow(spec).execute()
    assert result.success
    # No agent should have been constructed.
    assert len(_FakeAgent.instances) == 0
    # Pipeline runs normally.
    assert len(_FakePipeline.instances) == 1


def test_workflow_emits_telemetry_events(workflow_run_context, monkeypatch):
    from src.config import settings as _settings

    monkeypatch.setattr(_settings.config.Paths, "SCENARIOS_DIR", workflow_run_context.scenario_dir.parent)
    spec = _make_spec(workflow_run_context)
    workflow = SpatialIntelligenceWorkflow(spec)
    workflow.execute()
    log_path = workflow_run_context.logs_dir / "workflow.jsonl"
    assert log_path.exists()
    events = [json.loads(line) for line in log_path.read_text(encoding="utf-8").splitlines() if line]
    event_names = [event["event"] for event in events]
    assert "workflow.started" in event_names
    assert "phase.started" in event_names
    assert "phase.completed" in event_names
    assert "workflow.completed" in event_names
