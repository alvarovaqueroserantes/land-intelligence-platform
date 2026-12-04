"""Shared fixtures for the workflow tests.

The fixtures here construct a minimal :class:`RunContext` rooted at the
test's ``tmp_path`` so each test runs in isolation and never touches the
real ``data/scenarios/`` directories.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest


@pytest.fixture
def workflow_run_context(tmp_path: Path, monkeypatch):
    """A RunContext whose ``run_dir`` is fully self-contained under ``tmp_path``.

    Uses ``monkeypatch`` to override ``config.Paths.SCENARIOS_DIR`` so
    ``build_run_context`` writes into the test's temp directory rather
    than the real project tree.
    """
    from src.config import settings as _settings
    from src.config.runtime import build_run_context

    scenarios_dir = tmp_path / "scenarios"
    scenarios_dir.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(_settings.config.Paths, "SCENARIOS_DIR", scenarios_dir)

    ctx = build_run_context(
        city_name="test_city",
        storage_mode="versioned",
        run_id="test_run_123",
        anchor_site=(10.02976, 20.85758),
        anchor_label="Test Anchor",
        anchor_radius_km=50.0,
    )
    ctx.create_dirs()
    (ctx.run_dir / "04_agentic").mkdir(parents=True, exist_ok=True)
    return ctx


@pytest.fixture
def sample_maps_candidate_registry(workflow_run_context):
    """Write a minimal but realistic Phase-0 registry to disk and return the path."""
    payload = {
        "status": "completed",
        "run_ref": workflow_run_context.run_ref,
        "cognitive_failure": False,
        "candidates": [
            {
                "candidate_id": "c1",
                "company_name": "Acme Industrial Estate",
                "optimizer_category": "industrial_land",
                "lat": 1.81,
                "lon": 20.5,
                "approval_state": "pending_review",
                "promote_to_optimizer": False,
                "provider": "google_places",
            },
            {
                "candidate_id": "c2",
                "company_name": "Example Residential Land",
                "optimizer_category": "residential_land",
                "lat": 1.79,
                "lon": 20.32998,
                "approval_state": "pending_review",
                "promote_to_optimizer": False,
                "provider": "google_places",
            },
            {
                "candidate_id": "c3",
                "company_name": "Greenwood Commercial Plot",
                "optimizer_category": "commercial_land",
                "lat": 1.82,
                "lon": 20.5,
                "approval_state": "pending_review",
                "promote_to_optimizer": False,
                "provider": "brave",
            },
        ],
        "counts": {
            "total_candidates": 3,
            "by_category": {"industrial_land": 1, "residential_land": 1, "commercial_land": 1},
        },
    }
    path = workflow_run_context.run_dir / "04_agentic" / "maps_candidate_registry.json"
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return path
