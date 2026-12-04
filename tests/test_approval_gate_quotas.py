"""W5 — Stratified per-category quotas in ApprovalGate."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.agentic_layer.approval_gate import ApprovalGate, ApprovalSpec
from src.config.runtime import RunContext


@pytest.fixture
def run_context(tmp_path: Path) -> RunContext:
    run_dir = tmp_path / "scen" / "runs" / "20260525T010000Z"
    (run_dir / "04_agentic").mkdir(parents=True)
    return RunContext(
        root_dir=tmp_path,
        city_name="test",
        city_slug="test",
        storage_mode="versioned",
        run_id="20260525T010000Z",
        run_ref="20260525T010000Z",
        base_crs="EPSG:4326",
        metric_crs_override=None,
        network_type=None,
        scenario_dir=tmp_path / "scen",
        run_dir=run_dir,
        raw_dir=run_dir / "01_raw",
        interim_dir=run_dir / "02_interim",
        processed_dir=run_dir / "03_processed",
        logs_dir=run_dir / "logs",
        manifests_dir=run_dir / "manifests",
        city_manifest_path=tmp_path / "scen" / "city_manifest.json",
        run_manifest_path=run_dir / "manifests" / "run_manifest.json",
        run_status_path=run_dir / "manifests" / "run_status.json",
        pipeline_log_path=run_dir / "logs" / "pipeline.log",
        artifact_manifest_path=run_dir / "manifests" / "artifact_manifest.json",
        benchmark_metrics_path=run_dir / "manifests" / "benchmark_metrics.json",
        cache_policy="reuse",
        topology_mode="landmark_witness",
        distance_backend="mssp_sparse",
        thread_profile="auto",
        preflight_policy="warn",
        target_bbox={"north": 2.0, "south": 1.0, "east": 104.0, "west": 21.07366},
        anchor_site=None,
        anchor_label=None,
        anchor_radius_km=100.0,
        anchor_poi_id=None,
        scenario_key=None,
    )


def _candidate(cid: str, cat: str, priority: float) -> dict:
    return {
        "candidate_id": cid,
        "company_name": f"Company {cid}",
        "optimizer_category": cat,
        "priority_score": priority,
        "lat": 1.5,
        "lon": 103.5,
    }


def _write_source_registry(run_context: RunContext, candidates: list[dict]) -> Path:
    path = run_context.run_dir / "04_agentic" / "maps_candidate_registry.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({
        "schema_version": "1.0.0",
        "status": "completed",
        "cognitive_failure": False,
        "candidates": candidates,
        "counts": {"total_candidates": len(candidates)},
    }), encoding="utf-8")
    return path


# ── Legacy parity ───────────────────────────────────────────────────────────

def test_no_quotas_no_ceiling_approves_everything(run_context):
    candidates = [
        _candidate(f"c{i}", cat, prio)
        for i, (cat, prio) in enumerate([("industrial_land", 0.9), ("industrial_land", 0.8), ("residential_land", 0.7)])
    ]
    src = _write_source_registry(run_context, candidates)
    gate = ApprovalGate(run_context=run_context, source_registry=src)
    result = gate.apply(ApprovalSpec.auto_approve_all())
    assert result.approved_count == 3
    payload = json.loads(result.approved_registry_path.read_text())
    states = [c["approval_state"] for c in payload["candidates"]]
    assert states.count("approved") == 3


# ── Stratified quotas ───────────────────────────────────────────────────────

def test_quotas_admit_top_n_per_category(run_context):
    candidates = [
        _candidate("p1", "industrial_land", 0.9),
        _candidate("p2", "industrial_land", 0.7),
        _candidate("p3", "industrial_land", 0.5),
        _candidate("f1", "commercial_land", 0.4),
        _candidate("f2", "commercial_land", 0.3),
        _candidate("h1", "mixed_development_land", 0.6),
    ]
    src = _write_source_registry(run_context, candidates)
    spec = ApprovalSpec.auto_approve_all(
        per_category_quotas={"industrial_land": 2, "commercial_land": 1, "mixed_development_land": 1},
        global_safety_ceiling=10,
        quota_strategy="strict",
    )
    gate = ApprovalGate(run_context=run_context, source_registry=src)
    result = gate.apply(spec)
    assert result.approved_count == 4
    payload = json.loads(result.approved_registry_path.read_text())
    approved_ids = sorted(
        c["candidate_id"] for c in payload["candidates"]
        if c["approval_state"] == "approved"
    )
    # Industrial land picks top 2 by priority (p1, p2), commercial_land picks 1 (f1), mixed_development_land 1 (h1)
    assert approved_ids == ["f1", "h1", "p1", "p2"]
    # The 2 rejected entries should be present with rejection_reason
    rejected = [c for c in payload["candidates"] if c["approval_state"] == "rejected"]
    assert len(rejected) == 2
    assert all(c.get("rejection_reason") == "quota_exceeded" for c in rejected)


def test_global_safety_ceiling_truncates(run_context):
    """Even when per-category quotas would admit more, the global ceiling is hard."""
    candidates = [_candidate(f"p{i}", "industrial_land", 1 - i * 0.01) for i in range(10)]
    src = _write_source_registry(run_context, candidates)
    spec = ApprovalSpec.auto_approve_all(
        per_category_quotas={"industrial_land": 100},
        global_safety_ceiling=3,
    )
    gate = ApprovalGate(run_context=run_context, source_registry=src)
    result = gate.apply(spec)
    assert result.approved_count == 3


def test_anchor_poi_id_bypass_always_approved(run_context):
    """The anchor candidate is approved even when its category quota=0."""
    candidates = [
        _candidate("anchor-id", "industrial_land", 0.1),
        _candidate("rich", "industrial_land", 0.9),
        _candidate("rich2", "industrial_land", 0.85),
    ]
    src = _write_source_registry(run_context, candidates)
    spec = ApprovalSpec.auto_approve_all(
        per_category_quotas={"industrial_land": 1},
        global_safety_ceiling=2,
        anchor_poi_id="anchor-id",
    )
    gate = ApprovalGate(run_context=run_context, source_registry=src)
    result = gate.apply(spec)
    payload = json.loads(result.approved_registry_path.read_text())
    approved = [c for c in payload["candidates"] if c["approval_state"] == "approved"]
    ids = sorted(c["candidate_id"] for c in approved)
    assert "anchor-id" in ids  # anchor survives despite low priority
    # is_anchor flag stamped
    anchor_row = next(c for c in approved if c["candidate_id"] == "anchor-id")
    assert anchor_row["is_anchor"] is True


def test_fill_down_redistributes_unused_slots(run_context):
    """If industrial land has more demand than its quota and other buckets are under-filled,
    fill_down passes the unused slots to the next-highest-priority candidates."""
    candidates = [
        _candidate("p1", "industrial_land", 0.95),
        _candidate("p2", "industrial_land", 0.90),
        _candidate("p3", "industrial_land", 0.85),
        _candidate("p4", "industrial_land", 0.80),
        _candidate("fw1", "commercial_land", 0.30),  # only 1 in the commercial_land bucket
    ]
    src = _write_source_registry(run_context, candidates)
    spec = ApprovalSpec.auto_approve_all(
        per_category_quotas={"industrial_land": 2, "commercial_land": 3},  # commercial_land over-allocated
        global_safety_ceiling=5,
        quota_strategy="fill_down",
    )
    gate = ApprovalGate(run_context=run_context, source_registry=src)
    result = gate.apply(spec)
    # industrial land admits p1, p2 by quota. commercial_land only has fw1 (1 < 3 → 2 slots free).
    # fill_down redistributes them to the next-priority remaining (p3, p4) up to ceiling.
    assert result.approved_count == 5  # p1, p2, fw1, p3, p4


# ── P2 — HARD ZERO forced-inference quotas ────────────────────────────────


def test_hard_zero_industrial_residential_quotas(run_context):
    """P2 acceptance — industrial_land=0 and residential_land=0 reject every candidate of
    those categories regardless of priority; non-palm rows survive."""
    candidates = [
        _candidate("p1", "industrial_land", 0.99),     # high priority but capped
        _candidate("p2", "industrial_land", 0.95),
        _candidate("poul1", "residential_land", 0.90),
        _candidate("fw1", "commercial_land", 0.70),
        _candidate("mo1", "transit_oriented_land", 0.65),
        _candidate("ai1", "agro_industrial", 0.60),
        _candidate("hb1", "mixed_development_land", 0.55),
    ]
    src = _write_source_registry(run_context, candidates)
    spec = ApprovalSpec.auto_approve_all(
        per_category_quotas={
            "industrial_land": 0, "residential_land": 0,
            "commercial_land": 80, "transit_oriented_land": 60,
            "agro_industrial": 50, "mixed_development_land": 50,
        },
        global_safety_ceiling=240,
        quota_strategy="strict",   # critical: not fill_down — industrial land must stay 0
    )
    gate = ApprovalGate(run_context=run_context, source_registry=src)
    result = gate.apply(spec)
    payload = json.loads(result.approved_registry_path.read_text())

    approved = [c for c in payload["candidates"] if c["approval_state"] == "approved"]
    approved_cats = {c["optimizer_category"] for c in approved}
    rejected = [c for c in payload["candidates"] if c["approval_state"] == "rejected"]

    # industrial land + residential_land must not appear in approved.
    assert "industrial_land" not in approved_cats
    assert "residential_land" not in approved_cats
    # Every non-palm category must have ≥ 1 approved candidate.
    assert {"commercial_land", "transit_oriented_land", "agro_industrial", "mixed_development_land"} <= approved_cats
    # industrial land + residential_land rejected with quota_exceeded.
    rejected_cats = {c["optimizer_category"] for c in rejected}
    assert "industrial_land" in rejected_cats
    assert "residential_land" in rejected_cats
    assert all(c.get("rejection_reason") == "quota_exceeded" for c in rejected)


# ── Workflow wiring ─────────────────────────────────────────────────────────

def test_workflow_auto_spec_passes_quotas_through():
    """When the CLI surface declares quotas, ApprovalSpec built by the workflow
    layer carries them through."""
    from src.agentic_layer.approval_gate import ApprovalSpec
    spec = ApprovalSpec.auto_approve_all(
        per_category_quotas={"industrial_land": 60, "commercial_land": 40},
        global_safety_ceiling=200,
        quota_strategy="fill_down",
        anchor_poi_id="some-id",
    )
    assert spec.per_category_quotas["commercial_land"] == 40
    assert spec.global_safety_ceiling == 200
    assert spec.anchor_poi_id == "some-id"
    assert spec.anchor_poi_id_bypass is True
