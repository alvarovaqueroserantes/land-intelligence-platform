"""Scenario runtime compatibility tests for the current macro-region pipeline."""
from __future__ import annotations

from pathlib import Path

import pytest

from src.api import service as api_service
from src.api.site_service import build_site_dashboard_response
from src.agentic_layer.land_heuristics import build_default_land_plan, queries_from_land_plan
from src.config.logger import RunStatusTracker
from src.config.runtime import (
    build_run_context,
    materialize_legacy_outputs,
    snapshot_legacy_outputs,
    upsert_run_manifest,
    validate_overwrite_request,
)
from src.config.settings import build_anchor_bbox, config, slugify_city_name, write_json_file


def test_slugify_city_name_normalizes_unicode_and_symbols() -> None:
    assert slugify_city_name("Bogotá, Colombia") == "bogota_colombia"
    assert slugify_city_name("Seville / Spain") == "seville_spain"


def test_build_run_context_resolves_versioned_and_overwrite_paths(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(config.Paths, "BASE_DIR", tmp_path)
    monkeypatch.setattr(config.Paths, "SCENARIOS_DIR", tmp_path / "data" / "scenarios")

    versioned = build_run_context(city_name="Sevilla, Spain", storage_mode="versioned", run_id="run-001")
    overwrite = build_run_context(city_name="Sevilla, Spain", storage_mode="overwrite")

    assert versioned.city_slug == "sevilla_spain"
    assert versioned.run_dir.as_posix().endswith("data/scenarios/sevilla_spain/runs/run-001")
    assert overwrite.run_dir.as_posix().endswith("data/scenarios/sevilla_spain/current")
    assert overwrite.run_ref == "current"


def test_build_run_context_derives_dynamic_bbox_for_anchored_runs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(config.Paths, "BASE_DIR", tmp_path)
    monkeypatch.setattr(config.Paths, "SCENARIOS_DIR", tmp_path / "data" / "scenarios")

    anchored = build_run_context(
        city_name="Example Site, Region A, CountryA",
        storage_mode="versioned",
        run_id="run-anchor",
        anchor_site=(10.16001, 20.55711),
        anchor_label="Test anchor",
        anchor_radius_km=75.0,
        scenario_key="reference_single_site_poc",
        provider_overrides={"mapsProvider": "google_places"},
    )
    expected_bbox = build_anchor_bbox(anchored.anchor_site, radius_km=75.0)

    assert anchored.anchor_site == (10.16001, 20.55711)
    assert anchored.anchor_label == "Test anchor"
    assert anchored.anchor_radius_km == 75.0
    assert anchored.scenario_key == "reference_single_site_poc"
    assert anchored.provider_overrides == {"mapsProvider": "google_places"}
    assert anchored.resolved_bbox == pytest.approx(expected_bbox)
    assert anchored.resolved_bbox != config.Spatial.TARGET_BBOX
    assert anchored.metric_crs.startswith("EPSG:")


def test_default_land_plan_is_coordinate_anchored() -> None:
    plan = build_default_land_plan(anchor_site={"lat": 44.0, "lon": 3.3}, radius_km=60.0)

    assert plan["anchor_site"] == {"lat": 44.0, "lon": 3.3}
    assert plan["radius_km"] == pytest.approx(60.0)
    # Land vocabulary: the default plan emits land development-posture roles
    # (greenfield acquisition + brownfield/rezoning redevelopment play), not
    # the retired legacy asset-role tokens.
    assert {target["asset_role"] for target in plan["targets"]} == {"greenfield", "rezoning_play"}
    assert "industrial land for sale" in queries_from_land_plan(plan)


def test_initialize_draft_run_persists_discovery_preflight_contract(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    scenarios_dir = tmp_path / "data" / "scenarios"
    monkeypatch.setattr(api_service, "SCENARIOS_DIR", scenarios_dir)

    draft = api_service.initialize_draft_run(
        "global_oracle_test",
        scenario_id="reference_single_site_poc",
        site={
            "label": "Sevilla Anchor",
            "lat": 37.3891,
            "lon": -5.9845,
            "source_type": "manual_coordinates",
            "source_value": "37.3891,-5.9845",
        },
        search_radius_km=40,
        provider_overrides={"discoveryPlan": {"source": "test", "targets": []}},
    )

    run_dir = Path(draft["runDir"])
    manifest = api_service.read_artifact(run_dir / "manifests" / "run_manifest.json")
    status = api_service.read_artifact(run_dir / "manifests" / "run_status.json")
    city_manifest = api_service.read_artifact(scenarios_dir / "global_oracle_test" / "city_manifest.json")

    assert (run_dir / "04_agentic").exists()
    assert (run_dir / "02_interim").exists()
    assert (run_dir / "03_processed").exists()
    assert (run_dir / "logs").exists()
    assert manifest["workflow_state"] == "draft_discovery"
    assert manifest["status"] == "discovery_preflight"
    assert manifest["anchor_site"] == {"lat": 37.3891, "lon": -5.9845}
    assert manifest["anchor_radius_km"] == pytest.approx(40)
    assert manifest["target_bbox"] == pytest.approx(build_anchor_bbox((37.3891, -5.9845), radius_km=40))
    assert manifest["graph_preflight"]["expectedBackend"] in {"cache_reuse", "direct_overpass_bbox"}
    assert manifest["graph_preflight"]["reason"]
    assert status["workflow_state"] == "draft_discovery"
    assert status["graph_preflight"]["expectedBackend"] == manifest["graph_preflight"]["expectedBackend"]
    assert city_manifest["active_run_ref"] == draft["runRef"]


def test_site_dashboard_reports_execution_and_result_quality() -> None:
    dashboard = build_site_dashboard_response(
        {
            "run_ref": "run-quality",
            "site": {
                "anchorInput": {"lat": 2.1, "lon": 102.9},
                "anchorLabel": "Quality anchor",
                "searchRadiusKm": 50,
            },
            "run_manifest": {
                "status": "completed",
                "workflow_state": "completed",
                "graph_preflight": {"status": "ready", "expectedBackend": "cache_reuse"},
            },
            "run_status": {"state": "completed"},
            "maps_candidate_registry": {
                "status": "completed",
                "provider": {"provider": "google_places", "status": "ready", "configured": True},
                "provider_health": [{"provider": "Google Places", "status": "ready", "configured": True, "message": "ready"}],
                "inventory_fallback_used": False,
                "counts": {
                    "total_candidates": 3,
                    "provider_candidates": 3,
                    "inventory_candidates": 0,
                    "synthetic_candidates": 0,
                    "approved": 1,
                },
                "candidates": [],
            },
            "master_plan": {"execution_mode": "anchored_expansion", "financial_projection": {}, "facilities": []},
            "business_case_projection": {
                "pricing_context": {"rag_assisted": True},
                "site_development_projection": {"source_confidence": 0.8, "facility_predictions": []},
                "summary": {"npv_eur": 1000},
            },
            "topological_insights": {"anchor": "ok"},
            "investment_verdict": {"recommendation": "PROCEED"},
            "final_memo": "memo",
            "paths": {},
        }
    )

    assert dashboard["qualitySignals"]["executionStatus"] == "completed"
    assert dashboard["qualitySignals"]["resultQualityStatus"] in {"high_confidence", "medium_confidence"}
    assert dashboard["qualitySignals"]["discoveryConfidence"] >= 0.8


def test_start_pipeline_rejects_anchor_mismatch_for_anchored_runs(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(api_service, "resolve_anchor", lambda city_slug, run_ref=None: ({"lat": 1.0, "lon": 2.0}, {}))

    with pytest.raises(RuntimeError, match="anchor does not match"):
        api_service.start_pipeline(
            "global_oracle_test",
            mode="anchored_single_site",
            scenario_id="reference_single_site_poc",
            source_run_ref="run-source",
            anchor_site={"lat": 10.16001, "lon": 20.55711},
            anchor_label="Mismatch anchor",
            search_radius_km=50.0,
            provider_overrides={},
        )


def test_validate_overwrite_request_blocks_active_city_runs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(config.Paths, "BASE_DIR", tmp_path)
    monkeypatch.setattr(config.Paths, "SCENARIOS_DIR", tmp_path / "data" / "scenarios")

    context = build_run_context(city_name="Sevilla, Spain", storage_mode="overwrite")
    write_json_file(
        context.city_manifest_path,
        {
            "city_name": context.city_name,
            "city_slug": context.city_slug,
            "active_run_ref": "run-abc",
            "active_runs": ["run-abc"],
            "latest_successful_run_ref": None,
            "available_runs": [],
            "created_at": "2026-03-26T00:00:00Z",
            "updated_at": "2026-03-26T00:00:00Z",
        },
    )

    with pytest.raises(RuntimeError):
        validate_overwrite_request(context)


def test_run_status_tracker_persists_run_and_city_manifests(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(config.Paths, "BASE_DIR", tmp_path)
    monkeypatch.setattr(config.Paths, "SCENARIOS_DIR", tmp_path / "data" / "scenarios")

    context = build_run_context(city_name="Example Site, Region A, CountryA", storage_mode="versioned", run_id="run-123")
    tracker = RunStatusTracker(run_context=context)
    tracker.start(current_stage="Initializing", progress_pct=0)
    tracker.update(progress_pct=30, current_stage="APSP ready", metric_crs="EPSG:32648")
    tracker.complete()

    run_manifest = context.run_manifest_path.read_text(encoding="utf-8")
    city_manifest = context.city_manifest_path.read_text(encoding="utf-8")

    assert "run-123" in run_manifest
    assert "\"status\": \"completed\"" in run_manifest
    assert "\"latest_successful_run_ref\": \"run-123\"" in city_manifest


def test_upsert_run_manifest_persists_anchor_and_target_bbox(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(config.Paths, "BASE_DIR", tmp_path)
    monkeypatch.setattr(config.Paths, "SCENARIOS_DIR", tmp_path / "data" / "scenarios")

    context = build_run_context(
        city_name="Example Site, Region A, CountryA",
        storage_mode="versioned",
        run_id="run-anchored-manifest",
        anchor_site=(10.16001, 20.55711),
    )
    upsert_run_manifest(
        context,
        status="queued",
        progress_pct=5,
        current_stage="Initializing pipeline",
    )

    manifest = context.run_manifest_path.read_text(encoding="utf-8")

    assert "\"anchor_site\"" in manifest
    assert "\"anchor_label\"" in manifest
    assert "\"anchor_radius_km\"" in manifest
    assert "\"scenario_id\"" in manifest
    assert "\"target_bbox\"" in manifest
    assert "\"target_bbox_center\"" in manifest
    assert "\"lat\": 10.16001" in manifest


def test_run_status_tracker_persists_optional_eta_fields(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(config.Paths, "BASE_DIR", tmp_path)
    monkeypatch.setattr(config.Paths, "SCENARIOS_DIR", tmp_path / "data" / "scenarios")

    context = build_run_context(city_name="Sevilla, Spain", storage_mode="versioned", run_id="run-eta")
    tracker = RunStatusTracker(run_context=context)
    tracker.extra.update(
        {
            "stage_started_at": "2026-04-17T18:10:00Z",
            "elapsed_seconds": 12.5,
            "eta_seconds": 34.2,
            "eta_text": "00:34",
        }
    )
    tracker.start(current_stage="Projection", progress_pct=30)

    run_status = context.run_status_path.read_text(encoding="utf-8")
    run_manifest = context.run_manifest_path.read_text(encoding="utf-8")

    assert "\"eta_text\": \"00:34\"" in run_status
    assert "\"elapsed_seconds\": 12.5" in run_manifest


def test_snapshot_legacy_outputs_copies_flat_artifacts_into_run_dir(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(config.Paths, "BASE_DIR", tmp_path)
    monkeypatch.setattr(config.Paths, "DATA_RAW", tmp_path / "data" / "01_raw")
    monkeypatch.setattr(config.Paths, "DATA_INTERIM", tmp_path / "data" / "02_interim")
    monkeypatch.setattr(config.Paths, "DATA_PROCESSED", tmp_path / "data" / "03_processed")
    monkeypatch.setattr(config.Paths, "SCENARIOS_DIR", tmp_path / "data" / "scenarios")

    config.Paths.DATA_RAW.mkdir(parents=True, exist_ok=True)
    config.Paths.DATA_INTERIM.mkdir(parents=True, exist_ok=True)
    config.Paths.DATA_PROCESSED.mkdir(parents=True, exist_ok=True)
    (config.Paths.DATA_RAW / "raw_topology.graphml").write_text("raw", encoding="utf-8")
    (config.Paths.DATA_INTERIM / "metric_topology.graphml").write_text("metric", encoding="utf-8")
    (config.Paths.DATA_PROCESSED / "site_selection_master_plan.json").write_text("{}", encoding="utf-8")

    context = build_run_context(city_name="Sevilla, Spain", storage_mode="versioned", run_id="run-xyz")
    snapshot_legacy_outputs(context)
    upsert_run_manifest(
        context,
        status="completed",
        progress_pct=100,
        current_stage="Pipeline completed",
        metric_crs="EPSG:32648",
    )

    assert (context.raw_dir / "raw_topology.graphml").exists()
    assert (context.interim_dir / "metric_topology.graphml").exists()
    assert (context.processed_dir / "site_selection_master_plan.json").exists()


def test_materialize_legacy_outputs_projects_run_artifacts_back_to_flat_dirs(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(config.Paths, "BASE_DIR", tmp_path)
    monkeypatch.setattr(config.Paths, "DATA_RAW", tmp_path / "data" / "01_raw")
    monkeypatch.setattr(config.Paths, "DATA_INTERIM", tmp_path / "data" / "02_interim")
    monkeypatch.setattr(config.Paths, "DATA_PROCESSED", tmp_path / "data" / "03_processed")
    monkeypatch.setattr(config.Paths, "SCENARIOS_DIR", tmp_path / "data" / "scenarios")

    context = build_run_context(city_name="Sevilla, Spain", storage_mode="versioned", run_id="run-xyz")
    context.create_dirs()
    (context.raw_dir / "raw_topology.graphml").write_text("raw", encoding="utf-8")
    (context.interim_dir / "metric_topology.graphml").write_text("metric", encoding="utf-8")
    (context.processed_dir / "site_selection_master_plan.json").write_text("{}", encoding="utf-8")

    materialize_legacy_outputs(context)

    assert (config.Paths.DATA_RAW / "raw_topology.graphml").exists()
    assert (config.Paths.DATA_INTERIM / "metric_topology.graphml").exists()
    assert (config.Paths.DATA_PROCESSED / "site_selection_master_plan.json").exists()
