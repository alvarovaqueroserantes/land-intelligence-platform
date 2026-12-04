from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from src.api import app as api_app_module
from src.api import service as api_service
from src.config.settings import write_json_file
from src.runtime.academy.job_bus import LocalJsonJobBus
from src.runtime.academy.executor import execute_job
from src.runtime.academy.schemas import RunJob
from src.runtime.artifacts import LocalArtifactStore
from src.runtime.graphectory import GraphectoryAuditor
from src.runtime.halo.scheduler import build_pipeline_dag
from src.runtime.policy import PolicyEngine
from src.runtime.runs import RunRepository
from src.runtime.topaz.router import TopazRouter
from src.api.site_service import build_site_dashboard_response


def test_local_artifact_store_round_trips_json_and_catalog(tmp_path: Path) -> None:
    store = LocalArtifactStore(root=tmp_path)
    pointer = store.put_json("runs/run-1/manifests/run_status.json", {"state": "completed"})

    assert pointer.media_type == "application/json"
    assert store.get_json("runs/run-1/manifests/run_status.json")["state"] == "completed"
    assert store.get_base64("runs/run-1/manifests/run_status.json")
    assert store.list_run_artifacts(tmp_path / "runs" / "run-1")


def test_run_repository_resolves_existing_scenario_layout(tmp_path: Path) -> None:
    data_root = tmp_path / "data"
    scenario_dir = data_root / "scenarios" / "region_a_countryc_macro_region"
    run_dir = scenario_dir / "runs" / "run-1"
    write_json_file(
        scenario_dir / "city_manifest.json",
        {
            "city_name": "Region A-CountryC Macro Region",
            "city_slug": "region_a_countryc_macro_region",
            "latest_successful_run_ref": "run-1",
            "available_runs": [{"run_ref": "run-1", "status": "completed"}],
        },
    )
    write_json_file(run_dir / "manifests" / "run_status.json", {"state": "completed"})

    repo = RunRepository(data_root=data_root)
    paths = repo.resolve_run_paths("region_a_countryc_macro_region")

    assert paths.run_ref == "run-1"
    assert repo.read_json(paths.artifacts["runStatus"])["state"] == "completed"
    assert repo.artifact_catalog("region_a_countryc_macro_region", "run-1")["artifacts"]


def test_academy_local_job_bus_submits_idempotently(tmp_path: Path) -> None:
    bus = LocalJsonJobBus(runtime_root=tmp_path / "academy")
    job = RunJob(job_type="pipeline", scenario_id="reference_single_site_poc", idempotency_key="same")
    first = bus.submit(job)
    second = bus.submit(RunJob(job_type="pipeline", idempotency_key="same"))

    assert first.job_id == second.job_id
    assert bus.get(first.job_id).status == "queued"  # type: ignore[union-attr]
    assert bus.events(first.job_id)[0]["eventType"] == "queued"
    assert bus.cancel(first.job_id).status == "cancelled"  # type: ignore[union-attr]


def test_academy_local_job_bus_leases_and_cancels_by_run(tmp_path: Path) -> None:
    bus = LocalJsonJobBus(runtime_root=tmp_path / "academy")
    bus.submit(RunJob(job_type="landintel", run_ref="run-1"))

    leased = bus.lease_next(worker_id="worker-1")

    assert leased is not None
    assert leased.status == "leased"
    cancelled = bus.cancel_run("run-1")
    assert cancelled[0].status == "cancelled"


def test_academy_executor_runs_registered_meta_tool() -> None:
    job = RunJob(
        job_type="meta_tool",
        payload={"tool": "site_due_diligence_bundle", "input": {"runRef": "run-1"}},
    )

    result = execute_job(job)

    assert result["tool"] == "site_due_diligence_bundle"
    assert result["result"]["status"] == "planned"


def test_halo_pipeline_dag_exposes_parallelizable_shape() -> None:
    dag = build_pipeline_dag(include_landintel=True, include_tribunal=True)
    manifest = dag.to_manifest()
    node_ids = [node["nodeId"] for node in manifest["nodes"]]

    assert "gnn_inference" in node_ids
    assert "alns" in node_ids
    assert "tribunal" in node_ids
    assert manifest["nodeCount"] >= 10


def test_topaz_router_records_model_decision(tmp_path: Path, monkeypatch) -> None:
    audit_path = tmp_path / "llm_calls.jsonl"
    monkeypatch.setenv("REOS_LLM_ROUTING_MODE", "cost_saver")
    # Pin the fallback flag off so this asserts the disabled-fallback path
    # deterministically, regardless of any ambient .env (the enabled path is
    # covered by test_topaz_router_records_fallback_model_only_when_enabled).
    monkeypatch.delenv("REOS_LLM_FALLBACK_ENABLED", raising=False)
    monkeypatch.delenv("REOS_OPENAI_MODEL", raising=False)
    router = TopazRouter(audit_path=audit_path)

    decision = router.route("frontier_math", requested_role="debate")

    assert decision.role == "debate"
    assert decision.fallback_model is None
    assert decision.risk_tier == "high"
    assert audit_path.read_text(encoding="utf-8")


def test_topaz_router_records_fallback_model_only_when_enabled(tmp_path: Path, monkeypatch) -> None:
    audit_path = tmp_path / "llm_calls.jsonl"
    monkeypatch.setenv("REOS_LLM_FALLBACK_ENABLED", "1")
    monkeypatch.setenv("REOS_OPENAI_MODEL", "gpt-test")
    router = TopazRouter(audit_path=audit_path)

    decision = router.route("reasoning")

    assert decision.fallback_model == "gpt-test"


def test_policy_engine_blocks_invalid_anchor_radius() -> None:
    engine = PolicyEngine()
    decisions = engine.evaluate_pipeline_launch(site={"lat": 120, "lon": 0}, search_radius_km=300)

    assert any(decision.decision == "deny" for decision in decisions)


def test_graphectory_auditor_flags_missing_sections_and_policy_failures() -> None:
    audit = GraphectoryAuditor().audit(
        {"investment_verdict": {"recommendation": "PROCEED"}},
        policy_decisions=[{"decision": "deny", "policy": "test"}],
    )

    assert audit["status"] == "blocked"
    assert audit["scores"]["policyCompliance"] == 0.0


def test_job_api_contract_queues_and_reads_events() -> None:
    client = TestClient(api_app_module.app)

    response = client.post(
        "/api/v1/jobs",
        json={
            "jobType": "pipeline",
            "scenarioId": "reference_single_site_poc",
            "payload": {"mode": "anchored_single_site"},
            "idempotencyKey": "test-job-api-contract",
        },
    )

    assert response.status_code == 200
    job_id = response.json()["job"]["jobId"]
    assert client.get(f"/api/v1/jobs/{job_id}").status_code == 200
    events = client.get(f"/api/v1/jobs/{job_id}/events").json()["events"]
    assert events[0]["eventType"] == "queued"


def test_job_api_contract_cancels_job() -> None:
    client = TestClient(api_app_module.app)
    response = client.post(
        "/api/v1/jobs",
        json={"jobType": "meta_tool", "payload": {"tool": "site_due_diligence_bundle"}},
    )
    job_id = response.json()["job"]["jobId"]

    cancel_response = client.post(f"/api/v1/jobs/{job_id}/cancel")

    assert cancel_response.status_code == 200
    assert cancel_response.json()["job"]["status"] == "cancelled"


def test_site_dashboard_response_includes_explainability_and_provider_provenance() -> None:
    payload = build_site_dashboard_response(
        {
            "run_ref": "run-1",
            "site": {
                "anchorLabel": "Reference Mill",
                "anchorInput": {"lat": 1.8, "lon": 20.65958},
                "searchRadiusKm": 50,
            },
            "master_plan": {
                "execution_mode": "anchored_single_site",
                "financial_projection": {
                    "total_buildable_area_sqm": 120000,
                    "projected_capex_eur": 10000000,
                    "post_tax_roi_pct": 18.5,
                    "estimated_ci_score_gco2e_mj": 12.2,
                },
                "selected_site": {
                    "node_id": "anchor-1",
                    "input_wgs84_lat": 1.8,
                    "input_wgs84_lon": 20.65958,
                    "snapped_wgs84_lat": 1.801,
                    "snapped_wgs84_lon": 20.5,
                },
                "facilities": [
                    {
                        "node_id": "anchor-1",
                        "display_name": "Reference Mill Hub",
                        "wgs84_lat": 1.801,
                        "wgs84_lon": 20.5,
                        "facility_type": "master_hub",
                    }
                ],
                "temporal_roadmap": [{"phase": "Phase 0", "description": "Anchor hub"}],
            },
            "poi_registry": {
                "named_sites": [
                    {
                        "source_id": "residential_land-1",
                        "name": "Example Poultry Co Farm",
                        "category": "residential_land",
                        "wgs84_lat": 1.82,
                        "wgs84_lon": 20.5,
                        "capacity": 5000,
                    }
                ]
            },
            "business_case_projection": {
                "summary": {"npv_eur": 2500000, "post_tax_roi_pct": 18.5},
                "dcf_analysis": {"irr_pct": 19.2, "payback_years": 5.1},
                "sensitivity_pareto": {"servicing_cost_delta": 2000000},
                "site_development_projection": {
                    "estimated_gdv": 3_200_000,
                    "development_potential_score": 0.62,
                },
            },
            "maps_candidate_registry": {
                "status": "completed",
                "provider": {"provider": "google_places", "status": "ready"},
                "inventory_fallback": {"inventory_fallback_used": False},
                "counts": {"total_candidates": 1, "approved": 0},
                "candidates": [{"candidate_id": "candidate-1", "scoring_mode": "deterministic_fallback"}],
            },
            "investment_verdict": {"recommendation": "CONDITIONAL", "rounds_completed": 2},
        }
    )

    assert payload["provenance"]["externalMapsProvider"] == "google_places"
    assert payload["provenance"]["inventoryFallbackUsed"] is False
    assert payload["asset"]["estimatedGdv"] == 3_200_000
    assert payload["asset"]["developmentPotentialScore"] == 0.62
    assert payload["explainability"]["executiveSummary"]
    assert payload["explainability"]["whyThisNetwork"]["bullets"]
    assert "servicing cost delta" in payload["explainability"]["sensitivityNarratives"][0]


def test_service_pipeline_dispatches_to_academy_when_enabled(tmp_path: Path, monkeypatch) -> None:
    bus = LocalJsonJobBus(runtime_root=tmp_path / "academy")
    monkeypatch.setattr(api_service, "JOB_BUS", bus)
    monkeypatch.setenv("REOS_EXECUTION_BACKEND", "academy")
    monkeypatch.setattr(api_service, "_approved_candidate_registry", lambda city_slug, source_run_ref: (str(tmp_path / "approved.json"), 1))
    # Point scenario resolution at a hermetic tmp layout with a manifest, so the
    # pipeline can resolve the city slug without the wiped on-disk data root.
    data_root = tmp_path / "data"
    scenario_dir = data_root / "scenarios" / "region_a_countryc_macro_region"
    write_json_file(
        scenario_dir / "city_manifest.json",
        {
            "city_name": "Region A-CountryC Macro Region",
            "city_slug": "region_a_countryc_macro_region",
            "available_runs": [{"run_ref": "run-approved", "status": "completed"}],
        },
    )
    monkeypatch.setattr(api_service, "SCENARIOS_DIR", data_root / "scenarios")
    monkeypatch.setattr(api_service, "RUN_REPOSITORY", RunRepository(data_root=data_root))
    # The approved-discovery-run anchor is read from run artifacts (absent in the
    # hermetic tmp layout); return the launch anchor so the anchor-match guard
    # passes and we exercise the academy dispatch path itself.
    monkeypatch.setattr(api_service, "resolve_anchor", lambda city_slug, run_ref=None: ({"lat": 1.8, "lon": 20.65958}, {}))

    result = api_service.start_pipeline(
        "region_a_countryc_macro_region",
        mode="anchored_single_site",
        scenario_id="reference_single_site_poc",
        source_run_ref="run-approved",
        anchor_site={"lat": 1.8, "lon": 20.65958, "label": "Test"},
        search_radius_km=50,
    )

    assert result["queued"] is True
    job = bus.get(result["jobId"])
    assert job is not None
    assert job.job_type == "pipeline"
    assert job.payload["mode"] == "anchored_single_site"


def test_service_pipeline_local_serializes_negative_anchor_site_as_single_argument(tmp_path: Path, monkeypatch) -> None:
    captured: dict[str, object] = {}

    monkeypatch.setattr(api_service, "_shared_env", lambda testing_mode=False: {})
    monkeypatch.setattr(api_service, "time", type("T", (), {"sleep": staticmethod(lambda _seconds: None)})())
    monkeypatch.setattr(
        api_service,
        "get_scenario_definition",
        lambda scenario_id=None: type(
            "Scenario",
            (),
            {
                "scenario_id": scenario_id or "reference_single_site_poc",
                "city_name": "Sevilla, Spain",
                "default_anchor_site": {"lat": -1.0815201, "lon": 84.4863786},
                "default_search_radius_km": 60.0,
                "default_anchor_label": "Test anchor",
            },
        )(),
    )
    monkeypatch.setattr(api_service, "resolve_site_operating_profile", lambda scenario_id, anchor_site=None: {})
    monkeypatch.setattr(api_service, "_approved_candidate_registry", lambda city_slug, source_run_ref: (str(tmp_path / "approved.json"), 0))

    class FakeProcess:
        returncode: int | None = None

        def poll(self) -> None:
            self.returncode = None

    def fake_spawn_process(args, *, env, log_path, detached=True):
        captured["args"] = list(args)
        captured["env"] = dict(env)
        captured["log_path"] = str(log_path)
        captured["detached"] = detached
        return FakeProcess()

    monkeypatch.setattr(api_service, "_spawn_process", fake_spawn_process)

    result = api_service._start_pipeline_local(
        "region_a_countryc_macro_region",
        mode="anchored_single_site",
        scenario_id="reference_single_site_poc",
        anchor_site={"lat": -1.0815201, "lon": 84.4863786},
        anchor_label="Test anchor",
        search_radius_km=60,
        provider_overrides={"discoveryPlan": {"targets": []}},
    )

    assert result["started"] is True
    assert any(arg.startswith("--anchor-site=") for arg in captured["args"])
    assert "--anchor-site" not in captured["args"]
    assert any(arg == "--anchor-site=-1.0815201,84.4863786" for arg in captured["args"])
