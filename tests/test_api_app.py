from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from src.api import app as api_app_module


client = TestClient(api_app_module.app)


def test_dashboard_endpoint_returns_backend_bundle(monkeypatch) -> None:
    monkeypatch.setattr(
        api_app_module,
        "get_dashboard_raw",
        lambda city_slug, runRef=None: {
            "city_slug": city_slug,
            "run_ref": runRef or "run-1",
            "master_plan": {"status": "ok"},
        },
    )

    response = client.get("/api/v1/dashboard", params={"runRef": "run-123"})

    assert response.status_code == 200
    assert response.json()["city_slug"] == api_app_module.CITY_SLUG
    assert response.json()["run_ref"] == "run-123"


def test_dashboard_endpoint_returns_empty_state_without_run(monkeypatch) -> None:
    def fake_dashboard(_city_slug: str, _runRef: str | None = None) -> dict[str, object]:
        raise FileNotFoundError("No run reference available")

    monkeypatch.setattr(api_app_module, "get_dashboard_raw", fake_dashboard)

    response = client.get("/api/v1/dashboard")

    assert response.status_code == 200
    assert response.json()["status"] == "empty"
    assert response.json()["run_ref"] is None


def test_runs_and_pipeline_status_endpoints_proxy_service_payloads(monkeypatch) -> None:
    monkeypatch.setattr(api_app_module, "list_runs", lambda city_slug: {"runs": [{"runRef": "run-1"}], "latestRunRef": "run-1"})
    monkeypatch.setattr(api_app_module, "get_pipeline_status", lambda city_slug: {"state": "running", "stage": "ALNS Optimisation", "progress": 55})

    runs_response = client.get("/api/v1/runs")
    status_response = client.get("/api/v1/pipeline/status")

    assert runs_response.status_code == 200
    assert runs_response.json()["latestRunRef"] == "run-1"
    assert status_response.status_code == 200
    assert status_response.json()["stage"] == "ALNS Optimisation"


def test_scenarios_endpoint_returns_catalog(monkeypatch) -> None:
    monkeypatch.setattr(
        api_app_module,
        "get_scenario_catalog",
        lambda: {"defaultScenarioId": "reference_single_site_poc", "scenarios": [{"scenarioId": "reference_single_site_poc"}]},
    )

    response = client.get("/api/v1/scenarios")

    assert response.status_code == 200
    assert response.json()["defaultScenarioId"] == "reference_single_site_poc"


def test_presets_endpoint_returns_catalog(monkeypatch) -> None:
    monkeypatch.setattr(
        api_app_module,
        "get_scenario_catalog",
        lambda: {"defaultScenarioId": "reference_single_site_poc", "scenarios": [{"scenarioId": "reference_single_site_poc"}]},
    )

    response = client.get("/api/v1/presets")

    assert response.status_code == 200
    assert response.json()["scenarios"][0]["scenarioId"] == "reference_single_site_poc"


def test_pipeline_endpoint_defaults_anchor_site_for_anchored_runs(monkeypatch) -> None:
    captured: dict[str, object] = {}

    def fake_start_pipeline(
        city_slug: str,
        *,
        mode: str,
        scenario_id: str | None,
        source_run_ref: str | None,
        anchor_site: dict[str, float] | None,
        anchor_label: str | None,
        search_radius_km: float | None,
        provider_overrides: dict[str, object] | None,
    ):
        captured.update(
            {
                "city_slug": city_slug,
                "mode": mode,
                "scenario_id": scenario_id,
                "source_run_ref": source_run_ref,
                "anchor_site": anchor_site,
                "anchor_label": anchor_label,
                "search_radius_km": search_radius_km,
                "provider_overrides": provider_overrides,
            }
        )
        return {"started": True}

    monkeypatch.setattr(api_app_module, "start_pipeline", fake_start_pipeline)

    response = client.post("/api/v1/pipeline", json={"mode": "anchored_single_site"})

    assert response.status_code == 200
    assert captured["city_slug"] == api_app_module.CITY_SLUG
    assert captured["mode"] == "anchored_single_site"
    assert captured["anchor_site"] == api_app_module.DEFAULT_ANCHOR_SITE


def test_pipeline_endpoint_accepts_explicit_anchor_and_source_run_ref(monkeypatch) -> None:
    captured: dict[str, object] = {}

    def fake_start_pipeline(
        city_slug: str,
        *,
        mode: str,
        scenario_id: str | None,
        source_run_ref: str | None,
        anchor_site: dict[str, float] | None,
        anchor_label: str | None,
        search_radius_km: float | None,
        provider_overrides: dict[str, object] | None,
    ):
        captured.update(
            {
                "city_slug": city_slug,
                "mode": mode,
                "scenario_id": scenario_id,
                "source_run_ref": source_run_ref,
                "anchor_site": anchor_site,
                "anchor_label": anchor_label,
                "search_radius_km": search_radius_km,
                "provider_overrides": provider_overrides,
            }
        )
        return {"started": True, "message": "ok"}

    monkeypatch.setattr(api_app_module, "start_pipeline", fake_start_pipeline)

    response = client.post(
        "/api/v1/pipeline",
        json={
            "mode": "anchored_single_site",
            "scenarioId": "reference_single_site_poc",
            "sourceRunRef": "run-source",
            "searchRadiusKm": 75,
            "providerOverrides": {"mapsProvider": "google_places"},
            "anchorSite": {"lat": 1.95, "lon": 20.98957, "label": "Test site"},
        },
    )

    assert response.status_code == 200
    assert captured["source_run_ref"] == "run-source"
    assert captured["scenario_id"] == "reference_single_site_poc"
    assert captured["anchor_site"] == {"lat": 1.95, "lon": 20.98957, "label": "Test site"}
    assert captured["anchor_label"] == "Test site"
    assert captured["search_radius_km"] == 75
    assert captured["provider_overrides"] == {"mapsProvider": "google_places"}


def test_provider_health_endpoint_returns_service_payload(monkeypatch) -> None:
    monkeypatch.setattr(
        api_app_module,
        "get_provider_health_payload",
        lambda: {"providers": [{"provider": "Google Places", "status": "ready"}], "generatedAt": "2026-04-28T00:00:00Z"},
    )

    response = client.get("/api/v1/providers/health")

    assert response.status_code == 200
    assert response.json()["providers"][0]["provider"] == "Google Places"


def test_site_preview_endpoint_builds_preview_from_contract(monkeypatch) -> None:
    monkeypatch.setattr(
        api_app_module,
        "get_provider_health_payload",
        lambda: {"providers": [{"provider": "Google Places", "status": "ready"}]},
    )
    monkeypatch.setattr(
        api_app_module,
        "build_site_preview_response",
        lambda *, scenario_id, site, search_radius_km, provider_health, enable_rag=True: {
            "site": {"label": site["label"], "lat": site["lat"], "lon": site["lon"], "searchRadiusKm": search_radius_km},
            "coverage": {"supportTier": "degraded_supported"},
            "discoveryPlan": {"source": "deterministic_fallback", "targets": []},
            "providers": provider_health,
            "scenarioId": scenario_id,
        },
    )

    response = client.post(
        "/api/v1/site/preview",
        json={
            "scenarioId": "reference_single_site_poc",
            "site": {
                "label": "Mill Europa",
                "lat": 44.0,
                "lon": 3.3,
                "source_type": "google_maps_link",
                "source_value": "https://maps.google.com/?q=44.0,3.3",
            },
            "searchRadiusKm": 60,
        },
    )

    assert response.status_code == 200
    assert response.json()["site"]["label"] == "Mill Europa"
    assert response.json()["coverage"]["supportTier"] == "degraded_supported"


def test_site_runs_endpoint_uses_anchored_contract_and_preview(monkeypatch) -> None:
    captured: dict[str, object] = {}

    monkeypatch.setattr(
        api_app_module,
        "get_provider_health_payload",
        lambda: {"providers": [{"provider": "Google Places", "status": "ready"}]},
    )
    monkeypatch.setattr(
        api_app_module,
        "build_site_preview_response",
        lambda *, scenario_id, site, search_radius_km, provider_health, enable_rag=True: {
            "coverage": {
                "supportTier": "degraded_supported",
                "degradationCodes": ["GEO_UNSUPPORTED_COMMERCIAL"],
            },
            "discoveryPlan": {
                "source": "deterministic_fallback",
                "targets": [{"target_id": "nitrogen", "asset_role": "brownfield"}],
            },
        },
    )

    def fake_run_maps_sweep_for_site(
        city_slug: str,
        *,
        scenario_id: str | None,
        search_radius_km: float | None,
        site: dict[str, object],
        provider_overrides: dict[str, object] | None,
        testing_mode: bool = False,
    ) -> dict[str, object]:
        captured.update(
            {
                "city_slug": city_slug,
                "scenario_id": scenario_id,
                "site": site,
                "search_radius_km": search_radius_km,
                "provider_overrides": provider_overrides,
                "testing_mode": testing_mode,
            }
        )
        return {"started": True, "mode": "discovery_preflight", "runRef": "run-gem-preflight"}

    monkeypatch.setattr(api_app_module, "run_maps_sweep_for_site", fake_run_maps_sweep_for_site)

    response = client.post(
        "/api/v1/site/runs",
        json={
            "mode": "anchored_single_site",
            "scenarioId": "reference_single_site_poc",
            "site": {
                "label": "Arbitrary European Site",
                "lat": 44.0,
                "lon": 3.3,
                "source_type": "manual_coordinates",
                "source_value": "44.0,3.3",
            },
            "searchRadiusKm": 50,
            "providers": {"maps": True, "web": True, "rag": True, "llm": False},
            "options": {"runLandIntel": True, "runAsset": True, "runTribunal": False, "runMonteCarlo": True},
        },
    )

    assert response.status_code == 200
    assert response.json()["mode"] == "discovery_preflight"
    assert captured["site"]["label"] == "Arbitrary European Site"
    assert captured["site"]["lat"] == 44.0
    assert captured["site"]["lon"] == 3.3
    assert captured["search_radius_km"] == 50
    overrides = captured["provider_overrides"]
    assert isinstance(overrides, dict)
    assert overrides["providers"]["llm"] is False
    assert overrides["coverageAssessment"]["supportTier"] == "degraded_supported"
    assert overrides["discoveryPlan"]["source"] == "deterministic_fallback"
    assert captured["testing_mode"] is False


def test_site_runs_uses_source_run_ref_for_approved_candidate_pipeline(monkeypatch) -> None:
    captured: dict[str, object] = {}
    monkeypatch.setattr(
        api_app_module,
        "get_provider_health_payload",
        lambda: {"providers": []},
    )
    monkeypatch.setattr(
        api_app_module,
        "build_site_preview_response",
        lambda *, scenario_id, site, search_radius_km, provider_health, enable_rag=True: {
            "coverage": {"supportTier": "supported"},
            "discoveryPlan": {"source": "llm_coordinate_scout", "targets": []},
        },
    )

    def fake_start_pipeline(
        city_slug: str,
        *,
        mode: str,
        scenario_id: str | None,
        source_run_ref: str | None,
        anchor_site: dict[str, float] | None,
        anchor_label: str | None,
        search_radius_km: float | None,
        provider_overrides: dict[str, object] | None,
    ) -> dict[str, object]:
        captured.update(
            {
                "city_slug": city_slug,
                "mode": mode,
                "scenario_id": scenario_id,
                "source_run_ref": source_run_ref,
                "anchor_site": anchor_site,
                "anchor_label": anchor_label,
                "search_radius_km": search_radius_km,
                "provider_overrides": provider_overrides,
            }
        )
        return {"started": True, "mode": mode}

    monkeypatch.setattr(api_app_module, "start_pipeline", fake_start_pipeline)

    response = client.post(
        "/api/v1/site/runs",
        json={
            "mode": "anchored_single_site",
            "scenarioId": "reference_single_site_poc",
            "sourceRunRef": "run-approved",
            "site": {
                "label": "Approved Site",
                "lat": 44.0,
                "lon": 3.3,
                "source_type": "manual_coordinates",
                "source_value": "44.0,3.3",
            },
            "searchRadiusKm": 50,
            "providers": {"maps": True, "web": True, "rag": True, "llm": False},
            "options": {"runLandIntel": True, "runAsset": True, "runTribunal": False, "runMonteCarlo": True},
        },
    )

    assert response.status_code == 200
    assert captured["mode"] == "anchored_single_site"
    assert captured["source_run_ref"] == "run-approved"
    assert captured["anchor_site"] == {"lat": 44.0, "lon": 3.3, "label": "Approved Site"}


def test_agentic_endpoint_forwards_requested_run_ref(monkeypatch) -> None:
    monkeypatch.setattr(
        api_app_module,
        "start_agentic",
        lambda *, city_slug, run_ref=None, testing_mode=False: {
            "started": True,
            "runRef": run_ref,
            "citySlug": city_slug,
            "testingMode": testing_mode,
        },
    )

    response = client.post("/api/v1/agentic", json={"runRef": "run-tribunal", "testingMode": True})

    assert response.status_code == 200
    assert response.json()["runRef"] == "run-tribunal"
    assert response.json()["citySlug"] == api_app_module.CITY_SLUG
    assert response.json()["testingMode"] is True


def test_land_intel_endpoints_proxy_registry_reads_and_execution(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setattr(
        api_app_module,
        "resolve_run_paths",
        lambda city_slug, runRef=None: {
            "runRef": runRef or "run-gem",
            "mapsCandidateRegistry": tmp_path / "maps_candidate_registry.json",
        },
    )
    monkeypatch.setattr(
        api_app_module,
        "read_artifact",
        lambda path: {"status": "completed", "candidates": [{"candidate_id": "cand-1"}]},
    )
    monkeypatch.setattr(
        api_app_module,
        "run_maps_sweep",
        lambda city_slug, run_ref=None, testing_mode=False: {
            "started": True,
            "generated": True,
            "runRef": run_ref or "run-gem",
            "testingMode": testing_mode,
        },
    )
    monkeypatch.setattr(
        api_app_module,
        "update_candidate_reviews",
        lambda city_slug, run_ref, updates: {"started": False, "updated": True, "count": len(updates), "runRef": run_ref},
    )

    get_response = client.get("/api/v1/land-intel", params={"runRef": "run-gem"})
    post_sweep_response = client.post("/api/v1/land-intel", json={"action": "maps_sweep", "runRef": "run-gem"})
    post_review_response = client.post(
        "/api/v1/land-intel",
        json={
            "action": "update_reviews",
            "runRef": "run-gem",
            "updates": [{"candidateId": "cand-1", "approvalState": "approved"}],
        },
    )

    assert get_response.status_code == 200
    assert get_response.json()["generated"] is True
    assert post_sweep_response.status_code == 200
    assert post_sweep_response.json()["started"] is True
    assert post_sweep_response.json()["testingMode"] is False
    assert post_review_response.status_code == 200
    assert post_review_response.json()["count"] == 1


def test_run_trace_and_logs_endpoints_proxy_service_payloads(monkeypatch) -> None:
    monkeypatch.setattr(
        api_app_module,
        "get_run_summary",
        lambda city_slug, run_ref: {"runRef": run_ref, "status": "completed"},
    )
    monkeypatch.setattr(
        api_app_module,
        "get_run_trace",
        lambda city_slug, run_ref: {"runRef": run_ref, "stages": [{"stageId": "projection", "status": "completed"}]},
    )
    monkeypatch.setattr(
        api_app_module,
        "get_logs",
        lambda log_type, lines, run_ref=None, city_slug=None: {"type": log_type, "runRef": run_ref, "lines": "tail"},
    )

    summary_response = client.get("/api/v1/runs/run-123")
    trace_response = client.get("/api/v1/runs/run-123/trace")
    logs_response = client.get("/api/v1/runs/run-123/logs", params={"type": "pipeline", "lines": 20})

    assert summary_response.status_code == 200
    assert summary_response.json()["runRef"] == "run-123"
    assert trace_response.status_code == 200
    assert trace_response.json()["stages"][0]["stageId"] == "projection"
    assert logs_response.status_code == 200
    assert logs_response.json()["runRef"] == "run-123"


def test_site_run_dashboard_artifacts_trace_logs_and_what_if_endpoints(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setattr(
        api_app_module,
        "get_dashboard_raw",
        lambda city_slug, runRef=None: {"run_ref": runRef or "run-1", "master_plan": {}, "runTrace": {"state": "completed"}},
    )
    monkeypatch.setattr(
        api_app_module,
        "build_site_dashboard_response",
        lambda bundle: {
            "runRef": bundle["run_ref"],
            "coverage": {"supportTier": "physical_only"},
            "tribunal": {"recommendation": "CONDITIONAL"},
        },
    )
    monkeypatch.setattr(
        api_app_module,
        "simulate_site_what_if",
        lambda dashboard, payload: {
            "kpis": {"npvEur": 1_000_000, "irrPct": 18.0, "paybackYears": 4.2, "electricityPriceEurMwh": 120.0, "carbonPriceEurTon": 90.0},
            "riskSpread": {"npvDeltaEur": 250_000, "irrDeltaPct": 1.2},
            "verdictDelta": {"previous": dashboard["tribunal"]["recommendation"], "current": "PROCEED"},
        },
    )
    monkeypatch.setattr(
        api_app_module,
        "resolve_run_paths",
        lambda city_slug, run_ref=None: {"runRef": run_ref or "run-1", "masterPlan": tmp_path / "plan.json"},
    )
    monkeypatch.setattr(
        api_app_module,
        "serialize_paths",
        lambda paths: {"masterPlan": str(paths["masterPlan"])},
    )
    monkeypatch.setattr(
        api_app_module,
        "get_run_summary",
        lambda city_slug, run_ref: {"runRef": run_ref, "status": "completed", "anchorLabel": "Test site"},
    )
    monkeypatch.setattr(
        api_app_module,
        "get_run_trace",
        lambda city_slug, run_ref: {"runRef": run_ref, "stages": [{"stageId": "business_case", "status": "completed"}]},
    )
    monkeypatch.setattr(
        api_app_module,
        "get_logs",
        lambda log_type, lines, run_ref=None, city_slug=None: {"type": log_type, "runRef": run_ref, "lines": "site logs"},
    )
    # The /artifacts route reads the run catalog from the on-disk scenario
    # manifest (absent in a hermetic run); stub it so the route exercises the
    # serialize_paths surface the test actually asserts.
    monkeypatch.setattr(
        api_app_module.RUN_REPOSITORY,
        "artifact_catalog",
        lambda city_slug, run_ref: {"artifacts": []},
    )

    summary_response = client.get("/api/v1/site/runs/run-abc")
    dashboard_response = client.get("/api/v1/site/runs/run-abc/dashboard")
    trace_response = client.get("/api/v1/site/runs/run-abc/trace")
    logs_response = client.get("/api/v1/site/runs/run-abc/logs", params={"type": "landintel", "lines": 40})
    artifacts_response = client.get("/api/v1/site/runs/run-abc/artifacts")
    what_if_response = client.post(
        "/api/v1/site/runs/run-abc/what-if",
        json={"servicing_cost_delta_eur_sqm": 5, "prompt": "What if servicing cost goes up by 5 EUR?"},
    )

    assert summary_response.status_code == 200
    assert summary_response.json()["anchorLabel"] == "Test site"
    assert dashboard_response.status_code == 200
    assert dashboard_response.json()["coverage"]["supportTier"] == "physical_only"
    assert trace_response.status_code == 200
    assert trace_response.json()["stages"][0]["stageId"] == "business_case"
    assert logs_response.status_code == 200
    assert logs_response.json()["type"] == "landintel"
    assert artifacts_response.status_code == 200
    assert "masterPlan" in artifacts_response.json()["artifacts"]
    assert what_if_response.status_code == 200
    assert what_if_response.json()["verdictDelta"]["current"] == "PROCEED"
