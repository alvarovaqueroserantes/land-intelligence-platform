from __future__ import annotations

from pathlib import Path

import networkx as nx
import osmnx as ox
import pytest

from src.agentic_layer.graph.agents.pre_flight import maybe_enrich_missing_context, pre_run_data_audit, scenario_config_planner
from src.agentic_layer.graph.agents.supervisor import supervisor_route
from src.agentic_layer.graph.callbacks import ObservableAgentCallbackHandler
from src.agentic_layer.claude_provider import build_provider_status_payload, build_utility_model, ensure_ollama_available
import src.agentic_layer.claude_provider as claude_provider
from src.agentic_layer.land_heuristics import infer_land_plan
from src.agentic_layer.graph.tools.pipeline_runner import PipelineRunner
from src.agentic_layer.graph.workflow import load_workflow, run_agentic_workflow
from src.config.runtime import build_run_context
from src.config.settings import config, write_json_file


def _patch_client_paths(monkeypatch: pytest.MonkeyPatch, root: Path) -> None:
    monkeypatch.setattr(config.Paths, "BASE_DIR", root)
    monkeypatch.setattr(config.Paths, "CACHE_DIR", root / "cache")
    monkeypatch.setattr(config.Paths, "SCENARIOS_DIR", root / "data" / "scenarios")
    monkeypatch.setattr(config.Paths, "DATA_CLIENT_INPUTS", root / "data" / "00_client_inputs")
    monkeypatch.setattr(config.Paths, "CLIENT_ASSET_INPUTS", root / "data" / "00_client_inputs" / "assets")
    monkeypatch.setattr(config.Paths, "CLIENT_INFRA", root / "data" / "00_client_inputs" / "infrastructure_catalysts")
    monkeypatch.setattr(config.Paths, "CLIENT_VALUATION", root / "data" / "00_client_inputs" / "land_valuation")
    monkeypatch.setattr(config.Paths, "CLIENT_SPATIAL_METHODS", root / "data" / "00_client_inputs" / "spatial_methods")


def _create_minimum_client_inputs(root: Path) -> None:
    assets = root / "data" / "00_client_inputs" / "assets"
    infra = root / "data" / "00_client_inputs" / "infrastructure_catalysts"
    valuation = root / "data" / "00_client_inputs" / "land_valuation"
    spatial_methods = root / "data" / "00_client_inputs" / "spatial_methods"
    for path in (assets, infra, valuation, spatial_methods, root / "cache" / "faiss_index"):
        path.mkdir(parents=True, exist_ok=True)

    (assets / "0c. UML-Jan-2026.csv").write_text("Latitude,Longitude,Capacity,Name\n1.5,20.89279,100,Site A\n", encoding="utf-8")
    (assets / "static_reference_sources.kml").write_text("<kml></kml>", encoding="utf-8")
    (valuation / "0b. Upgrading BC001 rev4 Businesscase CountryC_JBu_JT_Financial_inputs.csv").write_text(
        "Electricity price,175\nCO2 price,85\nHeat sales price,35\nTax corparation,17\nManual gas price,5\n",
        encoding="utf-8",
    )
    (valuation / "0e. Fuel framework_CI-score_Calc.csv").write_text("CI score,-75.65\n", encoding="utf-8")
    (valuation / "market_deck.pptx").write_text("pptx", encoding="utf-8")
    (infra / "Asia-Gas-Tracker-2023-07.xlsx").write_text("xlsx", encoding="utf-8")
    (spatial_methods / "site_selection_methods.pdf").write_text("pdf", encoding="utf-8")
    (root / "cache" / "faiss_index" / "index.faiss").write_text("faiss", encoding="utf-8")


def _create_attachable_run(root: Path, city: str, run_ref: str) -> Path:
    context = build_run_context(city_name=city, storage_mode="versioned", run_id=run_ref)
    context.create_dirs()
    write_json_file(context.processed_dir / "topological_insights.json", {"recommended_anchor_node_id": "123", "accelerator": {"topology_selection_mode": "persistent_h1"}})
    (context.processed_dir / "node_financial_scores.pt").write_text("tensor", encoding="utf-8")
    write_json_file(
        context.processed_dir / "site_selection_master_plan.json",
        {
            "baseline_fitness": 10.0,
            "optimal_fitness": 20.0,
            "financial_projection": {
                "projected_capex_eur": 100.0,
                "projected_pipeline_capex_eur": 0.0,
            },
            "business_case_context": {"pipeline_routing": {}},
        },
    )
    write_json_file(
        context.processed_dir / "business_case_projection.json",
        {
            "summary": {
                "projected_ci_score_gco2e_mj": -10.0,
                "marketability_band": "low_carbon",
                "development_potential_score": 0.4,
                "predicted_gdv_local": 1000.0,
            },
            "site_development_projection": {"facility_predictions": []},
        },
    )
    write_json_file(
        context.processed_dir / "sensitivity_pareto.json",
        {"post_tax_roi_P10": 10.0, "post_tax_roi_P90": 20.0},
    )
    write_json_file(context.interim_dir / "asset_input_registry.json", {"canonical_catalog": [{"asset_slug": "primary_reference"}]})
    write_json_file(context.interim_dir / "business_context_registry.json", {"pricing_context": {"co2_price_eur_ton": 85.0}})
    graph = nx.MultiDiGraph()
    graph.graph["crs"] = "EPSG:32648"
    graph.graph["distance_semantics"] = "energy_friction"
    graph.add_node("123", x=1.0, y=1.0)
    ox.save_graphml(graph, filepath=context.interim_dir / "metric_topology.graphml")
    context.pipeline_log_path.parent.mkdir(parents=True, exist_ok=True)
    context.pipeline_log_path.write_text("pipeline log", encoding="utf-8")
    write_json_file(context.run_manifest_path, {"run_ref": run_ref, "status": "completed"})
    return context.run_dir


def test_pre_run_data_audit_detects_complete_dataset(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _patch_client_paths(monkeypatch, tmp_path)
    _create_minimum_client_inputs(tmp_path)

    payload = pre_run_data_audit({"user_prompt": "Evaluate Region A."})

    assert payload["missing_data_flags"]["blocking"] is False
    assert payload["audits"]["preflight"]["status"] == "ready"


def test_scenario_config_planner_maps_prompt_to_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("CLAUDE_API_KEY", raising=False)

    payload = scenario_config_planner(
        {
            "user_prompt": "Evalua Region A en modo ultra-seguro y sensible a volatilidad ETS.",
            "scenario_city": "Region A-CountryC Regional Link",
            "requested_run_ref": None,
            "missing_data_flags": {"blocking": False},
        }
    )

    assert payload["pipeline_request"]["env_overrides"]["REOS_ALNS_RAR_ALPHA"] == "1.5"
    assert "REOS_MONTE_CARLO_SIMULATIONS" in payload["pipeline_request"]["env_overrides"]


def test_scout_land_plan_falls_back_without_rag(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("REOS_ENABLE_RAG", "0")

    plan = infer_land_plan(
        anchor_site={"lat": 44.0, "lon": 3.3},
        radius_km=50.0,
        locality_label="Arbitrary European Site",
        enable_rag=True,
    )

    assert plan["source"] == "deterministic_fallback"
    assert plan["anchor_site"] == {"lat": 44.0, "lon": 3.3}
    # The deterministic fallback emits one target per active land asset class
    # (corpus-driven), not the legacy 2-target land plan.
    assert {target["optimizer_category"] for target in plan["targets"]} == {
        "industrial_land",
        "residential_land",
        "commercial_land",
        "agricultural_land",
        "mixed_development_land",
        "transit_oriented_land",
    }


def test_scout_land_plan_prioritizes_countrya_sectors(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("REOS_ENABLE_RAG", "0")

    plan = infer_land_plan(
        anchor_site={"lat": 2.1947538, "lon": 102.9118007},
        radius_km=50.0,
        locality_label="CountryA Anchor",
        enable_rag=True,
    )

    queries = [query.lower() for target in plan["targets"] for query in target["maps_queries"]]
    assert plan["location_context"]["country"] == "CountryA"
    # CountryA prioritises industrial land as its top land-opportunity sector.
    assert "industrial land" in plan["sector_priorities"]
    # Higher-priority sector queries (industrial) precede lower-priority ones (residential).
    assert queries.index("industrial land for sale") < queries.index("residential land for sale")
    assert "logistics land for sale" in queries


def test_zero_cost_provider_status_and_model_avoid_cloud_keys(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("REOS_TESTING_MODE", "1")
    monkeypatch.delenv("CLAUDE_API_KEY", raising=False)
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("OPEN_AI_API_KEY", raising=False)
    monkeypatch.setattr(
        claude_provider,
        "ensure_ollama_available",
        lambda: {
            "status": "ok",
            "provider": "ollama",
            "model": "llama3.1:latest",
            "models": ["llama3.1:latest"],
            "started": False,
            "message": "Ollama is reachable.",
        },
    )

    status = build_provider_status_payload()
    model = build_utility_model()

    assert status["activeProvider"] == "ollama"
    assert status["ollamaModel"] == "llama3.1:latest"
    assert status["claudeConfigured"] is False
    assert status["openaiConfigured"] is False
    assert model.primary is None
    assert model.fallback is not None


def test_ollama_autostart_selects_downloaded_model(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    calls = {"tags": 0, "popen": 0}

    def fake_tags(timeout: float = 1.5) -> list[str]:
        del timeout
        calls["tags"] += 1
        return [] if calls["tags"] == 1 else ["mistral:latest", "llama3.1:latest"]

    class FakeProcess:
        @staticmethod
        def poll() -> None:
            return None

    def fake_popen(*args, **kwargs):
        del args, kwargs
        calls["popen"] += 1
        return FakeProcess()

    monkeypatch.setattr(claude_provider, "_OLLAMA_PROCESS", None)
    monkeypatch.setattr(claude_provider, "_ollama_tags", fake_tags)
    monkeypatch.setattr(claude_provider.shutil, "which", lambda name: "/usr/local/bin/ollama" if name == "ollama" else None)
    monkeypatch.setattr(claude_provider.subprocess, "Popen", fake_popen)
    monkeypatch.setattr(claude_provider.time, "sleep", lambda _seconds: None)
    monkeypatch.setenv("REOS_OLLAMA_MODEL", "llama3.1")
    monkeypatch.setenv("REOS_OLLAMA_LOG_PATH", str(tmp_path / "ollama.log"))

    status = ensure_ollama_available()

    assert calls["popen"] == 1
    assert status["provider"] == "ollama"
    assert status["model"] == "llama3.1:latest"


def test_observable_callback_tolerates_none_payloads() -> None:
    handler = ObservableAgentCallbackHandler()

    handler.on_chain_start(None, None)


def test_supervisor_route_rejects_invalid_target() -> None:
    assert supervisor_route({"supervisor_next": "next"}) == "FINISH"
    assert supervisor_route({"supervisor_next": "pipeline_execution"}) == "pipeline_execution"


def test_maybe_enrich_missing_context_blocks_without_web(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("CLAUDE_API_KEY", raising=False)
    payload = maybe_enrich_missing_context(
        {
            "scenario_country": "CountryF",
            "allow_web_enrichment": False,
            "missing_data_flags": {"blocking": False},
            "pipeline_request": {"env_overrides": {}},
        }
    )

    assert payload["missing_data_flags"]["blocking"] is True
    assert payload["missing_data_flags"]["needs_financial_enrichment"] is True


def test_pipeline_runner_attaches_existing_run(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _patch_client_paths(monkeypatch, tmp_path)
    _create_minimum_client_inputs(tmp_path)
    _create_attachable_run(tmp_path, "Region A-CountryC Regional Link", "run-attach")

    runner = PipelineRunner(project_root=tmp_path)
    result = runner.run({"city": "Region A-CountryC Regional Link", "storage_mode": "versioned", "cache_policy": "reuse"}, requested_run_ref="run-attach")

    assert result.status == "attached"
    assert result.attached is True
    assert Path(result.artifact_paths["site_selection_master_plan_json"]).exists()


def test_load_workflow_compiles() -> None:
    workflow = load_workflow()
    assert workflow is not None


def test_run_agentic_workflow_attach_writes_agentic_outputs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _patch_client_paths(monkeypatch, tmp_path)
    _create_minimum_client_inputs(tmp_path)
    run_dir = _create_attachable_run(tmp_path, "Region A-CountryC Regional Link", "run-attach")

    result = run_agentic_workflow(
        "Evaluate Region A-CountryC and summarize the investment case.",
        city="Region A-CountryC Regional Link",
        run_ref="run-attach",
        allow_web_enrichment=False,
    )

    assert result["pipeline_status"] == "attached"
    assert Path(result["final_memo_path"]).exists()
    assert (run_dir / "04_agentic" / "pipeline_execution.json").exists()
    assert (run_dir / "04_agentic" / "audits" / "optimization_quality_review.json").exists()
