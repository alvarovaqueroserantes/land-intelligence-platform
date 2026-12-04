from __future__ import annotations

import json
from pathlib import Path

import geopandas as gpd
import networkx as nx
import numpy as np
import osmnx as ox
import pandas as pd
import pytest
import torch

from src.agentic_layer.land_intel_agent import LandIntelAgent, QualifiedDiscoveryCandidate
from src.agentic_layer.maps_provider import BraveSearchProvider, BrightDataMapsProvider, ProviderAvailability
from src.config.runtime import build_run_context
from src.config.settings import config
from src.heuristics.site_selector import ALNSSiteSelector
from src.neural_graphs.dataset_builder import GraphDatasetBuilder
from src.spatial_metric.distance_bundle import load_distance_bundle, write_distance_bundle
from src.spatial_metric.tensor_projector import SpatialTensorProjector
from src.spatial_metric.poi_registry import (
    PoiRegistryBuilder,
    build_poi_text_context,
    read_csv_with_fallback,
    read_kml_layers,
)
from src.topology.persistence_analyzer import TopologicalPersistenceAnalyzer
from src.topology.filtration_engine import WitnessTopologyEngine


def test_read_csv_with_fallback_supports_latin1(tmp_path: Path) -> None:
    csv_path = tmp_path / "reference.csv"
    csv_path.write_bytes("Mill Name,Latitude,Longitude\nSe\xf1or Mill,1.0,2.0\n".encode("latin-1"))

    frame, encoding = read_csv_with_fallback(csv_path)

    assert encoding == "cp1252"
    assert frame.iloc[0]["Mill Name"] == "Señor Mill"


def test_read_kml_layers_combines_multiple_layers(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    kml_path = tmp_path / "synthetic.kml"
    kml_path.write_text("<kml></kml>", encoding="utf-8")

    layer_a = gpd.GeoDataFrame({"Name": ["Farm A"]}, geometry=gpd.points_from_xy([103.5], [1.5]), crs="EPSG:4326")
    layer_b = gpd.GeoDataFrame({"Name": ["Port B"]}, geometry=gpd.points_from_xy([20.65958], [1.6]), crs="EPSG:4326")

    monkeypatch.setattr("src.spatial_metric.poi_registry.fiona.listlayers", lambda _path: ["farms", "ports"])

    def fake_read_file(path: Path, driver: str, layer: str):
        assert path == kml_path
        assert driver == "KML"
        return layer_a if layer == "farms" else layer_b

    monkeypatch.setattr("src.spatial_metric.poi_registry.gpd.read_file", fake_read_file)

    combined, layers = read_kml_layers(kml_path)

    assert layers == ["farms", "ports"]
    assert len(combined) == 2
    assert set(combined["__layer_name__"]) == {"farms", "ports"}


def test_build_poi_text_context_uses_layer_metadata_for_reference_points() -> None:
    frame = pd.DataFrame(
        {
            "Name": ["CITYT Anchor"],
            "description": [""],
            "__layer_name__": ["Reference Point"],
        }
    )

    context = build_poi_text_context(frame)

    assert "reference point" in context.iloc[0].lower()


def test_land_intel_spatial_query_filters_inventory_by_radius_and_query(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(config.Paths, "BASE_DIR", tmp_path)

    inventory_path = tmp_path / "reference_inventory.json"
    inventory_path.write_text(
        json.dumps(
            {
                "prime_land_mills": [
                    {
                        "source_id": "uml:far-away",
                        "category": "industrial_land",
                        "name": "Far Palm Mill",
                        "lat": 2.4,
                        "lon": 104.2,
                        "volume_gdv": 720.0,
                        "reference_asset": "industrial reference",
                    }
                ],
                "residential_land_sources": [
                    {
                        "source_id": "residential:example_poultry",
                        "category": "residential_land",
                        "name": "Example Poultry Co Farm",
                        "lat": 1.804,
                        "lon": 20.5,
                        "volume_gdv": 110.0,
                        "reference_asset": "residential reference",
                    }
                ],
                "commercial_land_sources": [],
                "other_waste_sources": [],
            }
        ),
        encoding="utf-8",
    )

    hunter = LandIntelAgent()
    hunter.search_tool = type("SearchTool", (), {"invoke": lambda self, _query: "Example Poultry Co Farm Region A residential_land producer"})()
    monkeypatch.setattr("src.agentic_layer.land_intel_agent.DuckDuckGoSearchClient", None)

    result = hunter.spatial_query(
        latitude=10.16001,
        longitude=20.55711,
        radius_km=10.0,
        query="residential subdivision",
        inventory_path=inventory_path,
    )

    assert result["candidate_count"] == 1
    assert result["candidates"][0]["source_id"] == "residential:example_poultry"
    assert result["candidates"][0]["category"] == "residential_land"
    assert result["web_search"]["status"] == "ok"
    assert result["web_search"]["provider"] == "duckduckgo"


def test_brave_provider_uses_official_endpoint_and_parses_results(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("BRAVE_SEARCH_API_KEY", "brave-key")
    monkeypatch.delenv("REOS_BRAVE_SEARCH_BASE_URL", raising=False)

    class FakeResponse:
        status_code = 200
        text = "ok"

        def raise_for_status(self) -> None:
            return None

        @staticmethod
        def json() -> dict[str, object]:
            return {
                "web": {
                    "results": [
                        {
                            "title": "Region A residential subdivision",
                            "url": "https://example.com/residential_land",
                            "description": "Farm listing",
                        }
                    ]
                }
            }

    class FakeClient:
        last_kwargs: dict[str, object] = {}

        def __init__(self, *args, **kwargs) -> None:
            self.args = args
            self.kwargs = kwargs
            FakeClient.last_kwargs = kwargs

        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, tb) -> None:
            return None

        def get(self, url: str, *, headers: dict[str, str], params: dict[str, object]) -> FakeResponse:
            assert url == "https://api.search.brave.com/res/v1/web/search"
            assert headers["X-Subscription-Token"] == "brave-key"
            assert params["q"] == "residential subdivision example_site"
            return FakeResponse()

    monkeypatch.setattr("src.agentic_layer.maps_provider.httpx.Client", FakeClient)

    provider = BraveSearchProvider()
    result = provider.search_web(query="residential subdivision example_site")

    assert result["status"] == "ok"
    assert result["provider"] == "brave_search"
    assert result["results"][0]["url"] == "https://example.com/residential_land"
    assert FakeClient.last_kwargs["verify"] is False


def test_land_intel_web_search_falls_back_to_ddgs_when_brave_unavailable(monkeypatch: pytest.MonkeyPatch) -> None:
    hunter = LandIntelAgent()

    class DegradedBraveProvider:
        provider_name = "brave_search"

        @staticmethod
        def availability() -> ProviderAvailability:
            return ProviderAvailability(
                provider="brave_search",
                configured=False,
                status="degraded",
                message="Brave Search is unavailable because BRAVE_SEARCH_API_KEY is missing.",
            )

        @staticmethod
        def search_web(*, query: str, count: int = 5, country: str = "us", search_lang: str = "en") -> dict[str, object]:
            return {
                "provider": "brave_search",
                "configured": False,
                "status": "degraded",
                "message": "Brave Search is unavailable because BRAVE_SEARCH_API_KEY is missing.",
                "query": query,
                "results": [],
            }

    hunter.web_search_provider = DegradedBraveProvider()
    hunter.search_tool = type("SearchTool", (), {"invoke": lambda self, _query: "fallback snippet"})()
    monkeypatch.setattr("src.agentic_layer.land_intel_agent.DuckDuckGoSearchClient", None)

    result = hunter._search_web_with_fallback("example_site residential_land evidence")

    assert result["provider"] == "duckduckgo"
    assert result["status"] == "ok"
    assert result["primary_provider"] == "brave_search"
    assert result["primary_status"] == "degraded"


def test_land_intel_discover_spatial_pois_normalizes_google_places_and_dedupes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(config.Paths, "BASE_DIR", tmp_path)

    inventory_path = tmp_path / "reference_inventory.json"
    inventory_path.write_text(
        json.dumps(
            {
                "prime_land_mills": [],
                "residential_land_sources": [],
                "commercial_land_sources": [],
                "other_waste_sources": [],
            }
        ),
        encoding="utf-8",
    )

    hunter = LandIntelAgent()
    hunter.search_tool = None

    class ReadyBraveProvider:
        provider_name = "brave_search"

        @staticmethod
        def availability() -> ProviderAvailability:
            return ProviderAvailability(
                provider="brave_search",
                configured=True,
                status="ready",
                message="Brave Search is configured.",
            )

        @staticmethod
        def search_web(*, query: str, count: int = 5, country: str = "us", search_lang: str = "en") -> dict[str, object]:
            return {
                "provider": "brave_search",
                "configured": True,
                "status": "ok",
                "message": "Brave Search completed.",
                "query": query,
                "results": [{"title": "Evidence", "url": "https://example.com", "description": "Snippet"}],
            }
    hunter.web_search_provider = ReadyBraveProvider()

    class ReadyGoogleProvider:
        provider_name = "google_places"

        @staticmethod
        def availability() -> ProviderAvailability:
            return ProviderAvailability(
                provider="google_places",
                configured=True,
                status="ready",
                message="Google Places provider is configured.",
            )

        @staticmethod
        def search_text(*, query: str, bbox: dict[str, float], max_result_count: int = 20) -> dict[str, object]:
            assert bbox["north"] > 1.80
            assert bbox["south"] < 1.81
            assert max_result_count == 20
            if query == "residential subdivision":
                return {
                    "provider": "google_places",
                    "status": "ok",
                    "message": "ok",
                    "candidates": [
                        {
                            "id": "places/residential-1",
                            "displayName": {"text": "Example Poultry Co Farm"},
                            "formattedAddress": "Example Site, Region A",
                            "location": {"latitude": 1.804, "longitude": 20.5},
                            "primaryType": "farm",
                            "types": ["farm"],
                            "googleMapsUri": "https://maps.google.com/?cid=residential-1",
                        },
                        {
                            "id": "places/residential-1",
                            "displayName": {"text": "Example Poultry Co Farm"},
                            "formattedAddress": "Example Site, Region A",
                            "location": {"latitude": 1.804, "longitude": 20.5},
                            "primaryType": "farm",
                            "types": ["farm"],
                            "googleMapsUri": "https://maps.google.com/?cid=residential-1",
                        },
                    ],
                }
            return {
                "provider": "google_places",
                "status": "ok",
                "message": "ok",
                "candidates": [
                    {
                        "id": "places/food-1",
                        "displayName": {"text": "Region A Food Cluster"},
                        "formattedAddress": "Example Town, Region A",
                        "location": {"latitude": 1.81, "longitude": 19.92387},
                        "primaryType": "food_processing_plant",
                        "types": ["food_processing_plant"],
                        "googleMapsUri": "https://maps.google.com/?cid=food-1",
                    }
                ],
            }

    hunter.google_places_provider = ReadyGoogleProvider()

    payload = hunter.discover_spatial_pois(
        latitude=10.16001,
        longitude=20.55711,
        queries=["residential subdivision", "food processing"],
        inventory_path=inventory_path,
    )

    assert payload["status"] == "ok"
    assert payload["radius_km"] == pytest.approx(50.0)
    assert payload["counts"]["total_sites"] == 2
    assert payload["counts"]["by_category"] == {"residential_land": 1, "industrial_land": 1}
    assert payload["target_bbox"]["north"] > 1.80
    assert payload["discovery_plan"]["source"] == "deterministic_fallback"
    assert payload["graph_preflight"]["expected_backend"] == "provider_sweep"
    assert payload["provider_health"]
    assert payload["inventory_fallback_used"] is False
    assert payload["query_summaries"][0]["provider_status"] == "ok"
    assert payload["query_summaries"][0]["web_search_provider"] == "brave_search"
    assert payload["sites"][0]["provider"] == "google_places"
    assert sorted(site["category"] for site in payload["sites"]) == ["industrial_land", "residential_land"]
    residential_site = next(site for site in payload["sites"] if site["category"] == "residential_land")
    assert residential_site["matched_queries"] == ["residential subdivision"]
    assert residential_site["source_id"] == "places/residential-1"
    assert residential_site["asset_role"] == "brownfield"
    food_site = next(site for site in payload["sites"] if site["category"] == "industrial_land")
    assert food_site["primary_type"] == "food_processing_plant"
    assert food_site["asset_role"] == "greenfield"


def test_tensor_projector_materializes_anchor_node_as_sparse_source(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(config.Paths, "BASE_DIR", tmp_path)
    monkeypatch.setattr(config.Paths, "SCENARIOS_DIR", tmp_path / "data" / "scenarios")

    run_context = build_run_context(
        city_name="Anchor Source Test",
        storage_mode="versioned",
        run_id="anchor-source",
        anchor_site=(10.16001, 20.55711),
    )
    projector = SpatialTensorProjector(run_context=run_context)

    graph = nx.MultiDiGraph()
    graph.graph["crs"] = projector.metric_crs
    graph.add_node("1", x=0.0, y=0.0)
    graph.add_node("2", x=10.0, y=0.0)
    graph.add_edge("1", "2", energy_weight=10.0)
    graph.add_edge("2", "1", energy_weight=10.0)

    node_to_idx = {"1": 0, "2": 1}
    sparse_adj = projector._build_sparse_adjacency(graph, node_to_idx)

    monkeypatch.setattr(
        "src.spatial_metric.tensor_projector.Transformer.from_crs",
        lambda *args, **kwargs: type("FakeTransformer", (), {"transform": staticmethod(lambda lon, lat: (0.0, 0.0))})(),
    )
    monkeypatch.setattr("src.spatial_metric.tensor_projector.ox.nearest_nodes", lambda _graph, X, Y: ["1"])

    poi_payload = {
        "parcel_nodes": {},
        "secondary_nodes": {},
        "port_nodes": [],
        "poi_node_ids": [],
    }

    projector._materialize_sparse_bundle(graph, sparse_adj, 2, poi_payload, node_to_idx)
    bundle = load_distance_bundle(projector.output_bundle_path)

    assert bundle.has_source(0) is True
    assert "anchor" in bundle.source_roles[bundle.source_position(0)]


def test_land_intel_discover_spatial_pois_falls_back_to_inventory_when_google_unavailable(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(config.Paths, "BASE_DIR", tmp_path)

    inventory_path = tmp_path / "reference_inventory.json"
    inventory_path.write_text(
        json.dumps(
            {
                "prime_land_mills": [],
                "residential_land_sources": [
                    {
                        "source_id": "residential:example_poultry",
                        "category": "residential_land",
                        "name": "Example Poultry Co Farm",
                        "lat": 1.804,
                        "lon": 20.5,
                        "volume_gdv": 110.0,
                        "reference_asset": "residential reference",
                    }
                ],
                "commercial_land_sources": [],
                "other_waste_sources": [],
            }
        ),
        encoding="utf-8",
    )

    hunter = LandIntelAgent()
    hunter.search_tool = None

    class ReadyBraveProvider:
        provider_name = "brave_search"

        @staticmethod
        def availability() -> ProviderAvailability:
            return ProviderAvailability(
                provider="brave_search",
                configured=True,
                status="ready",
                message="Brave Search is configured.",
            )

        @staticmethod
        def search_web(*, query: str, count: int = 5, country: str = "us", search_lang: str = "en") -> dict[str, object]:
            return {
                "provider": "brave_search",
                "configured": True,
                "status": "ok",
                "message": "Brave Search completed.",
                "query": query,
                "results": [{"title": "Evidence", "url": "https://example.com", "description": "Snippet"}],
            }
    hunter.web_search_provider = ReadyBraveProvider()

    class DegradedGoogleProvider:
        provider_name = "google_places"

        @staticmethod
        def availability() -> ProviderAvailability:
            return ProviderAvailability(
                provider="google_places",
                configured=False,
                status="degraded",
                message="Google Places provider is unavailable because GOOGLE_MAPS_API_KEY is missing.",
            )

    hunter.google_places_provider = DegradedGoogleProvider()

    # Inventory fallback is only reachable when every paid live provider is
    # also degraded. The post-Phase-5b tier prefetch was added to
    # discover_spatial_pois — without disabling BrightData here, the live
    # API key picks up the call (635 records in 7 minutes!) and inventory
    # never wins the cascade. Pin BrightData providers to degraded so this
    # test continues to assert the documented inventory-fallback path.
    class _DegradedBrightDataDataset:
        provider_name = "brightdata_dataset"

        @staticmethod
        def availability() -> ProviderAvailability:
            return ProviderAvailability(
                provider="brightdata_dataset",
                configured=False,
                status="degraded",
                message="BrightData dataset disabled for this test.",
            )

    class _DegradedBrightDataMaps:
        provider_name = "brightdata_google_maps"

        @staticmethod
        def availability() -> ProviderAvailability:
            return ProviderAvailability(
                provider="brightdata_google_maps",
                configured=False,
                status="degraded",
                message="BrightData Maps SERP disabled for this test.",
            )

    hunter.brightdata_dataset_provider = _DegradedBrightDataDataset()
    hunter.brightdata_maps_provider = _DegradedBrightDataMaps()

    # Stub Overpass too — the public mirrors return real OSM POIs near
    # Region A and once those land the inventory path never fires.
    class _DegradedOverpass:
        provider_name = "overpass_osm"

        @staticmethod
        def availability() -> ProviderAvailability:
            return ProviderAvailability(
                provider="overpass_osm",
                configured=False,
                status="degraded",
                message="Overpass disabled for this test.",
            )

        @staticmethod
        def search_osm(*, bbox, query, limit=20):
            return {
                "provider": "overpass_osm",
                "configured": False,
                "status": "degraded",
                "message": "Overpass disabled for this test.",
                "candidates": [],
            }

        @staticmethod
        def is_circuit_breaker_active() -> bool:
            return False

        @staticmethod
        def circuit_breaker_remaining_seconds() -> float:
            return 0.0

    hunter.overpass_provider = _DegradedOverpass()

    payload = hunter.discover_spatial_pois(
        latitude=10.16001,
        longitude=20.55711,
        inventory_path=inventory_path,
    )

    assert payload["status"] == "ok"
    assert payload["radius_km"] == pytest.approx(50.0)
    assert payload["inventory_fallback_used"] is True
    assert payload["provider"]["status"] == "ready"
    assert payload["sites"][0]["provider"] == "reference_inventory"
    assert payload["sites"][0]["source_id"] == "residential:example_poultry"
    assert payload["query_summaries"][0]["fallback_provider"] == "reference_inventory"
    assert any(provider["provider"] == "google_places" and provider["status"] == "degraded" for provider in payload["provider_health"])


def test_land_intel_builds_staged_candidate_registry_with_provider_degradation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(config.Paths, "BASE_DIR", tmp_path)
    monkeypatch.setenv("REOS_LANDINTEL_MAPS_PROVIDER", "brightdata_google_maps")
    monkeypatch.delenv("REOS_BRIGHTDATA_API_KEY", raising=False)
    monkeypatch.delenv("BRIGHTDATA_API_KEY", raising=False)
    monkeypatch.delenv("REOS_BRIGHTDATA_MAPS_ENDPOINT", raising=False)
    monkeypatch.delenv("BRIGHTDATA_MAPS_ENDPOINT", raising=False)

    inventory_path = tmp_path / "reference_inventory.json"
    inventory_path.write_text(
        json.dumps(
            {
                "prime_land_mills": [],
                "residential_land_sources": [
                    {
                        "source_id": "residential:example_poultry",
                        "category": "residential_land",
                        "name": "Example Poultry Co Farm",
                        "lat": 1.804,
                        "lon": 20.5,
                        "volume_gdv": 110.0,
                        "reference_asset": "residential reference",
                    }
                ],
                "commercial_land_sources": [],
                "other_waste_sources": [],
            }
        ),
        encoding="utf-8",
    )

    hunter = LandIntelAgent()
    hunter.search_tool = None

    payload = hunter.build_maps_candidate_registry(
        run_dir=tmp_path / "scenario-run",
        run_ref="run-1",
        anchor_lat=10.16001,
        anchor_lon=20.55711,
        queries=["residential subdivision"],
        subregions=["Example Site"],
        inventory_path=inventory_path,
    )

    assert payload["status"] == "completed"
    assert payload["provider"]["status"] == "ready"
    assert payload["provider"]["provider"] == "overpass_osm"
    assert payload["target_bbox"]["north"] > 1.80
    assert payload["inventory_fallback_used"] is True
    assert payload["counts"]["total_candidates"] >= 1
    assert payload["candidates"][0]["source_type"] == "inventory_grounded"
    assert payload["candidates"][0]["asset_role"] == "brownfield"
    assert payload["provider_health"]


def test_land_intel_auto_strategy_prefers_google_places_and_keeps_inventory_disabled(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(config.Paths, "BASE_DIR", tmp_path)
    monkeypatch.setenv("REOS_LANDINTEL_MAPS_PROVIDER", "auto")

    class ReadyGoogleProvider:
        provider_name = "google_places"

        @staticmethod
        def availability() -> ProviderAvailability:
            return ProviderAvailability(
                provider="google_places",
                configured=True,
                status="ready",
                message="Google Places provider is configured.",
            )

        @staticmethod
        def search_text(*, query: str, bbox: dict[str, float], language_code: str = "en", region_code: str | None = None, max_result_count: int = 20) -> dict[str, object]:
            return {
                "provider": "google_places",
                "configured": True,
                "status": "ok",
                "message": "Google Places search completed.",
                "query": query,
                "candidates": [
                    {
                        "id": "place-1",
                        "displayName": {"text": "External Residential Farm"},
                        "formattedAddress": "Example Site, Region A",
                        "location": {"latitude": 10.5, "longitude": 20.5},
                        "googleMapsUri": "https://maps.google.com/?cid=1",
                        "types": ["farm"],
                        "primaryType": "farm",
                    }
                ],
            }

    class DegradedBrightDataProvider:
        provider_name = "brightdata_google_maps"

        @staticmethod
        def availability() -> ProviderAvailability:
            return ProviderAvailability(
                provider="brightdata_google_maps",
                configured=False,
                status="degraded",
                message="Bright Data unavailable.",
            )

    hunter = LandIntelAgent()
    hunter.google_places_provider = ReadyGoogleProvider()
    hunter.brightdata_maps_provider = DegradedBrightDataProvider()
    hunter.maps_provider = hunter._select_maps_provider()
    hunter.search_tool = None

    payload = hunter.build_maps_candidate_registry(
        run_dir=tmp_path / "scenario-run",
        run_ref="run-1",
        anchor_lat=10.16001,
        anchor_lon=20.55711,
        queries=["residential subdivision"],
        subregions=["Example Site"],
        allow_inventory_fallback=False,
        allow_llm_scoring=False,
    )

    assert payload["provider"]["provider"] == "google_places"
    assert payload["provider"]["strategy"] == "auto"
    assert payload["provider_health"]
    assert payload["counts"]["provider_candidates"] == 1
    assert payload["counts"]["inventory_candidates"] == 0
    assert payload["inventory_fallback_used"] is False
    assert payload["candidates"][0]["provider"] == "google_places"
    assert payload["candidates"][0]["scoring_mode"] == "deterministic_fallback"
    assert payload["candidates"][0]["optimizer_category"] == "residential_land"
    assert payload["candidates"][0]["matched_target_id"]


def test_land_intel_inventory_fallback_can_be_disabled(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(config.Paths, "BASE_DIR", tmp_path)
    monkeypatch.delenv("GOOGLE_MAPS_API_KEY", raising=False)
    monkeypatch.delenv("REOS_BRIGHTDATA_API_KEY", raising=False)
    monkeypatch.delenv("BRIGHTDATA_API_KEY", raising=False)

    hunter = LandIntelAgent()
    hunter.search_tool = None
    payload = hunter.build_maps_candidate_registry(
        run_dir=tmp_path / "scenario-run",
        run_ref="run-1",
        anchor_lat=10.16001,
        anchor_lon=20.55711,
        queries=["residential subdivision"],
        subregions=["Example Site"],
        allow_inventory_fallback=False,
        allow_llm_scoring=False,
    )

    assert payload["status"] == "degraded"
    assert payload["counts"]["inventory_candidates"] == 2
    assert payload["synthetic_fallback_used"] is True
    assert len(payload["candidates"]) == 2
    assert all(candidate["provider"] == "heuristic_synthetic" for candidate in payload["candidates"])


def test_land_intel_build_maps_candidate_registry_emits_synthetic_fallback_candidates_when_empty(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(config.Paths, "BASE_DIR", tmp_path)
    monkeypatch.delenv("GOOGLE_MAPS_API_KEY", raising=False)
    monkeypatch.delenv("REOS_BRIGHTDATA_API_KEY", raising=False)
    monkeypatch.delenv("BRIGHTDATA_API_KEY", raising=False)

    hunter = LandIntelAgent()
    monkeypatch.setattr(
        hunter,
        "_search_selected_maps_provider",
        lambda **_kwargs: {"status": "empty", "normalized_candidates": [], "provider": "mock", "message": "none"},
    )
    monkeypatch.setattr(
        hunter,
        "discover_spatial_pois",
        lambda **_kwargs: {
            "status": "empty",
            "counts": {"total_sites": 0, "by_category": {}},
            "sites": [],
            "inventory_fallback_used": False,
        },
    )

    def fake_qualify(listing, prefer_deterministic=False):
        category = str(listing.get("category", "other_waste"))
        return (
            QualifiedDiscoveryCandidate(
                company_name=str(listing.get("name", "Synthetic fallback")),
                category=category,
                estimated_gdv=100.0,
                land_relevance_score=0.7,
                treatability="medium",
                handling_difficulty="medium",
                contact_priority="medium",
                confidence_score=0.6,
                reasoning="Synthetic fallback candidate generated because live discovery returned no POIs.",
            ),
            "deterministic_fallback",
            None,
        )

    monkeypatch.setattr(hunter, "_qualify_candidate", fake_qualify)

    payload = hunter.build_maps_candidate_registry(
        run_dir=tmp_path / "scenario-run",
        run_ref="run-1",
        anchor_lat=44.0,
        anchor_lon=3.3,
        discovery_plan={
            "targets": [
                {
                    "target_id": "greenfield_parcel_equivalent",
                    "asset_role": "greenfield",
                    "optimizer_category": "industrial_land",
                    "reference_asset": "Carbon-rich wet organic residue",
                    "maps_queries": ["vegetable oil mill"],
                    "search_terms": ["vegetable oil mill"],
                    "rationale": "synthetic test target",
                },
                {
                    "target_id": "brownfield_parcel_equivalent",
                    "asset_role": "brownfield",
                    "optimizer_category": "residential_land",
                    "reference_asset": "residential reference",
                    "maps_queries": ["residential parcel"],
                    "search_terms": ["residential parcel"],
                    "rationale": "synthetic test target",
                },
            ]
        },
        allow_inventory_fallback=True,
        allow_llm_scoring=False,
    )

    assert payload["synthetic_fallback_used"] is True
    assert payload["status"] == "degraded"
    assert payload["counts"]["synthetic_candidates"] >= 2
    assert len(payload["candidates"]) >= 2
    assert all(candidate["provider"] == "heuristic_synthetic" for candidate in payload["candidates"])


def test_land_intel_continues_query_sweep_after_provider_error(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(config.Paths, "BASE_DIR", tmp_path)
    monkeypatch.delenv("GOOGLE_MAPS_API_KEY", raising=False)
    monkeypatch.delenv("REOS_BRIGHTDATA_API_KEY", raising=False)
    monkeypatch.delenv("BRIGHTDATA_API_KEY", raising=False)

    hunter = LandIntelAgent()
    queries_seen: list[str] = []

    def fake_search_selected_maps_provider(**kwargs):
        queries_seen.append(str(kwargs.get("query", "")))
        if len(queries_seen) == 1:
            return {"status": "error", "normalized_candidates": [], "provider": "mock", "message": "first query failed"}
        return {"status": "empty", "normalized_candidates": [], "provider": "mock", "message": "empty"}

    monkeypatch.setattr(hunter, "_search_selected_maps_provider", fake_search_selected_maps_provider)
    monkeypatch.setattr(
        hunter,
        "discover_spatial_pois",
        lambda **_kwargs: {
            "status": "empty",
            "counts": {"total_sites": 0, "by_category": {}},
            "sites": [],
            "inventory_fallback_used": False,
        },
    )
    monkeypatch.setattr(
        hunter,
        "_qualify_candidate",
        lambda listing, prefer_deterministic=False: (
            QualifiedDiscoveryCandidate(
                company_name=str(listing.get("name", "Synthetic fallback")),
                category=str(listing.get("category", "other_waste")),
                estimated_gdv=100.0,
                land_relevance_score=0.7,
                treatability="medium",
                handling_difficulty="medium",
                contact_priority="medium",
                confidence_score=0.6,
                reasoning="Synthetic fallback candidate generated because live discovery returned no POIs.",
            ),
            "deterministic_fallback",
            None,
        ),
    )

    payload = hunter.build_maps_candidate_registry(
        run_dir=tmp_path / "scenario-run",
        run_ref="run-1",
        anchor_lat=2.5,
        anchor_lon=101.8,
        queries=["vegetable oil mill", "residential parcel"],
        subregions=["anchor"],
        allow_inventory_fallback=False,
        allow_llm_scoring=False,
    )

    assert queries_seen == ["vegetable oil mill", "residential parcel"]
    assert payload["status"] == "degraded"


def test_land_intel_inventory_candidates_skip_llm_scoring(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(config.Paths, "BASE_DIR", tmp_path)
    monkeypatch.setenv("REOS_LANDINTEL_LLM_SCORE_LIMIT", "8")
    inventory_path = tmp_path / "reference_inventory.json"
    inventory_path.write_text(
        json.dumps(
            {
                "prime_land_mills": [],
                "residential_land_sources": [
                    {
                        "source_id": "residential:example_poultry",
                        "category": "residential_land",
                        "name": "Example Poultry Co Farm",
                        "lat": 1.804,
                        "lon": 20.5,
                        "volume_gdv": 110.0,
                        "reference_asset": "residential reference",
                    }
                ],
                "commercial_land_sources": [],
                "other_waste_sources": [],
            }
        ),
        encoding="utf-8",
    )

    hunter = LandIntelAgent()
    hunter.search_tool = None
    monkeypatch.setattr(hunter, "_ensure_llm", lambda: (_ for _ in ()).throw(AssertionError("LLM should not be used")))

    payload = hunter.build_maps_candidate_registry(
        run_dir=tmp_path / "scenario-run",
        run_ref="run-1",
        anchor_lat=10.16001,
        anchor_lon=20.55711,
        queries=["residential subdivision"],
        subregions=["Example Site"],
        inventory_path=inventory_path,
    )

    assert payload["counts"]["inventory_candidates"] >= 1
    assert payload["candidates"][0]["scoring_mode"] == "deterministic_fallback"


def test_brightdata_provider_uses_default_endpoint_when_env_endpoint_missing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("REOS_BRIGHTDATA_ENABLED", "1")  # opt in (retired by default)
    monkeypatch.setenv("REOS_BRIGHTDATA_API_KEY", "test-api-key")
    monkeypatch.delenv("BRIGHTDATA_API_KEY", raising=False)
    monkeypatch.delenv("REOS_BRIGHTDATA_MAPS_ENDPOINT", raising=False)
    monkeypatch.delenv("BRIGHTDATA_MAPS_ENDPOINT", raising=False)
    monkeypatch.delenv("REOS_BRIGHTDATA_ZONE", raising=False)
    monkeypatch.delenv("BRIGHTDATA_ZONE", raising=False)

    provider = BrightDataMapsProvider()
    availability = provider.availability()

    assert availability.status == "ready"
    assert provider.endpoint == "https://api.brightdata.com/request"
    assert provider.zone == "serp_api1"


def test_poi_registry_builder_drops_null_csv_rows_and_detects_ports_from_layer_name(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Disable BrightData *before* PoiRegistryBuilder instantiates a
    # LandIntelAgent. The Phase-5b discover_spatial_pois prefetch
    # (run-20260511T114439Z fix) calls BrightData /scrape at the full
    # radius; with a live API key it returns hundreds of real CountryA
    # places, polluting the mocked fake_nearest_nodes contract with an
    # extra port-node candidate. Pinning the env empty keeps this test
    # isolated from the live provider.
    monkeypatch.delenv("BRIGHTDATA_API_KEY", raising=False)
    monkeypatch.delenv("REOS_BRIGHTDATA_API_KEY", raising=False)
    monkeypatch.delenv("REOS_BRIGHTDATA_DATASET_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_MAPS_API_KEY", raising=False)
    monkeypatch.setattr(config.Paths, "BASE_DIR", tmp_path)
    monkeypatch.setattr(config.Paths, "SCENARIOS_DIR", tmp_path / "data" / "scenarios")
    context = build_run_context(
        city_name="Region A Test",
        storage_mode="versioned",
        run_id="run-poi",
        anchor_site=(1.55, 20.32998),
        anchor_radius_km=20.0,
    )
    builder = PoiRegistryBuilder(run_context=context)
    builder.uml_csv_path = tmp_path / "uml.csv"
    builder.kml_path = tmp_path / "ports.kml"
    builder.uml_csv_path.write_text("placeholder", encoding="utf-8")
    builder.kml_path.write_text("placeholder", encoding="utf-8")

    uml_frame = pd.DataFrame(
        {
            "Latitude": [1.50, None],
            "Longitude": [20.5, 20.5],
            "Capacity": [700.0, 900.0],
        }
    )
    kml_frame = gpd.GeoDataFrame(
        {
            "Name": ["CITYT Anchor"],
            "description": [""],
            "__layer_name__": ["Reference Point"],
        },
        geometry=gpd.points_from_xy([20.32998], [1.55]),
        crs="EPSG:4326",
    )

    monkeypatch.setattr("src.spatial_metric.poi_registry.read_csv_with_fallback", lambda _path: (uml_frame, "utf-8"))
    monkeypatch.setattr("src.spatial_metric.poi_registry.read_kml_layers", lambda _path: (kml_frame, ["Reference Point"]))

    snapped_calls: list[list[str]] = []

    def fake_nearest_nodes(_graph, X, Y):
        count = len(list(X))
        if count == 1 and not snapped_calls:
            snapped_calls.append(["primary-node"])
            return ["primary-node"]
        snapped_calls.append(["port-node"])
        return ["port-node"]

    monkeypatch.setattr("src.spatial_metric.poi_registry.ox.nearest_nodes", fake_nearest_nodes)

    payload = builder._parse_client_data(graph=object())

    assert payload["parcel_nodes"] == {"primary-node": 700.0}
    assert payload["port_nodes"] == ["port-node"]
    assert payload["counts"]["primary"] == 1
    assert payload["counts"]["ports"] == 1
    assert payload["parsing"]["uml_dropped_null_coordinates"] == 1
    assert any(site["name"] == "CITYT Anchor" and site["category"] == "port" for site in payload["named_sites"])


def test_poi_registry_builder_records_land_intel_discovery_for_anchored_runs(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(config.Paths, "BASE_DIR", tmp_path)
    monkeypatch.setattr(config.Paths, "SCENARIOS_DIR", tmp_path / "data" / "scenarios")

    context = build_run_context(
        city_name="Region A Test",
        storage_mode="versioned",
        run_id="run-poi-anchor",
        anchor_site=(10.16001, 20.55711),
    )
    builder = PoiRegistryBuilder(run_context=context)
    builder.uml_csv_path = tmp_path / "missing_uml.csv"
    builder.kml_path = tmp_path / "missing_layers.kml"
    builder.reference_inventory_path = tmp_path / "reference_inventory.json"
    builder.reference_inventory_path.write_text("{}", encoding="utf-8")

    monkeypatch.setattr(
        "src.spatial_metric.poi_registry.load_reference_inventory",
        lambda _path: {
            "prime_land_mills": [
                {
                    "source_id": "uml:anchor-site",
                    "name": "Example Site Mas",
                    "lat": 10.445725,
                    "lon": 20.637456,
                    "volume_gdv": 720.0,
                    "reference_asset": "industrial reference",
                }
            ],
            "residential_land_sources": [],
            "commercial_land_sources": [],
            "other_waste_sources": [],
        },
    )
    # The inline LandIntel discovery + snapping was extracted into
    # ``src.spatial_metric.legacy.landintel_inline_fallback``; that module
    # owns the ``ox`` reference used to snap discovered sites and imports
    # ``LandIntelAgent`` from ``src.agentic_layer.land_intel_agent``. Patch
    # those canonical locations so the mocked discovery flows through the
    # legacy fallback.
    monkeypatch.setattr("src.spatial_metric.poi_registry.ox.nearest_nodes", lambda *_args, **_kwargs: ["20"])
    monkeypatch.setattr("src.spatial_metric.legacy.landintel_inline_fallback.ox.nearest_nodes", lambda *_args, **_kwargs: ["20"])
    monkeypatch.setattr(
        "src.agentic_layer.land_intel_agent.LandIntelAgent.discover_spatial_pois",
        lambda self, **_kwargs: {
            "status": "ok",
            "radius_km": 50.0,
            "queries": ["residential subdivision", "food processing"],
            "counts": {"total_sites": 2, "by_category": {"residential_land": 1, "commercial_land": 1}},
            "provider": {
                "provider": "google_places",
                "configured": True,
                "status": "ready",
                "message": "Google Places provider is configured.",
            },
            "inventory_fallback_used": False,
            "sites": [
                {
                    "source_id": "residential:anchor-farm",
                    "name": "Anchor Residential Farm",
                    "category": "secondary",
                    "reference_asset": "residential reference",
                    "lat": 1.804,
                    "lon": 20.5,
                    "distance_km": 0.42,
                    "matched_queries": ["residential subdivision"],
                    "provider": "google_places",
                    "volume_gdv": 140.0,
                },
                {
                    "source_id": "food:cluster-1",
                    "name": "Region A Food Cluster",
                    "category": "commercial_land",
                    "reference_asset": "commercial reference",
                    "lat": 1.81,
                    "lon": 19.92387,
                    "distance_km": 0.95,
                    "matched_queries": ["food processing"],
                    "provider": "google_places",
                },
            ],
        },
    )

    payload = builder._parse_client_data(graph=object())

    residential_site = next(
        site
        for site in payload["named_sites"]
        if site.get("source_id") == "residential:anchor-farm" and site.get("land_intel_discovered") is True
    )
    assert residential_site["land_intel_discovered"] is True
    assert residential_site["land_intel_queries"] == ["residential subdivision"]
    assert residential_site["source_file"] == "google_places"
    assert payload["parsing"]["land_intel"]["mode"] == "ok"
    assert payload["parsing"]["land_intel"]["radius_km"] == pytest.approx(50.0)
    assert payload["parsing"]["land_intel"]["provider"]["provider"] == "google_places"
    assert payload["parsing"]["land_intel"]["inventory_fallback_used"] is False
    assert payload["land_intel_discovery"]["counts"]["matched_named_sites"] == 0
    assert payload["land_intel_discovery"]["counts"]["new_snapped_sites"] == 1
    assert payload["land_intel_discovery"]["counts"]["supplemental_sites"] == 1
    assert payload["secondary_nodes"]["20"] == pytest.approx(140.0)
    assert payload["land_intel_discovery"]["supplemental_sites"][0]["category"] == "commercial_land"


def test_poi_registry_builder_promotes_approved_maps_candidates_into_optimizer_inputs(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(config.Paths, "BASE_DIR", tmp_path)
    monkeypatch.setattr(config.Paths, "SCENARIOS_DIR", tmp_path / "data" / "scenarios")

    registry_path = tmp_path / "approved_maps_candidate_registry.json"
    registry_path.write_text(
        json.dumps(
            {
                "status": "completed",
                "candidates": [
                    {
                        "candidate_id": "brightdata:industrial_land:approved-mill",
                        "company_name": "Approved Palm Mill",
                        "category": "primary",
                        "approval_state": "approved",
                        "promote_to_optimizer": True,
                        "lat": 1.81,
                        "lon": 19.92387,
                        "estimated_gdv": 6000.0,
                        "provider": "brightdata_google_maps",
                    },
                    {
                        "candidate_id": "brightdata:other:rejected-food",
                        "company_name": "Rejected Food Cluster",
                        "category": "commercial_land",
                        "approval_state": "rejected",
                        "promote_to_optimizer": False,
                        "lat": 1.82,
                        "lon": 20.9567,
                        "estimated_gdv": 1200.0,
                        "provider": "brightdata_google_maps",
                    },
                ],
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setenv("REOS_MAPS_CANDIDATE_REGISTRY", str(registry_path))

    context = build_run_context(city_name="Region A Test", storage_mode="versioned", run_id="run-poi-approved")
    builder = PoiRegistryBuilder(run_context=context)
    builder.reference_inventory_path = tmp_path / "missing_inventory.json"
    monkeypatch.setattr("src.spatial_metric.poi_registry.ox.nearest_nodes", lambda *_args, **_kwargs: ["88"])

    payload = builder._parse_client_data(graph=object())

    assert payload["parcel_nodes"]["88"] > 0
    assert payload["approved_maps_candidates"]["approved_candidates_used"] == 1
    promoted_site = next(site for site in payload["named_sites"] if site.get("maps_candidate_promoted") is True)
    assert promoted_site["name"] == "Approved Palm Mill"


def test_distance_bundle_roundtrip_supports_landmark_and_port_slices(tmp_path: Path) -> None:
    bundle_path = tmp_path / "network_distance_bundle.npz"
    write_distance_bundle(
        bundle_path,
        source_node_indices=[0, 2, 3],
        source_roles=["primary", "landmark", "port"],
        source_to_all_m=np.array(
            [
                [0.0, 1.0, 2.0, 3.0],
                [2.0, 1.0, 0.0, 1.0],
                [3.0, 2.0, 1.0, 0.0],
            ],
            dtype=np.float32,
        ),
        landmark_node_indices=[2],
        poi_node_indices=[0, 3],
        port_node_indices=[3],
        primary_node_indices=[0],
        secondary_node_indices=[],
    )

    bundle = load_distance_bundle(bundle_path)

    assert bundle.source_count == 3
    assert bundle.landmark_to_landmark().shape == (1, 1)
    assert bundle.landmark_to_ports().shape == (1, 1)
    assert float(bundle.row_for_node(2)[3]) == pytest.approx(1.0)


def test_persistence_analyzer_skips_h1_bars_without_matching_cocycle() -> None:
    analyzer = TopologicalPersistenceAnalyzer(noise_threshold_percentile=0.0)

    ranked = analyzer.filter_and_rank_cocycles(
        np.array([[1.0, 4.0], [2.0, 10.0]], dtype=np.float32),
        [np.array([[0, 1, 1.0]], dtype=np.float32)],
        node_index_lookup=[100, 200],
    )

    assert len(ranked) == 1
    assert set(ranked[0]["boundary_nodes"]) == {100, 200}


def _prepare_sparse_context(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(config.Paths, "BASE_DIR", tmp_path)
    monkeypatch.setattr(config.Paths, "SCENARIOS_DIR", tmp_path / "data" / "scenarios")
    monkeypatch.setattr(config.Paths, "CACHE_DIR", tmp_path / "cache")

    context = build_run_context(
        city_name="Region A Test",
        storage_mode="versioned",
        run_id="run-sparse",
        distance_backend="mssp_sparse",
    )
    context.create_dirs()

    graph = nx.MultiDiGraph()
    graph.add_node("10", x=334862.0, y=190909.0)
    graph.add_node("20", x=335500.0, y=191100.0)
    graph.add_node("30", x=336000.0, y=191400.0)
    graph.add_node("40", x=336400.0, y=191700.0)
    graph.graph["metric_crs"] = "EPSG:32648"
    graph.graph["base_crs"] = "EPSG:4326"
    ox.save_graphml(graph, filepath=context.interim_dir / "metric_topology.graphml")

    with open(context.interim_dir / "node_index_mapping.json", "w", encoding="utf-8") as file_obj:
        json.dump({"10": 0, "20": 1, "30": 2, "40": 3}, file_obj)

    with open(context.interim_dir / "poi_registry.json", "w", encoding="utf-8") as file_obj:
        json.dump(
            {
                "parcel_nodes": {"10": 500.0},
                "secondary_nodes": {"30": 150.0},
                "port_nodes": ["40"],
                "poi_node_ids": ["10", "30", "40"],
                "counts": {"primary": 1, "secondary": 1, "ports": 1, "pois": 3},
                "named_sites": [
                    {
                        "node_id": "20",
                        "source_id": "anchor-site-example_site",
                        "name": "Example Site Mas",
                        "category": "primary",
                        "wgs84_lat": 1.7,
                        "wgs84_lon": 103.5,
                    },
                    {
                        "node_id": "30",
                        "source_id": "secondary-cluster",
                        "name": "Example Poultry Co Cluster",
                        "category": "secondary",
                        "wgs84_lat": 1.702,
                        "wgs84_lon": 103.506,
                    },
                ],
            },
            file_obj,
            indent=2,
        )

    write_distance_bundle(
        context.interim_dir / "network_distance_bundle.npz",
        source_node_indices=[0, 1, 2, 3],
        source_roles=["primary", "landmark", "landmark|secondary", "port"],
        source_to_all_m=np.array(
            [
                [0.0, 5000.0, 12000.0, 16000.0],
                [5000.0, 0.0, 7000.0, 9000.0],
                [12000.0, 7000.0, 0.0, 4000.0],
                [16000.0, 9000.0, 4000.0, 0.0],
            ],
            dtype=np.float32,
        ),
        landmark_node_indices=[1, 2],
        poi_node_indices=[0, 2, 3],
        port_node_indices=[3],
        primary_node_indices=[0],
        secondary_node_indices=[2],
    )

    with open(context.processed_dir / "topological_insights.json", "w", encoding="utf-8") as file_obj:
        json.dump(
            {
                "recommended_anchor_node_id": "20",
                "recommended_utm_x": 335500.0,
                "recommended_utm_y": 191100.0,
                "recommended_wgs84_lat": 1.7,
                "recommended_wgs84_lon": 103.5,
            },
            file_obj,
            indent=2,
        )

    torch.save(
        {
            "financial_scores": torch.tensor([[0.2], [0.9], [0.8], [0.4]], dtype=torch.float32),
            "latent_embeddings": torch.tensor([[0.1], [0.2], [0.3], [0.4]], dtype=torch.float32),
            "score_components": {
                "synergy_score": torch.tensor([[0.2], [0.9], [0.8], [0.4]], dtype=torch.float32),
                "finance_score": torch.tensor([[0.1], [0.3], [0.7], [0.2]], dtype=torch.float32),
            },
            "feature_names": ["primary_tons", "secondary_tons"],
            "feature_schema_version": "land_valuation_features.v1",
        },
        context.processed_dir / "node_financial_scores.pt",
    )

    return context


def test_witness_topology_engine_resolves_ports_from_poi_registry(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    context = _prepare_sparse_context(tmp_path, monkeypatch)
    engine = WitnessTopologyEngine(run_context=context)
    engine._load_structures()

    assert engine._detect_port_indices() == [3]


def test_alns_sparse_objective_uses_candidate_pool_distances(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    context = _prepare_sparse_context(tmp_path, monkeypatch)
    selector = ALNSSiteSelector(run_context=context, num_facilities=2, coverage_radius_m=10000.0)
    selector._load_dependencies()

    assert selector.tda_seed_candidate_index == selector.candidate_lookup[1]
    assert len(selector.candidate_pool_global) >= 3

    roi_pct, metrics = selector._objective_function([selector.tda_seed_candidate_index])

    assert metrics["total_site_value"] == pytest.approx(650.0)
    assert metrics["secondary_use_ratio"] == pytest.approx(150.0 / 650.0)
    assert np.isfinite(roi_pct)


def test_alns_execute_preserves_anchor_hub_across_temporal_phases(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    context = _prepare_sparse_context(tmp_path, monkeypatch)

    selector = ALNSSiteSelector(
        run_context=context,
        num_facilities=3,
        coverage_radius_m=10000.0,
        anchor_site=(1.7, 103.5),
    )

    monkeypatch.setattr("src.heuristics.site_selector.ox.nearest_nodes", lambda *_args, **_kwargs: ["20"])
    monkeypatch.setattr(
        "src.heuristics.site_selector.assess_point",
        lambda *_args, **_kwargs: {
            "is_inside_sez": False,
            "sez_zone_names": [],
            "sez_boundary_mode": "test",
            "sez_boundary_source": "test",
            "distance_to_sez_km": 0.0,
            "nearest_in_zone_lat": None,
            "nearest_in_zone_lon": None,
        },
    )
    monkeypatch.setattr(
        "src.heuristics.site_selector.build_facility_business_context",
        lambda *_args, **_kwargs: {
            "nearest_waste_heat_name": None,
            "distance_to_waste_heat_km": None,
            "nearest_energy_gateway_name": None,
            "distance_to_energy_gateway_km": None,
        },
    )

    def fake_alns_loop(self: ALNSSiteSelector) -> dict:
        assert self.tda_seed_candidate_index is not None
        local_10 = int(self.candidate_lookup[int(self.node_to_idx["10"])])
        local_30 = int(self.candidate_lookup[int(self.node_to_idx["30"])])
        solution = [[int(self.tda_seed_candidate_index)], [local_10], [local_30]]
        fitness, metrics = self._objective_function(solution)
        return {
            "solution": solution,
            "metrics": metrics,
            "baseline_fitness": float(fitness),
            "optimal_fitness": float(fitness),
        }

    monkeypatch.setattr(ALNSSiteSelector, "_alns_loop", fake_alns_loop)

    selector.execute()

    master_plan = json.loads((context.processed_dir / "site_selection_master_plan.json").read_text(encoding="utf-8"))
    selected_site = master_plan["selected_site"]
    roadmap = master_plan["temporal_roadmap"]

    assert master_plan["execution_mode"] == "anchored_expansion"
    assert selected_site["node_id"] == "20"
    assert selected_site["anchor_mode"] == "anchor_site"
    assert selected_site["nearest_named_site_name"] == "Example Site Mas"
    assert master_plan["business_case_context"]["fixed_hub"]["node_id"] == "20"
    assert roadmap[0]["hub_node_id"] == "20"
    assert all(phase["hub_node_id"] == "20" for phase in roadmap)
    assert roadmap[0]["facilities_deployed"] == ["20"]
    assert roadmap[1]["facilities_deployed"] == ["10"]
    assert roadmap[2]["facilities_deployed"] == ["30"]


def test_witness_topology_engine_falls_back_to_landmark_medoid_when_no_cocycles(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    context = _prepare_sparse_context(tmp_path, monkeypatch)
    engine = WitnessTopologyEngine(run_context=context)
    engine._load_structures()
    monkeypatch.setattr(
        "src.topology.filtration_engine.TopologicalPersistenceAnalyzer.filter_and_rank_cocycles",
        lambda self, *_args, **_kwargs: [],
    )

    dominant_void = engine._compute_landmark_witness(port_indices=[3])

    assert dominant_void is not None
    assert dominant_void["selection_mode"] == "landmark_medoid_fallback"
    assert len(dominant_void["boundary_nodes"]) >= 1
    assert engine.execution_backend["topology_selection_mode"] == "landmark_medoid_fallback"


def test_witness_topology_engine_resolves_graph_node_keys_across_str_int_types(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    context = _prepare_sparse_context(tmp_path, monkeypatch)
    engine = WitnessTopologyEngine(run_context=context)
    engine._load_structures()

    assert engine._resolve_graph_node_key("20") == 20
    assert engine._resolve_graph_node_key(20) == 20


def test_dataset_builder_groups_only_runtime_features_when_graph_attrs_vary(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(config.Paths, "BASE_DIR", tmp_path)
    monkeypatch.setattr(config.Paths, "SCENARIOS_DIR", tmp_path / "data" / "scenarios")
    context = build_run_context(city_name="Region A Test", storage_mode="versioned", run_id="run-gnn")
    context.create_dirs()

    graph = nx.MultiDiGraph()
    graph.add_node("10", x=334862.0, y=190909.0, street_count=3, highway="motorway")
    graph.add_node("20", x=335500.0, y=191100.0, street_count=2)
    graph.add_edge("10", "20", length=10.0, lanes="2")
    graph.graph["metric_crs"] = "EPSG:32648"
    graph.graph["base_crs"] = "EPSG:4326"
    ox.save_graphml(graph, filepath=context.interim_dir / "metric_topology.graphml")

    builder = GraphDatasetBuilder(run_context=context)
    monkeypatch.setattr(
        builder.poi_registry_builder,
        "execute",
        lambda graph=None: {
            "parcel_nodes": {"10": 500.0},
            "secondary_nodes": {"20": 150.0},
            "port_nodes": [],
            "poi_node_ids": ["10", "20"],
        },
    )

    data = builder.build_from_metric_graph()

    assert tuple(data.x.shape) == (2, 12)
    assert tuple(data.edge_attr.shape) == (1, 1)
    assert data.feature_schema_version == "land_valuation_features.v1"
