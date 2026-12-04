"""CLI parsing tests for the scenario-aware orchestrator."""
from __future__ import annotations

from src.pipeline_orchestrator import parse_args


def test_parse_args_supports_runtime_overrides() -> None:
    args = parse_args(
        [
            "--city",
            "Bogota, Colombia",
            "--storage-mode",
            "overwrite",
            "--run-id",
            "run-custom",
            "--network-type",
            "drive",
            "--metric-crs-override",
            "EPSG:32618",
            "--cache-policy",
            "refresh",
            "--topology-mode",
            "dense_legacy",
            "--distance-backend",
            "mssp_sparse",
            "--thread-profile",
            "12",
            "--preflight-policy",
            "strict",
            "--anchor-site",
            "10.16001,20.55711",
            "--anchor-label",
            "Test anchor",
            "--anchor-radius-km",
            "75",
            "--anchor-poi-id",
            "uml:PO0000000001",
            "--scenario-id",
            "reference_single_site_poc",
            "--provider-overrides-json",
            "{\"mapsProvider\": \"google_places\"}",
        ]
    )

    assert args.city == "Bogota, Colombia"
    assert args.storage_mode == "overwrite"
    assert args.run_id == "run-custom"
    assert args.network_type == "drive"
    assert args.metric_crs_override == "EPSG:32618"
    assert args.cache_policy == "refresh"
    assert args.topology_mode == "dense_legacy"
    assert args.distance_backend == "mssp_sparse"
    assert args.thread_profile == "12"
    assert args.preflight_policy == "strict"
    assert args.anchor_site == (10.16001, 20.55711)
    assert args.anchor_label == "Test anchor"
    assert args.anchor_radius_km == 75
    assert args.anchor_poi_id == "uml:PO0000000001"
    assert args.scenario_id == "reference_single_site_poc"
    assert args.provider_overrides_json == "{\"mapsProvider\": \"google_places\"}"


def test_parse_args_supports_negative_latitude_anchor_site() -> None:
    args = parse_args(
        [
            "--city",
            "Sevilla, Spain",
            "--anchor-site=-1.0815201,84.4863786",
            "--anchor-radius-km",
            "60",
        ]
    )

    assert args.city == "Sevilla, Spain"
    assert args.anchor_site == (-1.0815201, 84.4863786)
    assert args.anchor_radius_km == 60
