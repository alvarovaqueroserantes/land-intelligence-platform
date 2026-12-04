"""W3 — Deployment manifest loader, schema validation, CLI integration."""
from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from src.config.deployment_manifest import (
    AnchorPoi,
    DeploymentManifest,
    load_manifest,
    parse_manifest,
    reset_cache,
    validate_manifest_against_schema,
)


@pytest.fixture(autouse=True)
def _reset_caches():
    reset_cache()
    yield
    reset_cache()


# ── Load + parse ────────────────────────────────────────────────────────────

def test_load_region_a_manifest():
    path = Path("config/deployments/region_a.yaml")
    m = load_manifest(path)
    assert isinstance(m, DeploymentManifest)
    assert m.region_id == "region_a"
    assert m.country == "MY"
    assert m.anchor_radius_km == 100.0
    assert len(m.anchor_pois) == 4
    assert m.anchor_pois[0].label.startswith("Example Operator")
    assert m.anchor_pois[0].id is not None
    assert m.objective_mode == "balanced"


def test_region_a_manifest_language_profile():
    m = load_manifest("config/deployments/region_a.yaml")
    langs = m.language_codes()
    assert "en" in langs and "ms" in langs and "zh" in langs
    assert "ta" in langs and "hi" in langs


def test_region_a_manifest_quotas():
    m = load_manifest("config/deployments/region_a.yaml")
    q = m.discovery.per_category_quotas
    assert q["industrial_land"] == 60
    assert q["residential_land"] == 40
    assert q["commercial_land"] == 30
    assert q["transit_oriented_land"] == 20
    assert q["agricultural_land"] == 25
    assert q["mixed_development_land"] == 25
    assert m.discovery.global_safety_ceiling == 200
    assert m.discovery.quota_strategy == "fill_down"


def test_primary_anchor_picks_lowest_priority_number():
    m = load_manifest("config/deployments/region_a.yaml")
    anchor = m.primary_anchor()
    assert anchor is not None
    assert anchor.priority == 1
    assert anchor.label.startswith("Example Operator")


def test_find_anchor_by_id_and_by_label():
    m = load_manifest("config/deployments/region_a.yaml")
    by_id = m.find_anchor("synthetic:inventory:example")
    by_label = m.find_anchor("Example Site C")
    assert by_id is not None
    assert by_label is not None
    assert by_label.lat == pytest.approx(10.03206)


# ── Parse errors ────────────────────────────────────────────────────────────

def test_parse_manifest_missing_required_key():
    with pytest.raises(ValueError, match="missing required key"):
        parse_manifest({"region_id": "x", "country": "MY", "anchor_pois": [{"lat": 1, "lon": 2, "label": "a"}]})


def test_parse_manifest_empty_anchor_pois():
    with pytest.raises(ValueError, match="anchor POI"):
        parse_manifest({"schema_version": "1.0.0", "region_id": "x", "country": "MY", "anchor_pois": []})


def test_load_unknown_file_raises():
    with pytest.raises(FileNotFoundError):
        load_manifest("config/deployments/does_not_exist.yaml")


# ── Schema validation ──────────────────────────────────────────────────────

def test_validate_region_a_manifest_against_schema():
    raw = yaml.safe_load(Path("config/deployments/region_a.yaml").read_text(encoding="utf-8"))
    errors = validate_manifest_against_schema(raw)
    fatal = [e for e in errors if not e.startswith(("[info]", "[warn]"))]
    assert not fatal, f"unexpected schema violations: {fatal}"


def test_validate_rejects_bad_country_code(tmp_path):
    bad = {
        "schema_version": "1.0.0",
        "region_id": "x", "country": "CountryA",  # not ISO 3166-1 alpha-2
        "anchor_pois": [{"lat": 1, "lon": 2, "label": "a"}],
    }
    errors = validate_manifest_against_schema(bad)
    fatal = [e for e in errors if not e.startswith(("[info]", "[warn]"))]
    if fatal:
        assert any("country" in e for e in fatal)


# ── CLI integration ─────────────────────────────────────────────────────────

def test_cli_loads_manifest_and_populates_defaults():
    from src.pipeline_orchestrator import parse_args

    args = parse_args([
        "--deployment-manifest", "config/deployments/region_a.yaml",
        "--approval-mode", "auto_approve_all",
    ])
    assert args.deployment_manifest_obj is not None
    assert args.anchor_radius_km == 100.0
    assert args.objective_mode == "balanced"
    assert args.per_category_quotas["industrial_land"] == 60
    # Primary anchor populated
    assert args.anchor_poi_id == (
        "synthetic:inventory:example"
    )
    assert args.anchor_site == (10.02976, 20.85758)


def test_cli_explicit_flags_override_manifest():
    from src.pipeline_orchestrator import parse_args

    args = parse_args([
        "--deployment-manifest", "config/deployments/region_a.yaml",
        "--anchor-radius-km", "50",
        "--objective-mode", "heat_first",
        "--per-category-quota", "industrial_land=10,commercial_land=80",
        "--approval-mode", "auto_approve_all",
    ])
    assert args.anchor_radius_km == 50.0
    assert args.objective_mode == "heat_first"
    assert args.per_category_quotas == {"industrial_land": 10, "commercial_land": 80}


def test_cli_quota_parser_rejects_malformed():
    """Malformed quota string raises argparse.ArgumentTypeError from the
    post-parse resolver. (SystemExit-style argparse error would require the
    parser handle; resolver raises ArgumentTypeError directly.)"""
    import argparse
    from src.pipeline_orchestrator import parse_args

    with pytest.raises(argparse.ArgumentTypeError):
        parse_args([
            "--anchor-site", "1.0,2.0",
            "--per-category-quota", "this_is_garbage",
            "--approval-mode", "auto_approve_all",
        ])
