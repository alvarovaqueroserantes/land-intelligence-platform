"""W9 — Stochastic IRR / NPV percentile fix (regression guard).

The historical DCFCalculator read ``pareto["post_tax_roi_P50"]`` but
``sensitivity_pareto.json`` actually nests the field at
``pareto["post_tax_roi_pct"]["P50_expected"]``. This caused every run
to emit ``stochastic_irr.P10/P50/P90 = 0.0``.

These tests guard against the bug returning.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.business_case.dcf_calculator import DCFCalculator
from src.config.runtime import RunContext


def _make_run_context(tmp_path: Path, city_slug: str = "test") -> RunContext:
    run_dir = tmp_path / "scen" / "runs" / "test"
    (run_dir / "03_processed").mkdir(parents=True)
    (run_dir / "manifests").mkdir(parents=True)
    return RunContext(
        root_dir=tmp_path, city_name=city_slug, city_slug=city_slug,
        storage_mode="versioned", run_id="test", run_ref="test",
        base_crs="EPSG:4326", metric_crs_override=None, network_type=None,
        scenario_dir=tmp_path / "scen", run_dir=run_dir,
        raw_dir=run_dir / "01_raw", interim_dir=run_dir / "02_interim",
        processed_dir=run_dir / "03_processed",
        logs_dir=run_dir / "logs", manifests_dir=run_dir / "manifests",
        city_manifest_path=tmp_path / "scen" / "city_manifest.json",
        run_manifest_path=run_dir / "manifests" / "run_manifest.json",
        run_status_path=run_dir / "manifests" / "run_status.json",
        pipeline_log_path=run_dir / "logs" / "pipeline.log",
        artifact_manifest_path=run_dir / "manifests" / "artifact_manifest.json",
        benchmark_metrics_path=run_dir / "manifests" / "benchmark_metrics.json",
        cache_policy="reuse", topology_mode="landmark_witness",
        distance_backend="mssp_sparse", thread_profile="auto",
        preflight_policy="warn",
        target_bbox={"north": 1, "south": 0, "east": 1, "west": 0},
        anchor_site=None, anchor_label=None, anchor_radius_km=100,
        anchor_poi_id=None, scenario_key=None,
    )


def _write_master_plan_and_pareto(run_dir: Path, *, with_nested_pareto: bool) -> None:
    master_plan = {
        "selected_site": {"display_name": "Test", "anchor_mode": "anchor_site"},
        "financial_projection": {
            "projected_revenue_eur": 150_000_000,
            "projected_opex_eur": 30_000_000,
            "applied_tax_rate": 0.15,
            "projected_pipeline_capex_eur": 200_000,
        },
        "business_case_context": {"capex_master_eur": 10_000_000},
    }
    (run_dir / "03_processed" / "site_selection_master_plan.json").write_text(
        json.dumps(master_plan), encoding="utf-8"
    )
    if with_nested_pareto:
        pareto = {
            "post_tax_roi_pct": {
                "P10_pessimistic": 80.0,
                "P50_expected": 130.0,
                "P90_optimistic": 200.0,
            }
        }
    else:
        pareto = {
            "post_tax_roi_P10": 80.0,
            "post_tax_roi_P50": 130.0,
            "post_tax_roi_P90": 200.0,
        }
    (run_dir / "03_processed" / "sensitivity_pareto.json").write_text(
        json.dumps(pareto), encoding="utf-8"
    )


def test_stochastic_irr_nonzero_with_nested_pareto_schema(tmp_path):
    """The CURRENT pareto schema nests under post_tax_roi_pct.P*_expected.
    With the W9 fix, this returns non-zero IRR bands."""
    ctx = _make_run_context(tmp_path)
    _write_master_plan_and_pareto(ctx.run_dir, with_nested_pareto=True)
    result = DCFCalculator(run_context=ctx).execute()
    irr_bands = result["stochastic_irr"]
    npv_bands = result["stochastic_npv"]
    # None of the percentiles should be exactly 0.0 (the bug signature)
    assert irr_bands["P10"] != 0.0
    assert irr_bands["P50"] != 0.0
    assert irr_bands["P90"] != 0.0
    assert npv_bands["P50"] != 0.0
    # Ordering: P10 < P50 < P90 (pessimistic to optimistic)
    assert irr_bands["P10"] <= irr_bands["P50"] <= irr_bands["P90"]


def test_stochastic_irr_back_compat_with_flat_pareto_schema(tmp_path):
    """The legacy flat schema (post_tax_roi_P50 at top level) still works."""
    ctx = _make_run_context(tmp_path)
    _write_master_plan_and_pareto(ctx.run_dir, with_nested_pareto=False)
    result = DCFCalculator(run_context=ctx).execute()
    irr_bands = result["stochastic_irr"]
    assert irr_bands["P50"] != 0.0


def test_stochastic_irr_returns_zeros_when_pareto_missing(tmp_path):
    """Defensive: when sensitivity_pareto.json is missing entirely,
    stochastic IRR returns zeros and DCF doesn't crash."""
    ctx = _make_run_context(tmp_path)
    _write_master_plan_and_pareto(ctx.run_dir, with_nested_pareto=True)
    # Delete pareto to simulate the absent case
    (ctx.run_dir / "03_processed" / "sensitivity_pareto.json").unlink()
    result = DCFCalculator(run_context=ctx).execute()
    # No crash; bands are all 0.0
    assert result["stochastic_irr"]["P50"] == 0.0
