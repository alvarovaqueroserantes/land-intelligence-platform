"""Tests for the Portfolio Optimization API surface (roadmap 5.3 — Step 5).

Covers:
  - DTO validation (`PortfolioOptimizationRequest`, `EfficientFrontierRequest`)
  - Service functions (`run_portfolio_optimization`, `compute_efficient_frontier`)
  - The two FastAPI endpoints (200 / 400 / 422 / 404 paths)
  - Run-directory persistence of `portfolio_optimization.json`
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from src.api import app as api_app_module
from src.api import portfolio_service
from src.api.portfolio_service import (
    PORTFOLIO_ARTIFACT_FILENAME,
    AnchorProjectionDTO,
    EfficientFrontierRequest,
    PersistTargetDTO,
    PortfolioOptimizationRequest,
    _projections_from_request,
    compute_efficient_frontier,
    run_portfolio_optimization,
)


client = TestClient(api_app_module.app)


# ── Fixtures ────────────────────────────────────────────────────────────────


def _anchor_dtos() -> list[dict[str, object]]:
    return [
        {"run_ref": "a", "expected_roi_pct": 14.0, "roi_sigma_pct": 5.0, "capex_eur": 25_000_000, "label": "CityK"},
        {"run_ref": "b", "expected_roi_pct": 22.0, "roi_sigma_pct": 10.0, "capex_eur": 18_000_000, "label": "CityF"},
        {"run_ref": "c", "expected_roi_pct": 8.0, "roi_sigma_pct": 2.0, "capex_eur": 12_000_000, "label": "CityE"},
    ]


def _sweep_envelope() -> dict[str, object]:
    return {
        "anchor_count": 2,
        "succeeded_count": 2,
        "failed_count": 0,
        "results": [
            {
                "run_ref": "alpha",
                "status": "completed",
                "registry": {
                    "business_case": {
                        "summary": {"post_tax_roi_pct": 15.0},
                        "financial_projection": {
                            "projected_capex_eur": 20_000_000,
                            "stochastic_metrics": {
                                "roi_volatility_sigma": 4.0,
                                "post_tax_roi_P10": 9.0,
                                "post_tax_roi_P90": 21.0,
                            },
                        },
                    },
                },
            },
            {
                "run_ref": "beta",
                "status": "completed",
                "registry": {
                    "business_case": {
                        "summary": {"post_tax_roi_pct": 9.0},
                        "financial_projection": {
                            "projected_capex_eur": 8_000_000,
                            "stochastic_metrics": {"roi_volatility_sigma": 2.0},
                        },
                    },
                },
            },
        ],
    }


# ── DTO validation ──────────────────────────────────────────────────────────


def test_request_validator_rejects_both_inputs():
    with pytest.raises(ValueError):
        PortfolioOptimizationRequest(
            anchor_projections=[
                AnchorProjectionDTO(run_ref="a", expected_roi_pct=10, roi_sigma_pct=3, capex_eur=1_000_000),
            ],
            sweep_payload={"results": []},
            budget_eur=1_000_000,
        )


def test_request_validator_rejects_neither_input():
    with pytest.raises(ValueError):
        PortfolioOptimizationRequest(budget_eur=1_000_000)


def test_request_validator_accepts_only_anchor_projections():
    req = PortfolioOptimizationRequest(
        anchor_projections=[
            AnchorProjectionDTO(run_ref="a", expected_roi_pct=10, roi_sigma_pct=3, capex_eur=1_000_000),
        ],
        budget_eur=1_000_000,
    )
    assert req.anchor_projections is not None
    assert req.sweep_payload is None
    assert req.solver == "mean_variance"  # default
    assert req.correlation_rho == 0.25     # default


def test_request_validator_accepts_only_sweep_payload():
    req = PortfolioOptimizationRequest(sweep_payload={"results": []}, budget_eur=1_000_000)
    assert req.sweep_payload is not None
    assert req.anchor_projections is None


def test_efficient_frontier_validator_rejects_inverted_band():
    with pytest.raises(ValueError):
        EfficientFrontierRequest(
            anchor_projections=[
                AnchorProjectionDTO(run_ref="a", expected_roi_pct=10, roi_sigma_pct=3, capex_eur=1_000_000),
            ],
            budget_eur=1_000_000,
            risk_aversion_min=5.0,
            risk_aversion_max=0.05,
        )


def test_request_rejects_zero_or_negative_budget():
    with pytest.raises(ValueError):
        PortfolioOptimizationRequest(
            anchor_projections=[
                AnchorProjectionDTO(run_ref="a", expected_roi_pct=10, roi_sigma_pct=3, capex_eur=1_000_000),
            ],
            budget_eur=0.0,
        )


# ── _projections_from_request adapter ───────────────────────────────────────


def test_projections_from_request_anchor_projections_path():
    projections, summary = _projections_from_request(
        sweep_payload=None,
        anchor_projections=[
            AnchorProjectionDTO(run_ref="a", expected_roi_pct=12.0, roi_sigma_pct=4.0, capex_eur=5_000_000),
            AnchorProjectionDTO(run_ref="b", expected_roi_pct=18.0, roi_sigma_pct=8.0, capex_eur=10_000_000),
        ],
    )
    assert len(projections) == 2
    assert projections[0].run_ref == "a"
    assert summary["source"] == "anchor_projections"
    assert summary["projectable_anchor_count"] == 2


def test_projections_from_request_sweep_payload_path():
    projections, summary = _projections_from_request(
        sweep_payload=_sweep_envelope(),
        anchor_projections=None,
    )
    assert len(projections) == 2
    assert summary["source"] == "sweep_payload"
    assert summary["anchor_count"] == 2
    assert summary["projectable_anchor_count"] == 2


# ── Service-function happy paths ────────────────────────────────────────────


def test_run_portfolio_optimization_with_anchor_projections():
    req = PortfolioOptimizationRequest(
        anchor_projections=[AnchorProjectionDTO(**a) for a in _anchor_dtos()],
        budget_eur=40_000_000,
        solver="binary_greedy",
    )
    out = run_portfolio_optimization(req)
    assert out["status"] == "ok"
    assert out["portfolio"]["solver_used"] == "binary_greedy"
    # Greedy on this fixture selects anchors with highest μ/σ: c (8/2=4), a (14/5=2.8); b excluded
    assert out["portfolio"]["selected_anchors"] == ["a", "c"]
    assert out["persisted_artifact"] is None
    assert out["input_summary"]["projectable_anchor_count"] == 3


def test_run_portfolio_optimization_returns_empty_when_no_projections():
    req = PortfolioOptimizationRequest(
        sweep_payload={"results": [], "anchor_count": 0},
        budget_eur=1_000_000,
    )
    out = run_portfolio_optimization(req)
    assert out["status"] == "empty"
    assert out["portfolio"] is None
    assert out["reason"] == "no_projectable_anchors"


def test_compute_efficient_frontier_returns_log_spaced_grid():
    req = EfficientFrontierRequest(
        anchor_projections=[AnchorProjectionDTO(**a) for a in _anchor_dtos()],
        budget_eur=40_000_000,
        risk_aversion_min=0.05,
        risk_aversion_max=5.0,
        sample_count=5,
    )
    out = compute_efficient_frontier(req)
    assert out["status"] == "ok"
    assert len(out["frontier"]) == 5
    # Grid is monotonically increasing
    risk_levels = [pt["risk_aversion"] for pt in out["frontier"]]
    assert risk_levels == sorted(risk_levels)
    # Endpoints match input
    assert pytest.approx(risk_levels[0], rel=1e-6) == 0.05
    assert pytest.approx(risk_levels[-1], rel=1e-6) == 5.0
    # Anchors are echoed back for the chart
    assert len(out["anchors"]) == 3


def test_compute_efficient_frontier_curve_is_decreasing_in_stddev_with_risk_aversion():
    """As risk_aversion grows, the optimal portfolio σ must (weakly) decrease — but
    only across points where the continuous QP actually converged. SLSQP can fail
    near the max-return corner (very low λ) and fall back to binary-greedy, which
    is not on the continuous frontier; those points are surfaced as
    `solver_used="binary_greedy"` and excluded from this monotonicity check.
    """
    req = EfficientFrontierRequest(
        anchor_projections=[AnchorProjectionDTO(**a) for a in _anchor_dtos()],
        budget_eur=40_000_000,
        risk_aversion_min=0.05,
        risk_aversion_max=5.0,
        sample_count=10,
    )
    out = compute_efficient_frontier(req)
    qp_points = [pt for pt in out["frontier"] if pt["solver_used"] == "mean_variance"]
    # Sanity: most points should solve cleanly; if SLSQP failed on every point we
    # have a deeper bug.
    assert len(qp_points) >= len(out["frontier"]) - 2
    stddevs = [pt["portfolio_stddev_pp"] for pt in qp_points]
    for i in range(1, len(stddevs)):
        assert stddevs[i] <= stddevs[i - 1] + 1e-6, (
            f"σ rose between λ={qp_points[i-1]['risk_aversion']:.3f} "
            f"and λ={qp_points[i]['risk_aversion']:.3f}"
        )


def test_efficient_frontier_exposes_solver_used_per_point():
    """Each frontier point must carry `solver_used` so frontends can flag anomalies."""
    req = EfficientFrontierRequest(
        anchor_projections=[AnchorProjectionDTO(**a) for a in _anchor_dtos()],
        budget_eur=40_000_000,
        sample_count=5,
    )
    out = compute_efficient_frontier(req)
    for pt in out["frontier"]:
        assert "solver_used" in pt
        assert pt["solver_used"] in {"mean_variance", "binary_greedy"}


def test_compute_efficient_frontier_empty_when_no_anchors():
    out = compute_efficient_frontier(
        EfficientFrontierRequest(
            sweep_payload={"results": [], "anchor_count": 0},
            budget_eur=1_000_000,
            sample_count=5,
        )
    )
    assert out["status"] == "empty"
    assert out["frontier"] == []


# ── Persistence ─────────────────────────────────────────────────────────────


def test_persistence_writes_artifact_to_run_dir(tmp_path, monkeypatch):
    # Build a fake run dir layout that mirrors the real one
    run_dir = tmp_path / "scenarios" / "test-city" / "runs" / "run-001"
    run_dir.mkdir(parents=True)

    # Monkeypatch RUN_REPOSITORY.resolve_run_paths to return our temp paths
    from types import SimpleNamespace

    def _fake_resolve(city_slug, run_ref):
        return SimpleNamespace(
            to_service_dict=lambda: {
                "cityName": "Test City",
                "citySlug": city_slug,
                "runRef": run_ref,
                "runDir": run_dir,
            }
        )

    monkeypatch.setattr(portfolio_service.RUN_REPOSITORY, "resolve_run_paths", _fake_resolve)

    req = PortfolioOptimizationRequest(
        anchor_projections=[AnchorProjectionDTO(**a) for a in _anchor_dtos()],
        budget_eur=40_000_000,
        solver="binary_greedy",
        persist_to_run=PersistTargetDTO(city_slug="test-city", run_ref="run-001"),
    )
    out = run_portfolio_optimization(req)

    artefact_path = Path(out["persisted_artifact"])
    assert artefact_path.exists()
    assert artefact_path.name == PORTFOLIO_ARTIFACT_FILENAME
    assert artefact_path.parent.name == "04_agentic"

    # The persisted file is a valid JSON envelope mirroring the response
    payload = json.loads(artefact_path.read_text(encoding="utf-8"))
    assert payload["status"] == "ok"
    assert payload["portfolio"]["solver_used"] == "binary_greedy"
    assert "config" in payload


def test_persistence_raises_when_run_dir_missing(tmp_path, monkeypatch):
    from types import SimpleNamespace

    nonexistent = tmp_path / "scenarios" / "ghost-city" / "runs" / "nope"

    def _fake_resolve(city_slug, run_ref):
        return SimpleNamespace(
            to_service_dict=lambda: {"runDir": nonexistent, "citySlug": city_slug, "runRef": run_ref}
        )

    monkeypatch.setattr(portfolio_service.RUN_REPOSITORY, "resolve_run_paths", _fake_resolve)

    req = PortfolioOptimizationRequest(
        anchor_projections=[AnchorProjectionDTO(**a) for a in _anchor_dtos()],
        budget_eur=40_000_000,
        persist_to_run=PersistTargetDTO(city_slug="ghost-city", run_ref="nope"),
    )
    with pytest.raises(FileNotFoundError):
        run_portfolio_optimization(req)


# ── FastAPI endpoints ───────────────────────────────────────────────────────


def test_optimize_endpoint_returns_200_with_anchor_projections():
    resp = client.post(
        "/api/v1/portfolio/optimize",
        json={
            "anchor_projections": _anchor_dtos(),
            "budget_eur": 40_000_000,
            "solver": "mean_variance",
            "risk_aversion": 0.5,
        },
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "ok"
    assert "portfolio" in data
    assert "weights" in data["portfolio"]
    assert len(data["portfolio"]["weights"]) == 3


def test_optimize_endpoint_returns_200_with_sweep_payload():
    resp = client.post(
        "/api/v1/portfolio/optimize",
        json={
            "sweep_payload": _sweep_envelope(),
            "budget_eur": 30_000_000,
            "solver": "binary_greedy",
        },
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["portfolio"]["solver_used"] == "binary_greedy"
    assert data["input_summary"]["source"] == "sweep_payload"


def test_optimize_endpoint_422_when_both_inputs_provided():
    resp = client.post(
        "/api/v1/portfolio/optimize",
        json={
            "anchor_projections": [_anchor_dtos()[0]],
            "sweep_payload": {"results": []},
            "budget_eur": 1_000_000,
        },
    )
    assert resp.status_code == 422


def test_optimize_endpoint_422_when_no_input_provided():
    resp = client.post(
        "/api/v1/portfolio/optimize",
        json={"budget_eur": 1_000_000},
    )
    assert resp.status_code == 422


def test_optimize_endpoint_422_when_budget_non_positive():
    resp = client.post(
        "/api/v1/portfolio/optimize",
        json={
            "anchor_projections": [_anchor_dtos()[0]],
            "budget_eur": 0,
        },
    )
    assert resp.status_code == 422


def test_optimize_endpoint_404_when_persist_target_missing(monkeypatch, tmp_path):
    """When persist_to_run points to a non-existent run, return 404."""
    from types import SimpleNamespace

    nonexistent = tmp_path / "scenarios" / "ghost" / "runs" / "nope"

    def _fake_resolve(city_slug, run_ref):
        return SimpleNamespace(
            to_service_dict=lambda: {"runDir": nonexistent, "citySlug": city_slug, "runRef": run_ref}
        )

    monkeypatch.setattr(portfolio_service.RUN_REPOSITORY, "resolve_run_paths", _fake_resolve)

    resp = client.post(
        "/api/v1/portfolio/optimize",
        json={
            "anchor_projections": _anchor_dtos(),
            "budget_eur": 40_000_000,
            "persist_to_run": {"city_slug": "ghost", "run_ref": "nope"},
        },
    )
    assert resp.status_code == 404
    assert "run_ref" in resp.json()["detail"].lower()


def test_efficient_frontier_endpoint_returns_200():
    resp = client.post(
        "/api/v1/portfolio/efficient-frontier",
        json={
            "anchor_projections": _anchor_dtos(),
            "budget_eur": 40_000_000,
            "sample_count": 7,
        },
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "ok"
    assert len(data["frontier"]) == 7
    # All points must carry the keys a cockpit chart needs
    for pt in data["frontier"]:
        assert {"risk_aversion", "expected_return_eur", "portfolio_stddev_pp", "weights"}.issubset(pt)


def test_efficient_frontier_endpoint_422_on_inverted_band():
    resp = client.post(
        "/api/v1/portfolio/efficient-frontier",
        json={
            "anchor_projections": _anchor_dtos(),
            "budget_eur": 40_000_000,
            "risk_aversion_min": 5.0,
            "risk_aversion_max": 0.1,
            "sample_count": 5,
        },
    )
    assert resp.status_code == 422
