"""Tests for the multi-anchor Portfolio Optimizer (roadmap 5.3)."""
from __future__ import annotations

import math

import pytest

from src.heuristics.portfolio_optimizer import (
    DEFAULT_CORRELATION_RHO,
    AnchorProjection,
    PortfolioConfig,
    Z_95,
    anchor_projection_from_sweep_entry,
    build_covariance_matrix,
    optimize_portfolio,
    optimize_sweep_result,
    projections_from_sweep_result,
)


def _make_projection(
    run_ref: str,
    roi: float,
    sigma: float,
    capex: float,
    label: str = "",
) -> AnchorProjection:
    return AnchorProjection(
        run_ref=run_ref,
        expected_roi_pct=roi,
        roi_sigma_pct=sigma,
        capex_eur=capex,
        label=label or run_ref,
    )


# ── Anchor extraction ──────────────────────────────────────────────────────


def test_anchor_projection_from_sweep_entry_basic():
    entry = {
        "run_ref": "run_alpha",
        "status": "completed",
        "registry": {
            "anchor_label": "CityK",
            "business_case": {
                "summary": {"post_tax_roi_pct": 14.5},
                "financial_projection": {
                    "projected_capex_eur": 20_000_000,
                    "stochastic_metrics": {
                        "roi_volatility_sigma": 4.2,
                        "post_tax_roi_P10": 8.0,
                        "post_tax_roi_P90": 21.0,
                    },
                },
            },
        },
    }
    p = anchor_projection_from_sweep_entry(entry)
    assert p is not None
    assert p.run_ref == "run_alpha"
    assert p.label == "CityK"
    assert p.expected_roi_pct == pytest.approx(14.5)
    # Should prefer explicit sigma over derived
    assert p.roi_sigma_pct == pytest.approx(4.2)
    assert p.capex_eur == 20_000_000


def test_anchor_projection_derives_sigma_from_p10_p90():
    entry = {
        "run_ref": "run_beta",
        "status": "completed",
        "registry": {
            "business_case": {
                "summary": {"post_tax_roi_pct": 12.0},
                "financial_projection": {
                    "projected_capex_eur": 10_000_000,
                    "stochastic_metrics": {
                        "post_tax_roi_P10": 7.0,
                        "post_tax_roi_P90": 17.0,
                    },
                },
            },
        },
    }
    p = anchor_projection_from_sweep_entry(entry)
    assert p is not None
    # (17 - 7) / (2 * 1.2815) ≈ 3.9
    assert p.roi_sigma_pct == pytest.approx(3.9, abs=0.05)


def test_anchor_projection_returns_none_for_failed_run():
    entry = {"run_ref": "x", "status": "failed", "registry": None}
    assert anchor_projection_from_sweep_entry(entry) is None


def test_anchor_projection_returns_none_for_zero_capex():
    entry = {
        "run_ref": "z",
        "status": "completed",
        "registry": {
            "business_case": {
                "summary": {"post_tax_roi_pct": 10.0},
                "financial_projection": {"projected_capex_eur": 0},
            },
        },
    }
    assert anchor_projection_from_sweep_entry(entry) is None


def test_projections_from_sweep_skips_invalid_entries():
    sweep_result = {
        "anchor_count": 3,
        "succeeded_count": 2,
        "failed_count": 1,
        "results": [
            {"run_ref": "a", "status": "failed", "registry": None},
            {
                "run_ref": "b",
                "status": "completed",
                "registry": {
                    "business_case": {
                        "summary": {"post_tax_roi_pct": 12.0},
                        "financial_projection": {
                            "projected_capex_eur": 5_000_000,
                            "stochastic_metrics": {"roi_volatility_sigma": 3.0},
                        },
                    },
                },
            },
            {
                "run_ref": "c",
                "status": "completed",
                "registry": {
                    "business_case": {
                        "summary": {"post_tax_roi_pct": 15.0},
                        "financial_projection": {
                            "projected_capex_eur": 10_000_000,
                            "stochastic_metrics": {"roi_volatility_sigma": 5.0},
                        },
                    },
                },
            },
        ],
    }
    projections = projections_from_sweep_result(sweep_result)
    assert [p.run_ref for p in projections] == ["b", "c"]


# ── Covariance ─────────────────────────────────────────────────────────────


def test_covariance_matrix_uses_rho():
    projections = [
        _make_projection("a", 10, 4, 1e6),
        _make_projection("b", 15, 6, 1e6),
    ]
    cov = build_covariance_matrix(projections, rho=0.3)
    assert cov.shape == (2, 2)
    assert cov[0, 0] == pytest.approx(16.0)
    assert cov[1, 1] == pytest.approx(36.0)
    # Off-diagonal: 0.3 * 4 * 6 = 7.2
    assert cov[0, 1] == pytest.approx(7.2)
    assert cov[1, 0] == pytest.approx(7.2)


# ── Solver behavior ────────────────────────────────────────────────────────


def test_binary_greedy_picks_high_sharpe_until_budget_exhausted():
    projections = [
        _make_projection("a", roi=14, sigma=5, capex=25_000_000),
        _make_projection("b", roi=22, sigma=10, capex=18_000_000),
        _make_projection("c", roi=8, sigma=2, capex=12_000_000),  # highest μ/σ = 4
    ]
    result = optimize_portfolio(
        projections,
        PortfolioConfig(budget_eur=40_000_000, solver="binary_greedy"),
    )
    # c (sharpe=4) selected first; then a (sharpe=2.8) fits; b (sharpe=2.2) excluded
    assert result.weights == [1.0, 0.0, 1.0]
    assert "b" in result.rejected_anchors
    assert result.solver_used == "binary_greedy"


def test_binary_greedy_respects_budget():
    projections = [
        _make_projection("a", roi=20, sigma=5, capex=30_000_000),
        _make_projection("b", roi=10, sigma=2, capex=15_000_000),
    ]
    result = optimize_portfolio(
        projections,
        PortfolioConfig(budget_eur=20_000_000, solver="binary_greedy"),
    )
    # a does not fit; b does fit alone
    assert result.weights == [0.0, 1.0]
    assert result.budget_utilization == pytest.approx(0.75)


def test_empty_projections_returns_zero_envelope():
    result = optimize_portfolio([], PortfolioConfig(budget_eur=10_000_000))
    assert result.weights == []
    assert result.expected_return_eur == 0.0
    assert result.return_ci_eur == (0.0, 0.0)
    assert result.diagnostics["reason"] == "no_projections"


def test_mean_variance_lowers_weight_on_high_variance_anchor():
    """High-σ anchors should receive less weight than their μ alone would warrant."""
    projections = [
        _make_projection("a", roi=14, sigma=5, capex=25_000_000),
        _make_projection("b", roi=22, sigma=10, capex=18_000_000),
        _make_projection("c", roi=8, sigma=2, capex=12_000_000),
    ]
    result = optimize_portfolio(
        projections,
        PortfolioConfig(
            budget_eur=40_000_000,
            risk_aversion=0.5,
            solver="mean_variance",
        ),
    )
    # weight on b (high variance) should be strictly less than weight on c (low variance)
    weights = dict(zip(["a", "b", "c"], result.weights))
    assert weights["b"] < weights["c"]


def test_zero_budget_raises():
    with pytest.raises(ValueError):
        optimize_portfolio(
            [_make_projection("a", 10, 4, 1_000_000)],
            PortfolioConfig(budget_eur=0.0),
        )


def test_optimize_sweep_result_full_path():
    sweep_result = {
        "anchor_count": 2,
        "succeeded_count": 2,
        "failed_count": 0,
        "results": [
            {
                "run_ref": "a",
                "status": "completed",
                "registry": {
                    "business_case": {
                        "summary": {"post_tax_roi_pct": 14},
                        "financial_projection": {
                            "projected_capex_eur": 10_000_000,
                            "stochastic_metrics": {"roi_volatility_sigma": 4.0},
                        },
                    },
                },
            },
            {
                "run_ref": "b",
                "status": "completed",
                "registry": {
                    "business_case": {
                        "summary": {"post_tax_roi_pct": 8},
                        "financial_projection": {
                            "projected_capex_eur": 6_000_000,
                            "stochastic_metrics": {"roi_volatility_sigma": 2.0},
                        },
                    },
                },
            },
        ],
    }
    out = optimize_sweep_result(sweep_result, budget_eur=20_000_000, solver="binary_greedy")
    assert out["status"] == "ok"
    assert out["input_summary"]["projectable_anchor_count"] == 2
    assert out["portfolio"]["solver_used"] == "binary_greedy"
    assert "expected_portfolio_roi_pct" in out["portfolio"]


def test_optimize_sweep_result_empty_input():
    out = optimize_sweep_result(
        {"anchor_count": 0, "results": []},
        budget_eur=10_000_000,
    )
    assert out["status"] == "empty"
    assert out["portfolio"] is None


def test_confidence_interval_width_grows_with_stddev():
    high_vol = [_make_projection("a", roi=10, sigma=10, capex=1_000_000)]
    low_vol = [_make_projection("a", roi=10, sigma=1, capex=1_000_000)]
    high_result = optimize_portfolio(
        high_vol,
        PortfolioConfig(budget_eur=1_000_000, solver="binary_greedy"),
    )
    low_result = optimize_portfolio(
        low_vol,
        PortfolioConfig(budget_eur=1_000_000, solver="binary_greedy"),
    )
    high_width = high_result.return_ci_eur[1] - high_result.return_ci_eur[0]
    low_width = low_result.return_ci_eur[1] - low_result.return_ci_eur[0]
    assert high_width > low_width
    # The 95% interval half-width should be Z_95 · capex · σ / 100 = 1.96 * 1e6 * 10/100 = 196000.
    assert math.isclose(high_width / 2, Z_95 * 1_000_000 * 10 / 100, rel_tol=1e-3)


def test_default_rho_used_when_unspecified():
    projections = [
        _make_projection("a", roi=10, sigma=4, capex=1e6),
        _make_projection("b", roi=10, sigma=4, capex=1e6),
    ]
    cov_default = build_covariance_matrix(projections)
    cov_explicit = build_covariance_matrix(projections, rho=DEFAULT_CORRELATION_RHO)
    assert (cov_default == cov_explicit).all()
