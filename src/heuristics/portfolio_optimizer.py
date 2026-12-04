"""
Portfolio Optimizer (Roadmap 5.3) — Mean-Variance Capital Allocation.

Aggregates per-anchor business-case projections produced by
`sweep_multi_anchor` and solves a Markowitz mean-variance optimisation
to allocate a fixed capital budget across the candidate LAND
parcels / development sites (a portfolio "anchor" is one parcel or one
parcel assembly being considered for acquisition + development).

Inputs are intentionally permissive: every anchor (parcel) needs only an
acquisition+development cost estimate, an expected post-tax development
ROI, and a volatility (std dev of ROI). Both flow from the land DCF.
The volatility is read from `stochastic_metrics.roi_volatility_sigma`
when present, or derived from the P10/P90 spread (assuming a normal
distribution: σ ≈ (P90 − P10) / 2·1.2816) when only the percentiles
exist. Inter-anchor correlations are not estimated from the data — we
default to a tunable single-rho prior because pairwise correlation
matrices require shared scenario seeds across anchors (Phase 4 ran
anchors in isolation). This is documented and configurable.

Solver
------
QP minimization (closed-form via projected gradient when the problem is
small enough) of:

    minimise   λ · w'Σw  −  μ'w        (per-unit-capital expected return)
    subject to sum(capex_i · w_i) ≤ budget
               0 ≤ w_i ≤ 1
               w_i ∈ {0, 1} when allow_partial=False (greedy fallback)

We expose two solver modes:

  * `mean_variance`   — relaxed continuous weights in [0, 1]; QP solved
                         via scipy.optimize.minimize (SLSQP). Suitable
                         when fractional ownership / staged build-out
                         is acceptable.
  * `binary_greedy`   — picks integer subset by descending risk-adjusted
                         return (μ/σ) until the budget is exhausted.
                         Fast, no scipy dependency. Used as fallback if
                         the QP fails to converge.

Outputs include the optimal allocation weights, total expected portfolio
ROI, total portfolio variance, and a 95% confidence interval on
portfolio expected return. Anchors that the solver excluded are still
returned with weight = 0 so the caller can audit the decision.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Sequence

import numpy as np

from src.config.logger import get_logger

logger = get_logger("PortfolioOptimizer")


# Inter-anchor (inter-parcel) correlation prior. Land-development
# projects in one market are roughly correlated through interest-rate,
# absorption, and land-price macro factors but not through their
# parcel-specific entitlement risk (which is hyper-local). 0.25 is the
# calibrated default; override via PortfolioConfig.correlation_rho.
DEFAULT_CORRELATION_RHO = 0.25

# Z-score for a 95% two-sided confidence band on a normal distribution.
Z_95 = 1.9599639845400545

# Conversion factor between the (P90 − P10) spread of a normal and σ.
# P90 − P10 = 2 · z_80 · σ  with z_80 = 1.2815515655446004
P90_P10_TO_SIGMA = 1.0 / (2.0 * 1.2815515655446004)


@dataclass(frozen=True)
class AnchorProjection:
    """Compact financial profile of one anchor (land parcel / development
    site) for portfolio allocation."""

    run_ref: str
    expected_roi_pct: float            # post-tax development ROI, percentage points
    roi_sigma_pct: float               # std dev of post-tax development ROI, pp
    capex_eur: float                   # mid-point acquisition + development cost estimate
    label: str = ""

    def expected_return_eur(self) -> float:
        """Expected absolute Euro return at 100% allocation."""
        return self.capex_eur * (self.expected_roi_pct / 100.0)


@dataclass(frozen=True)
class PortfolioConfig:
    budget_eur: float                  # total capital available
    risk_aversion: float = 0.5          # λ in mean-variance objective
    correlation_rho: float = DEFAULT_CORRELATION_RHO
    solver: str = "mean_variance"       # "mean_variance" | "binary_greedy"
    allow_partial: bool = True          # only used by mean_variance
    confidence_z: float = Z_95


@dataclass
class PortfolioResult:
    weights: list[float]                # per-anchor weight in [0, 1]
    allocations_eur: list[float]        # capex × weight
    expected_portfolio_roi_pct: float   # weighted ROI
    portfolio_variance_pp2: float       # variance of portfolio ROI, pp²
    portfolio_stddev_pp: float          # std dev, pp
    expected_return_eur: float          # total Euro return
    return_ci_eur: tuple[float, float]  # 95% CI on Euro return
    selected_anchors: list[str]         # run_refs with weight > 0
    rejected_anchors: list[str]         # run_refs with weight == 0
    solver_used: str
    budget_utilization: float           # spent / budget
    diagnostics: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "weights": [round(w, 6) for w in self.weights],
            "allocations_eur": [round(a, 2) for a in self.allocations_eur],
            "expected_portfolio_roi_pct": round(self.expected_portfolio_roi_pct, 4),
            "portfolio_variance_pp2": round(self.portfolio_variance_pp2, 6),
            "portfolio_stddev_pp": round(self.portfolio_stddev_pp, 6),
            "expected_return_eur": round(self.expected_return_eur, 2),
            "return_ci_eur": [round(self.return_ci_eur[0], 2), round(self.return_ci_eur[1], 2)],
            "selected_anchors": list(self.selected_anchors),
            "rejected_anchors": list(self.rejected_anchors),
            "solver_used": self.solver_used,
            "budget_utilization": round(self.budget_utilization, 4),
            "diagnostics": dict(self.diagnostics),
        }


# ── Anchor projection extraction ────────────────────────────────────────────


def _derive_sigma(stochastic_metrics: dict[str, Any], expected_roi: float) -> float:
    """Best-effort std-dev of post-tax ROI in percentage points."""
    sigma = stochastic_metrics.get("roi_volatility_sigma")
    if sigma is not None:
        try:
            return max(0.0, float(sigma))
        except (TypeError, ValueError):
            pass
    p10 = stochastic_metrics.get("post_tax_roi_P10")
    p90 = stochastic_metrics.get("post_tax_roi_P90")
    if p10 is not None and p90 is not None:
        try:
            return max(0.0, float(float(p90) - float(p10)) * P90_P10_TO_SIGMA)
        except (TypeError, ValueError):
            pass
    # Conservative fallback: assume σ = 0.4 × |μ| for a non-zero expected return.
    return max(1.0, abs(expected_roi) * 0.4)


def anchor_projection_from_sweep_entry(entry: dict[str, Any]) -> AnchorProjection | None:
    """Construct an AnchorProjection from one entry of `sweep_multi_anchor.results`.

    Returns None when the entry is too incomplete to use (failed run,
    missing CAPEX, etc.). The caller is expected to filter these out.
    """
    if entry.get("status") in {"failed", "unknown", None}:
        return None
    run_ref = str(entry.get("run_ref") or "")
    registry = entry.get("registry") or {}
    if not isinstance(registry, dict):
        return None

    business_case = (
        registry.get("business_case")
        or registry.get("business_case_projection")
        or {}
    )
    if not isinstance(business_case, dict) or not business_case:
        return None

    summary = dict(business_case.get("summary", {}))
    financial = dict(business_case.get("financial_projection", {})) or dict(
        registry.get("financial_projection", {})
    )
    stochastic = dict(financial.get("stochastic_metrics", {}))

    capex = float(financial.get("projected_capex_eur", 0.0) or 0.0)
    if capex <= 0:
        return None

    expected_roi = float(
        summary.get("post_tax_roi_pct")
        or financial.get("post_tax_roi_pct")
        or 0.0
    )
    sigma = _derive_sigma(stochastic, expected_roi)

    return AnchorProjection(
        run_ref=run_ref,
        expected_roi_pct=expected_roi,
        roi_sigma_pct=sigma,
        capex_eur=capex,
        label=str(business_case.get("anchor_label") or registry.get("anchor_label") or run_ref),
    )


def projections_from_sweep_result(sweep_result: dict[str, Any]) -> list[AnchorProjection]:
    """Convert a `sweep_multi_anchor()` result envelope into a clean list."""
    out: list[AnchorProjection] = []
    for entry in sweep_result.get("results", []) or []:
        projection = anchor_projection_from_sweep_entry(entry)
        if projection is not None:
            out.append(projection)
    return out


# ── Covariance matrix ───────────────────────────────────────────────────────


def build_covariance_matrix(
    projections: Sequence[AnchorProjection],
    rho: float = DEFAULT_CORRELATION_RHO,
) -> np.ndarray:
    """Build Σ assuming a single off-diagonal correlation ρ.

    Σ_ii = σ_i²
    Σ_ij = ρ · σ_i · σ_j  for i ≠ j
    """
    n = len(projections)
    sigmas = np.array([p.roi_sigma_pct for p in projections], dtype=np.float64)
    cov = (rho * np.outer(sigmas, sigmas)).astype(np.float64)
    diag = sigmas ** 2
    np.fill_diagonal(cov, diag)
    return cov


# ── Solvers ─────────────────────────────────────────────────────────────────


def _solve_binary_greedy(
    projections: Sequence[AnchorProjection],
    config: PortfolioConfig,
) -> tuple[np.ndarray, str]:
    """Pick anchors by descending μ/σ until budget is exhausted."""
    n = len(projections)
    if n == 0:
        return np.zeros(0, dtype=np.float64), "binary_greedy"

    def score(p: AnchorProjection) -> float:
        sigma = max(p.roi_sigma_pct, 1e-6)
        return p.expected_roi_pct / sigma

    order = sorted(range(n), key=lambda i: score(projections[i]), reverse=True)
    weights = np.zeros(n, dtype=np.float64)
    spent = 0.0
    for idx in order:
        capex = projections[idx].capex_eur
        if spent + capex <= config.budget_eur + 1e-6:
            weights[idx] = 1.0
            spent += capex
    return weights, "binary_greedy"


def _solve_mean_variance(
    projections: Sequence[AnchorProjection],
    config: PortfolioConfig,
) -> tuple[np.ndarray, str]:
    """SLSQP-based continuous mean-variance allocation."""
    try:
        from scipy.optimize import minimize
    except Exception as exc:  # pragma: no cover — scipy is a hard dep
        logger.warning("scipy unavailable, falling back to binary greedy: %s", exc)
        return _solve_binary_greedy(projections, config)

    n = len(projections)
    if n == 0:
        return np.zeros(0, dtype=np.float64), "mean_variance"

    mu = np.array([p.expected_roi_pct for p in projections], dtype=np.float64)
    cov = build_covariance_matrix(projections, rho=config.correlation_rho)
    capex = np.array([p.capex_eur for p in projections], dtype=np.float64)

    def objective(w: np.ndarray) -> float:
        return float(config.risk_aversion * w @ cov @ w - mu @ w)

    def grad(w: np.ndarray) -> np.ndarray:
        return 2.0 * config.risk_aversion * (cov @ w) - mu

    constraints = [
        # Budget constraint: capex'w ≤ budget
        {"type": "ineq", "fun": lambda w: config.budget_eur - float(capex @ w),
         "jac": lambda w: -capex},
    ]
    bounds = [(0.0, 1.0)] * n
    # Warm-start: greedy solution, scaled to respect the budget.
    warm, _ = _solve_binary_greedy(projections, config)
    if not np.any(warm > 0):
        warm = np.ones(n) * min(1.0, config.budget_eur / max(float(capex.sum()), 1e-6))

    try:
        result = minimize(
            objective,
            warm,
            jac=grad,
            method="SLSQP",
            bounds=bounds,
            constraints=constraints,
            options={"maxiter": 200, "ftol": 1e-7},
        )
        if not result.success:
            logger.info(
                "SLSQP did not converge (%s); falling back to greedy.",
                result.message,
            )
            return _solve_binary_greedy(projections, config)
        weights = np.clip(result.x, 0.0, 1.0)
        return weights, "mean_variance"
    except Exception as exc:
        logger.warning("Mean-variance solver failed: %s. Falling back to greedy.", exc)
        return _solve_binary_greedy(projections, config)


# ── Public API ──────────────────────────────────────────────────────────────


def optimize_portfolio(
    projections: Sequence[AnchorProjection],
    config: PortfolioConfig,
) -> PortfolioResult:
    """Solve the multi-anchor portfolio allocation."""
    n = len(projections)
    if n == 0:
        return PortfolioResult(
            weights=[],
            allocations_eur=[],
            expected_portfolio_roi_pct=0.0,
            portfolio_variance_pp2=0.0,
            portfolio_stddev_pp=0.0,
            expected_return_eur=0.0,
            return_ci_eur=(0.0, 0.0),
            selected_anchors=[],
            rejected_anchors=[],
            solver_used=config.solver,
            budget_utilization=0.0,
            diagnostics={"reason": "no_projections"},
        )

    if config.budget_eur <= 0:
        raise ValueError("PortfolioConfig.budget_eur must be > 0")

    solver = config.solver.lower()
    if solver == "binary_greedy":
        weights, solver_used = _solve_binary_greedy(projections, config)
    elif solver == "mean_variance":
        weights, solver_used = _solve_mean_variance(projections, config)
    else:
        logger.warning("Unknown solver '%s', defaulting to mean_variance.", solver)
        weights, solver_used = _solve_mean_variance(projections, config)

    mu = np.array([p.expected_roi_pct for p in projections], dtype=np.float64)
    capex = np.array([p.capex_eur for p in projections], dtype=np.float64)
    cov = build_covariance_matrix(projections, rho=config.correlation_rho)

    allocations = (capex * weights).tolist()
    portfolio_capex = float(np.sum(capex * weights))
    if portfolio_capex > 0:
        # capital-weighted ROI
        portfolio_roi_pct = float((capex * weights * mu).sum() / portfolio_capex)
    else:
        portfolio_roi_pct = 0.0

    portfolio_variance = float(weights @ cov @ weights)
    portfolio_stddev = float(np.sqrt(max(0.0, portfolio_variance)))
    expected_return_eur = portfolio_capex * (portfolio_roi_pct / 100.0)

    # Translate ROI std-dev (in pp) into Euro return std-dev: σ_eur = capex · σ_pp / 100.
    eur_stddev = portfolio_capex * (portfolio_stddev / 100.0)
    ci_low = expected_return_eur - config.confidence_z * eur_stddev
    ci_high = expected_return_eur + config.confidence_z * eur_stddev

    selected = [p.run_ref for p, w in zip(projections, weights) if w > 1e-6]
    rejected = [p.run_ref for p, w in zip(projections, weights) if w <= 1e-6]

    return PortfolioResult(
        weights=weights.tolist(),
        allocations_eur=allocations,
        expected_portfolio_roi_pct=portfolio_roi_pct,
        portfolio_variance_pp2=portfolio_variance,
        portfolio_stddev_pp=portfolio_stddev,
        expected_return_eur=expected_return_eur,
        return_ci_eur=(ci_low, ci_high),
        selected_anchors=selected,
        rejected_anchors=rejected,
        solver_used=solver_used,
        budget_utilization=portfolio_capex / config.budget_eur if config.budget_eur > 0 else 0.0,
        diagnostics={
            "anchor_count": n,
            "correlation_rho": config.correlation_rho,
            "risk_aversion": config.risk_aversion,
            "per_anchor": [
                {
                    "run_ref": p.run_ref,
                    "label": p.label,
                    "expected_roi_pct": p.expected_roi_pct,
                    "roi_sigma_pct": p.roi_sigma_pct,
                    "capex_eur": p.capex_eur,
                    "weight": float(w),
                    "allocation_eur": float(p.capex_eur * w),
                }
                for p, w in zip(projections, weights)
            ],
        },
    )


def optimize_sweep_result(
    sweep_result: dict[str, Any],
    *,
    budget_eur: float,
    risk_aversion: float = 0.5,
    correlation_rho: float = DEFAULT_CORRELATION_RHO,
    solver: str = "mean_variance",
    allow_partial: bool = True,
) -> dict[str, Any]:
    """Convenience entry point: take a `sweep_multi_anchor` envelope and return
    a JSON-serialisable portfolio recommendation.

    Returns
    -------
    dict
        {
          "status": "ok" | "empty",
          "portfolio": <PortfolioResult.to_dict()>,
          "input_summary": { anchor_count, succeeded_count, ... }
        }
    """
    projections = projections_from_sweep_result(sweep_result)
    input_summary = {
        "anchor_count": int(sweep_result.get("anchor_count", 0) or 0),
        "succeeded_count": int(sweep_result.get("succeeded_count", 0) or 0),
        "failed_count": int(sweep_result.get("failed_count", 0) or 0),
        "projectable_anchor_count": len(projections),
    }
    if not projections:
        return {
            "status": "empty",
            "input_summary": input_summary,
            "portfolio": None,
            "reason": "no_projectable_anchors",
        }
    config = PortfolioConfig(
        budget_eur=budget_eur,
        risk_aversion=risk_aversion,
        correlation_rho=correlation_rho,
        solver=solver,
        allow_partial=allow_partial,
    )
    portfolio = optimize_portfolio(projections, config)
    return {
        "status": "ok",
        "input_summary": input_summary,
        "portfolio": portfolio.to_dict(),
    }
