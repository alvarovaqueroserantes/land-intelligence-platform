"""Portfolio Optimization API service (roadmap 5.3 — Step 5).

Adapts the pure-logic optimizer in `src.heuristics.portfolio_optimizer` to the
FastAPI surface. This module owns:

- Request / response Pydantic models (DTOs)
- The two service functions backing `POST /api/portfolio/optimize` and
  `POST /api/portfolio/efficient-frontier`
- Adapters that translate either a `sweep_multi_anchor` envelope OR an
  explicit list of `AnchorProjectionDTO`s into the optimizer's internal
  `AnchorProjection` dataclass
- Optional run-directory persistence (`portfolio_optimization.json`)

Design notes:
- This module is intentionally thin — all business logic lives in the
  optimizer library. The API surface only handles DTO mapping, validation,
  and persistence. That keeps the library library-shaped and reusable
  outside HTTP contexts (CLI, MCP, notebooks).
- Persistence uses the same `RUN_REPOSITORY.resolve_run_paths` pattern as
  the rest of the API so artefacts land where the dashboard expects them.
- Default solver is `mean_variance` — the Markowitz QP. The binary-greedy
  fallback is exposed via the `solver` field for situations where a
  caller needs integer (build/skip) decisions.

References:
- [[project-tribunal-ensemble-consensus]] — sibling capability that
  motivates portfolio optimisation as a tribunal *successor* (per-run
  verdicts become portfolio constituents).
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field, model_validator

from src.api.service import RUN_REPOSITORY
from src.config.logger import get_logger
from src.heuristics.portfolio_optimizer import (
    DEFAULT_CORRELATION_RHO,
    AnchorProjection,
    PortfolioConfig,
    anchor_projection_from_sweep_entry,
    optimize_portfolio,
    projections_from_sweep_result,
)

logger = get_logger("PortfolioService")


# ── DTOs ────────────────────────────────────────────────────────────────────


class AnchorProjectionDTO(BaseModel):
    """Direct anchor projection input.

    The caller provides the financial profile per anchor explicitly,
    bypassing the registry-extraction shape. This is the form a frontend
    (`/portfolio` page) most often submits.
    """

    run_ref: str = Field(..., description="Stable per-anchor identifier")
    expected_roi_pct: float = Field(..., description="Mean post-tax ROI in percentage points")
    roi_sigma_pct: float = Field(..., ge=0.0, description="Std dev of post-tax ROI in pp")
    capex_eur: float = Field(..., gt=0.0, description="Mid-point CAPEX in euros")
    label: str = Field("", description="Optional human-readable label")


class PersistTargetDTO(BaseModel):
    """Where to persist the artefact, if at all."""

    city_slug: str = Field(..., description="Scenario / city slug")
    run_ref: str = Field(..., description="Run reference inside that scenario")


class PortfolioOptimizationRequest(BaseModel):
    """Request body for `POST /api/portfolio/optimize`.

    Exactly one of `sweep_payload` and `anchor_projections` must be set.
    """

    sweep_payload: dict[str, Any] | None = Field(
        None,
        description="Full envelope returned by `land_intel_agent.sweep_multi_anchor`",
    )
    anchor_projections: list[AnchorProjectionDTO] | None = Field(
        None,
        description="Explicit per-anchor projections (alternative to sweep_payload)",
    )

    budget_eur: float = Field(..., gt=0.0, description="Total capital budget")
    risk_aversion: float = Field(
        0.5, ge=0.0, description="λ in mean-variance objective; higher = more risk-averse"
    )
    correlation_rho: float = Field(
        DEFAULT_CORRELATION_RHO,
        ge=-1.0, le=1.0,
        description="Single off-diagonal correlation prior between anchors",
    )
    solver: Literal["mean_variance", "binary_greedy"] = Field(
        "mean_variance",
        description="Optimisation algorithm",
    )
    allow_partial: bool = Field(
        True,
        description="When solver=mean_variance, allow fractional anchor weights",
    )
    persist_to_run: PersistTargetDTO | None = Field(
        None,
        description="When set, write the result to <run_dir>/04_agentic/portfolio_optimization.json",
    )

    @model_validator(mode="after")
    def _exactly_one_input(self) -> "PortfolioOptimizationRequest":
        present = sum(
            1 for x in (self.sweep_payload, self.anchor_projections) if x
        )
        if present != 1:
            raise ValueError(
                "Exactly one of `sweep_payload` or `anchor_projections` must be provided."
            )
        return self


class EfficientFrontierRequest(BaseModel):
    """Request body for `POST /api/portfolio/efficient-frontier`.

    Sweeps `risk_aversion` across a calibrated band and returns the (σ, μ)
    curve plus per-point allocations. Useful for the cockpit chart.
    """

    sweep_payload: dict[str, Any] | None = None
    anchor_projections: list[AnchorProjectionDTO] | None = None

    budget_eur: float = Field(..., gt=0.0)
    correlation_rho: float = Field(DEFAULT_CORRELATION_RHO, ge=-1.0, le=1.0)

    risk_aversion_min: float = Field(0.05, gt=0.0)
    risk_aversion_max: float = Field(5.0, gt=0.0)
    sample_count: int = Field(20, ge=2, le=200)

    @model_validator(mode="after")
    def _validate(self) -> "EfficientFrontierRequest":
        present = sum(1 for x in (self.sweep_payload, self.anchor_projections) if x)
        if present != 1:
            raise ValueError(
                "Exactly one of `sweep_payload` or `anchor_projections` must be provided."
            )
        if self.risk_aversion_max <= self.risk_aversion_min:
            raise ValueError("`risk_aversion_max` must be strictly greater than `risk_aversion_min`.")
        return self


# ── Adapter ─────────────────────────────────────────────────────────────────


def _projection_from_dto(dto: AnchorProjectionDTO) -> AnchorProjection:
    return AnchorProjection(
        run_ref=dto.run_ref,
        expected_roi_pct=float(dto.expected_roi_pct),
        roi_sigma_pct=float(dto.roi_sigma_pct),
        capex_eur=float(dto.capex_eur),
        label=dto.label or dto.run_ref,
    )


def _projections_from_request(
    *,
    sweep_payload: dict[str, Any] | None,
    anchor_projections: list[AnchorProjectionDTO] | None,
) -> tuple[list[AnchorProjection], dict[str, Any]]:
    """Translate request inputs into a list of `AnchorProjection` objects and
    a `input_summary` block that the response surfaces back to the caller.

    Raises `ValueError` when both inputs are missing or both present (also
    enforced by the Pydantic model validator, but kept here as a defensive
    invariant so the function can be called from non-HTTP contexts).
    """
    if sweep_payload is not None and anchor_projections:
        raise ValueError("Provide either sweep_payload or anchor_projections, not both.")
    if sweep_payload is None and not anchor_projections:
        raise ValueError("Either sweep_payload or anchor_projections is required.")

    if sweep_payload is not None:
        projections = projections_from_sweep_result(sweep_payload)
        summary = {
            "source": "sweep_payload",
            "anchor_count": int(sweep_payload.get("anchor_count", 0) or 0),
            "succeeded_count": int(sweep_payload.get("succeeded_count", 0) or 0),
            "failed_count": int(sweep_payload.get("failed_count", 0) or 0),
            "projectable_anchor_count": len(projections),
        }
        return projections, summary

    # anchor_projections path
    projections = [_projection_from_dto(p) for p in (anchor_projections or [])]
    summary = {
        "source": "anchor_projections",
        "anchor_count": len(projections),
        "projectable_anchor_count": len(projections),
    }
    return projections, summary


# ── Persistence ─────────────────────────────────────────────────────────────


PORTFOLIO_ARTIFACT_FILENAME = "portfolio_optimization.json"


def _persist_portfolio_artifact(
    *,
    target: PersistTargetDTO,
    payload: dict[str, Any],
) -> str:
    """Write the artefact to `<run_dir>/04_agentic/portfolio_optimization.json`.

    Returns the absolute path as a string. Raises FileNotFoundError when
    the target run directory cannot be resolved (the caller — the FastAPI
    handler — translates that into a 404).
    """
    paths = RUN_REPOSITORY.resolve_run_paths(target.city_slug, target.run_ref).to_service_dict()
    run_dir = paths.get("runDir")
    if not isinstance(run_dir, Path):
        run_dir = Path(str(run_dir))
    if not run_dir or not run_dir.exists():
        raise FileNotFoundError(
            f"Run directory does not exist for city_slug={target.city_slug!r}, "
            f"run_ref={target.run_ref!r}: {run_dir}"
        )
    agentic_dir = run_dir / "04_agentic"
    agentic_dir.mkdir(parents=True, exist_ok=True)
    artefact_path = agentic_dir / PORTFOLIO_ARTIFACT_FILENAME
    artefact_path.write_text(
        json.dumps(payload, indent=2, default=str, sort_keys=True),
        encoding="utf-8",
    )
    logger.info(
        "Portfolio optimisation artefact persisted to %s (anchors=%d, budget=€%.0f)",
        artefact_path,
        payload.get("input_summary", {}).get("projectable_anchor_count", 0),
        payload.get("portfolio", {}).get("expected_return_eur", 0.0) or 0.0,
    )
    return str(artefact_path.resolve())


# ── Service functions ──────────────────────────────────────────────────────


def run_portfolio_optimization(request: PortfolioOptimizationRequest) -> dict[str, Any]:
    """Service function backing `POST /api/portfolio/optimize`."""
    projections, input_summary = _projections_from_request(
        sweep_payload=request.sweep_payload,
        anchor_projections=request.anchor_projections,
    )

    if not projections:
        return {
            "status": "empty",
            "reason": "no_projectable_anchors",
            "input_summary": input_summary,
            "portfolio": None,
            "persisted_artifact": None,
        }

    config = PortfolioConfig(
        budget_eur=float(request.budget_eur),
        risk_aversion=float(request.risk_aversion),
        correlation_rho=float(request.correlation_rho),
        solver=str(request.solver),
        allow_partial=bool(request.allow_partial),
    )
    result = optimize_portfolio(projections, config)
    payload = {
        "status": "ok",
        "input_summary": input_summary,
        "portfolio": result.to_dict(),
        "config": {
            "budget_eur": config.budget_eur,
            "risk_aversion": config.risk_aversion,
            "correlation_rho": config.correlation_rho,
            "solver": config.solver,
            "allow_partial": config.allow_partial,
        },
    }

    persisted_path: str | None = None
    if request.persist_to_run is not None:
        persisted_path = _persist_portfolio_artifact(
            target=request.persist_to_run,
            payload=payload,
        )
    payload["persisted_artifact"] = persisted_path
    return payload


def compute_efficient_frontier(request: EfficientFrontierRequest) -> dict[str, Any]:
    """Service function backing `POST /api/portfolio/efficient-frontier`.

    Sweeps `risk_aversion ∈ [min, max]` on a geometric grid (so the bend
    of the frontier is well-sampled in the high-curvature low-aversion
    region). Each grid point runs the mean-variance solver and reports
    portfolio σ vs μ.
    """
    projections, input_summary = _projections_from_request(
        sweep_payload=request.sweep_payload,
        anchor_projections=request.anchor_projections,
    )

    if not projections:
        return {
            "status": "empty",
            "reason": "no_projectable_anchors",
            "input_summary": input_summary,
            "frontier": [],
        }

    # Geometric grid — picks up the high-curvature elbow of the frontier
    # where most of the interesting variation lives.
    lo = float(request.risk_aversion_min)
    hi = float(request.risk_aversion_max)
    n = int(request.sample_count)
    # Use log-spaced grid; lo and hi are both > 0 by Pydantic validation.
    import math
    log_lo = math.log(lo)
    log_hi = math.log(hi)
    if n == 1:
        grid = [lo]
    else:
        grid = [math.exp(log_lo + (log_hi - log_lo) * i / (n - 1)) for i in range(n)]

    points: list[dict[str, Any]] = []
    for risk_aversion in grid:
        config = PortfolioConfig(
            budget_eur=float(request.budget_eur),
            risk_aversion=float(risk_aversion),
            correlation_rho=float(request.correlation_rho),
            solver="mean_variance",
            allow_partial=True,
        )
        result = optimize_portfolio(projections, config)
        points.append({
            "risk_aversion": round(float(risk_aversion), 6),
            "expected_portfolio_roi_pct": round(result.expected_portfolio_roi_pct, 4),
            "expected_return_eur": round(result.expected_return_eur, 2),
            "portfolio_stddev_pp": round(result.portfolio_stddev_pp, 6),
            "return_ci_eur": [
                round(result.return_ci_eur[0], 2),
                round(result.return_ci_eur[1], 2),
            ],
            "budget_utilization": round(result.budget_utilization, 4),
            "weights": [round(w, 6) for w in result.weights],
            "selected_anchor_count": len(result.selected_anchors),
            # SLSQP can fail to converge at very low risk_aversion (high gradient,
            # near-corner solutions); the library then falls back to a binary
            # greedy heuristic that is not on the continuous efficient frontier.
            # Surface this so the frontend can mark anomalous points distinctly
            # and skip them when drawing the smooth curve.
            "solver_used": str(result.solver_used),
        })

    return {
        "status": "ok",
        "input_summary": input_summary,
        "frontier": points,
        "anchors": [
            {"run_ref": p.run_ref, "label": p.label, "capex_eur": p.capex_eur}
            for p in projections
        ],
    }
