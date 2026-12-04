"""
Monte Carlo risk engines for Platform LandIntel financial validation.

This module exposes two layers:
- `StochasticRiskEngine`: lightweight vectorized hot-loop evaluator used inside ALNS.
- `MonteCarloSensitivityEngine`: run-level post-optimization stress test that writes
  `sensitivity_pareto.json` for the final land-development business case.

Land semantics of the stochastic channels (the numeric harness is the
domain-neutral simulation engine, re-pointed at land inputs):
  • capex          → land acquisition + development (construction) cost
  • revenue        → realised GDV / sales absorption
  • opex           → selling + holding + finance cost
  • absorption     → parcel area / absorption-rate realisation
  • rezoning_upside → rezoning-uplift / development-incentive upside
"""
from __future__ import annotations

import json
import os
from typing import Any

import numpy as np

from src.config.logger import get_logger
from src.config.runtime import RunContext, build_legacy_run_context
from src.config.settings import read_json_file

logger = get_logger("MonteCarloEngine")


def volatilities_from_confidence(avg_confidence: float) -> dict[str, float]:
    """Map average LandIntel parcel confidence to Monte Carlo volatility params.

    The returned channel keys (``capex_variance`` / ``revenue_variance`` /
    ``opex_variance`` / ``value_variance`` / ``rezoning_upside_variance``)
    map, for land, to acquisition+development cost, GDV/sales,
    selling/holding cost, area/absorption realisation, and rezoning-uplift
    risk respectively.

    Implements Conformal Prediction scaling: high evidence quality → tight bands,
    low evidence quality (lack of web data) → wide bands that expand P10/P90 spread
    and make the Risk Agent's causal chains more credible.

    Confidence bands:
      ≥ 0.80  — web-verified sources  → tight volatility
      0.50–0.80 — partial evidence    → baseline (existing defaults)
      ≤ 0.39  — no web evidence       → exploded volatility (0-shot hallucination risk)
    """
    c = float(max(0.0, min(1.0, avg_confidence)))

    tight = {"capex_variance": 0.10, "revenue_variance": 0.10, "opex_variance": 0.08,
             "value_variance": 0.05, "rezoning_upside_variance": 0.20}
    medium = {"capex_variance": 0.15, "revenue_variance": 0.18, "opex_variance": 0.12,
              "value_variance": 0.10, "rezoning_upside_variance": 0.30}
    wide = {"capex_variance": 0.30, "revenue_variance": 0.35, "opex_variance": 0.25,
            "value_variance": 0.40, "rezoning_upside_variance": 0.45}

    if c >= 0.80:
        return dict(tight)
    if c <= 0.39:
        return dict(wide)
    if c >= 0.50:
        t = (c - 0.50) / 0.30
        return {k: round(medium[k] + t * (tight[k] - medium[k]), 4) for k in medium}
    t = (c - 0.39) / 0.11
    return {k: round(wide[k] + t * (medium[k] - wide[k]), 4) for k in medium}


class StochasticRiskEngine:
    """Vectorized stochastic evaluator for the ALNS hot-loop objective scoring."""

    # Baseline volatilities used when no confidence information is available
    _BASELINE_VOLATILITIES = {
        "capex": 0.20,
        "energy": 0.15,
        "absorption": 0.10,
        "rezoning_upside": 0.30,
    }

    def __init__(
        self,
        samples: int = 200,
        risk_aversion_alpha: float = 1.2,
        seed: int = 42,
        confidence: float | None = None,
    ):
        self.samples = max(8, int(samples))
        self.alpha = float(risk_aversion_alpha)
        self.seed = int(seed)
        if confidence is not None:
            scaled = volatilities_from_confidence(float(confidence))
            self.volatilities = {
                "capex": scaled["capex_variance"],
                "energy": scaled["revenue_variance"],
                "absorption": scaled["value_variance"],
                "rezoning_upside": scaled["rezoning_upside_variance"],
            }
        else:
            self.volatilities = dict(self._BASELINE_VOLATILITIES)
        rng = np.random.default_rng(self.seed)
        self.noise_capex = np.clip(rng.normal(1.0, self.volatilities["capex"], self.samples), 0.25, 3.0).astype(
            np.float32
        )
        self.noise_energy = np.clip(rng.normal(1.0, self.volatilities["energy"], self.samples), 0.25, 3.0).astype(
            np.float32
        )
        self.noise_absorption = np.clip(rng.normal(1.0, self.volatilities["absorption"], self.samples), 0.10, 2.0).astype(
            np.float32
        )
        self.noise_rezoning_upside = np.clip(rng.normal(1.0, self.volatilities["rezoning_upside"], self.samples), 0.10, 3.0).astype(
            np.float32
        )

    def evaluate_rar(self, metrics: dict[str, Any]) -> tuple[float, dict[str, Any]]:
        """Return the risk-adjusted (uplift-aware) score plus summary statistics.

        ``metrics`` carries the per-candidate land development NPV bundle
        (acquisition+development cost, GDV/sales, selling/holding cost,
        rezoning-uplift upside). The metric keys are kept stable so the
        ALNS objective contract is unchanged (full rewrite deferred)."""
        npv_capex = float(metrics.get("npv_capex", 0.0) or 0.0)
        npv_revenue = float(metrics.get("npv_revenue", 0.0) or 0.0)
        npv_opex = float(metrics.get("npv_opex", 0.0) or 0.0)
        npv_heat_savings = float(metrics.get("npv_heat_savings", 0.0) or 0.0)
        npv_gateway_bonus = float(metrics.get("npv_gateway_bonus", 0.0) or 0.0)
        npv_rezoning_upside_units = float(metrics.get("npv_rezoning_upside_units", 0.0) or 0.0)
        npv_rezoning_upside_eur = metrics.get("npv_rezoning_upside_eur")
        rezoning_unit_price_eur = float(metrics.get("rezoning_unit_price_eur", 0.0) or 0.0)
        applied_tax = float(metrics.get("applied_tax", 0.24) or 0.24)
        w_roi = float(metrics.get("w_roi", 0.7) or 0.7)
        w_opex = float(metrics.get("w_opex", 0.3) or 0.3)

        capex_v = np.maximum(npv_capex * self.noise_capex, 1e-6)
        revenue_v = np.maximum(npv_revenue * self.noise_energy * self.noise_absorption, 0.0)
        opex_v = np.maximum(npv_opex * self.noise_absorption, 0.0)
        heat_sav_v = np.maximum(npv_heat_savings * self.noise_energy, 0.0)
        gateway_bonus_v = np.maximum(npv_gateway_bonus * self.noise_absorption, 0.0)
        if npv_rezoning_upside_eur is not None:
            rezoning_upside_v = float(npv_rezoning_upside_eur) * self.noise_rezoning_upside
        else:
            rezoning_upside_v = (npv_rezoning_upside_units * rezoning_unit_price_eur) * self.noise_rezoning_upside

        net_profit_v = revenue_v - opex_v + heat_sav_v + gateway_bonus_v + rezoning_upside_v
        roi_v = (net_profit_v / capex_v) * 100.0
        post_tax_profit_v = np.where(net_profit_v > 0.0, net_profit_v * (1.0 - applied_tax), net_profit_v)
        post_tax_roi_v = (post_tax_profit_v / capex_v) * 100.0
        composite_v = (w_roi * post_tax_roi_v) + (w_opex * roi_v)

        mu_score = float(np.mean(composite_v))
        sigma_score = float(np.std(composite_v))
        rar_score = float(mu_score - (self.alpha * sigma_score))

        stats = {
            "terminal_site_value": float(metrics.get("terminal_site_value", 0.0) or 0.0),
            "terminal_secondary_use_ratio": float(metrics.get("terminal_secondary_use_ratio", 0.0) or 0.0),
            "npv_projected_capex_eur": float(np.mean(capex_v)),
            "npv_projected_opex_eur": float(np.mean(opex_v)),
            "npv_projected_revenue_eur": float(np.mean(revenue_v)),
            "npv_rezoning_upside_eur": float(np.mean(rezoning_upside_v)),
            "net_rezoning_upside_units": float(npv_rezoning_upside_units),
            "npv_net_profit_eur": float(np.mean(net_profit_v)),
            "npv_roi_pct": float(np.mean(roi_v)),
            "npv_post_tax_profit_eur": float(np.mean(post_tax_profit_v)),
            "npv_post_tax_roi_pct": float(np.mean(post_tax_roi_v)),
            "stochastic_metrics": {
                "post_tax_roi_P10": float(np.percentile(post_tax_roi_v, 10)),
                "post_tax_roi_P50": float(np.percentile(post_tax_roi_v, 50)),
                "post_tax_roi_P90": float(np.percentile(post_tax_roi_v, 90)),
                "capex_P10_optimistic": float(np.percentile(capex_v, 10)),
                "capex_P90_pessimistic": float(np.percentile(capex_v, 90)),
                "rezoning_upside_P10": float(np.percentile(rezoning_upside_v, 10)),
                "rezoning_upside_P90": float(np.percentile(rezoning_upside_v, 90)),
                "rar_score": rar_score,
                "risk_alpha": float(self.alpha),
                "roi_volatility_sigma": sigma_score,
                "simulations_run": int(self.samples),
            },
        }
        return rar_score, stats


class MonteCarloSensitivityEngine:
    """Run-level sensitivity engine writing P10/P50/P90 risk frontier artefacts."""

    # Default volatilities (confidence-neutral baseline)
    _DEFAULT_VOLATILITY = {
        "capex_variance": 0.15,
        "revenue_variance": 0.18,
        "opex_variance": 0.12,
        "value_variance": 0.10,
        "rezoning_upside_variance": 0.30,
    }

    @staticmethod
    def volatilities_from_confidence(avg_confidence: float) -> dict[str, float]:
        """Delegates to the module-level volatilities_from_confidence() function."""
        return volatilities_from_confidence(avg_confidence)

    def __init__(self, run_context: RunContext | None = None, simulations: int = 10000):
        self.run_context = run_context or build_legacy_run_context()
        self.simulations = max(16, int(simulations))
        self.master_plan_path = self.run_context.processed_dir / "site_selection_master_plan.json"
        self.output_path = self.run_context.processed_dir / "sensitivity_pareto.json"
        self.volatility = dict(self._DEFAULT_VOLATILITY)

    @staticmethod
    def _extract_baseline(master_plan: dict[str, Any]) -> dict[str, float]:
        projection = dict(master_plan.get("financial_projection", {}))
        return {
            "total_site_value": float(projection.get("total_site_value", 0.0) or 0.0),
            "projected_capex_eur": float(projection.get("projected_capex_eur", 0.0) or 0.0),
            "projected_opex_eur": float(projection.get("projected_opex_eur", 0.0) or 0.0),
            "projected_revenue_eur": float(projection.get("projected_revenue_eur", 0.0) or 0.0),
            "net_profit_eur": float(projection.get("net_profit_eur", 0.0) or 0.0),
            "post_tax_profit_eur": float(projection.get("post_tax_profit_eur", projection.get("net_profit_eur", 0.0)) or 0.0),
            "roi_pct": float(projection.get("roi_pct", 0.0) or 0.0),
            "post_tax_roi_pct": float(projection.get("post_tax_roi_pct", projection.get("roi_pct", 0.0)) or 0.0),
            "applied_tax_rate": float(projection.get("applied_tax_rate", 0.24) or 0.24),
            "net_rezoning_upside_units": float(projection.get("net_rezoning_upside_units", 0.0) or 0.0),
            "npv_rezoning_upside_eur": float(projection.get("npv_rezoning_upside_eur", 0.0) or 0.0),
        }

    def _calibrate_volatility_from_registry(self) -> None:
        """Auto-read average candidate confidence from maps_candidate_registry.json.

        If the registry exists in the run's agentic directory, compute the mean
        confidence_score across all candidates and scale volatilities accordingly.
        Falls back to existing defaults silently if the file is absent.
        """
        try:
            registry_path = self.run_context.run_dir / "04_agentic" / "maps_candidate_registry.json"
            if not registry_path.exists():
                return
            registry = read_json_file(registry_path, default={})
            candidates = list(registry.get("candidates", []))
            scores = [
                float(c.get("confidence_score", 0.0))
                for c in candidates
                if isinstance(c, dict) and float(c.get("confidence_score", 0.0)) > 0.0
            ]
            if not scores:
                return
            avg_confidence = sum(scores) / len(scores)
            self.volatility = volatilities_from_confidence(avg_confidence)
            logger.info(
                "Monte Carlo: confidence-scaled volatilities | avg_confidence=%.3f | "
                "value_variance=%.3f | capex_variance=%.3f | rezoning_upside_variance=%.3f",
                avg_confidence,
                self.volatility["value_variance"],
                self.volatility["capex_variance"],
                self.volatility["rezoning_upside_variance"],
            )
        except Exception as exc:
            logger.warning("Monte Carlo: confidence calibration failed (non-fatal): %s", exc)

    def execute(self) -> dict[str, Any]:
        logger.info("Igniting Monte Carlo sensitivity engine with %s simulations...", self.simulations)
        if not self.master_plan_path.exists():
            raise FileNotFoundError(f"Master plan not found at {self.master_plan_path}.")

        # Auto-calibrate volatilities from LandIntel confidence scores if available
        self._calibrate_volatility_from_registry()

        master_plan = read_json_file(self.master_plan_path, default={})
        baseline = self._extract_baseline(master_plan)
        rng = np.random.default_rng(42)

        site_value = np.maximum(
            baseline["total_site_value"] * np.clip(rng.normal(1.0, self.volatility["value_variance"], self.simulations), 0.10, 2.0),
            0.0,
        )
        capex = np.maximum(
            baseline["projected_capex_eur"] * np.clip(rng.normal(1.0, self.volatility["capex_variance"], self.simulations), 0.25, 3.0),
            1e-6,
        )
        revenue = np.maximum(
            baseline["projected_revenue_eur"] * np.clip(rng.normal(1.0, self.volatility["revenue_variance"], self.simulations), 0.25, 3.0),
            0.0,
        )
        opex = np.maximum(
            baseline["projected_opex_eur"] * np.clip(rng.normal(1.0, self.volatility["opex_variance"], self.simulations), 0.25, 3.0),
            0.0,
        )
        rezoning_upside = baseline["npv_rezoning_upside_eur"] * np.clip(
            rng.normal(1.0, self.volatility["rezoning_upside_variance"], self.simulations),
            0.10,
            3.0,
        )

        net_profit = revenue - opex + rezoning_upside
        post_tax_profit = np.where(net_profit > 0.0, net_profit * (1.0 - baseline["applied_tax_rate"]), net_profit)
        post_tax_roi = (post_tax_profit / capex) * 100.0

        pareto_front = {
            "metadata": {
                "simulations_run": int(self.simulations),
                "execution_mode": "sequential" if os.name == "nt" else "vectorized",
                "volatility_assumptions": dict(self.volatility),
            },
            "post_tax_roi_pct": {
                "P10_pessimistic": float(np.percentile(post_tax_roi, 10)),
                "P50_expected": float(np.percentile(post_tax_roi, 50)),
                "P90_optimistic": float(np.percentile(post_tax_roi, 90)),
                "standard_deviation": float(np.std(post_tax_roi)),
            },
            "projected_capex_eur": {
                "P10_optimistic": float(np.percentile(capex, 10)),
                "P50_expected": float(np.percentile(capex, 50)),
                "P90_pessimistic": float(np.percentile(capex, 90)),
            },
            "post_tax_profit_eur": {
                "P10_pessimistic": float(np.percentile(post_tax_profit, 10)),
                "P50_expected": float(np.percentile(post_tax_profit, 50)),
                "P90_optimistic": float(np.percentile(post_tax_profit, 90)),
            },
            "rezoning_upside_eur": {
                "P10_pessimistic": float(np.percentile(rezoning_upside, 10)),
                "P50_expected": float(np.percentile(rezoning_upside, 50)),
                "P90_optimistic": float(np.percentile(rezoning_upside, 90)),
            },
            "total_captured_site_value": {
                "P10_pessimistic": float(np.percentile(site_value, 10)),
                "P50_expected": float(np.percentile(site_value, 50)),
                "P90_optimistic": float(np.percentile(site_value, 90)),
            },
        }

        self.output_path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.output_path, "w", encoding="utf-8") as file_obj:
            json.dump(pareto_front, file_obj, indent=4)
        logger.info("Sensitivity frontier written to %s", self.output_path)
        return pareto_front
