"""ValuationCalibrationAgent — closes the ML training data loop (Sprint 5 / Agent 17).

Weekly background job (Academy bus) that:
  1. Queries the KG for parcels with both ``predicted_gdv`` and
     ``actual_transaction_price`` (populated when the swarm finds a sold comparable).
  2. Computes Bayesian-calibrated prediction error per country.
  3. Calls ``LearnedValuationPriors.update_priors()`` with calibration data.
  4. Triggers AVM retraining (XGBoost + LightGBM) when ≥ ``_AVM_RETRAIN_THRESHOLD``
     new comparable observations have accumulated.
  5. Updates country pack price-band ranges when systematic bias > 10% is detected
     (e.g. predicted_gdv consistently 15% above actual for MY industrial land).

Calibration math:
  For each (country, asset_class) bucket with N observations:
    errors = (predicted_i - actual_i) / actual_i     i = 1..N
    mu_post, sigma_post = bayesian_normal_normal(mu_prior=0, sigma_prior=0.20, errors)
    correction_factor = 1 / (1 + mu_post)  → applied to LandValuationOracle priors

  Bayesian Normal-Normal conjugate update (known variance σ²=0.04):
    τ₀ = 1/σ₀²,  τ_lik = N/σ²
    μ_post = (τ₀ × μ₀ + τ_lik × x̄) / (τ₀ + τ_lik)
    σ_post = 1 / √(τ₀ + τ_lik)

This agent is an ACADEMY JOB — it is not wired into the per-run discovery DAG.
Run it directly:
    python -m src.agentic_layer.agents.valuation_calibration

Or schedule via the Academy job bus:
    from src.agentic_layer.agents.valuation_calibration import ValuationCalibrationAgent
    agent = ValuationCalibrationAgent()
    asyncio.run(agent.execute({}))

Flag:  ``REOS_VALUATION_CALIBRATION_ENABLED`` (default "1").
Model: T1 for data processing; T2 for bias detection narrative.
"""
from __future__ import annotations

import asyncio
import math
import os
from typing import Any

from src.agentic_layer.agents._land_stage_base import LandStageAgent
from src.config.logger import get_logger

logger = get_logger("ValuationCalibrationAgent")

_AVM_RETRAIN_THRESHOLD = int(os.getenv("REOS_AVM_RETRAIN_THRESHOLD", "100"))
_BIAS_DETECTION_THRESHOLD = 0.10  # 10% systematic bias triggers country-pack update
_PRIOR_SIGMA = 0.20  # Prior std for Bayesian update (20% error uncertainty)
_LIKELIHOOD_SIGMA = 0.15  # Expected prediction error std


def _enabled() -> bool:
    return os.getenv("REOS_VALUATION_CALIBRATION_ENABLED", "1") in ("1", "true", "yes")


class ValuationCalibrationAgent(LandStageAgent):
    """Calibrates the land valuation oracle using sold-comparable feedback.

    This agent closes the ML training loop: KG comparables → Bayesian calibration
    → updated priors → optional AVM retrain.

    It is a background job, NOT a per-run DAG stage.
    """

    _agent_name = "valuation_calibration"

    def __init__(self) -> None:
        super().__init__(rpm=10, daily_budget_usd=0.10)

    async def execute(self, state: dict[str, Any]) -> dict[str, Any]:
        if not _enabled():
            return {
                "calibration_summary": {},
                "agent_reports": self._report(
                    status="skipped",
                    summary="Valuation calibration disabled.",
                ),
            }

        # ── 1. Load comparables from KG ────────────────────────────────────────
        comparables = await _load_comparables_from_kg()
        if not comparables:
            return {
                "calibration_summary": {"comparables_found": 0},
                "agent_reports": self._report(
                    status="ok",
                    summary="No sold comparables in KG yet — calibration skipped.",
                    data={"comparables_found": 0},
                ),
            }

        # ── 2. Bucket by (country, asset_class) ──────────────────────────────
        buckets: dict[tuple[str, str], list[dict[str, Any]]] = {}
        for c in comparables:
            key = (
                str(c.get("country_iso2", "XX")).upper(),
                str(c.get("asset_class", "unknown")).lower(),
            )
            buckets.setdefault(key, []).append(c)

        # ── 3. Bayesian calibration per bucket ────────────────────────────────
        calibrations: dict[str, Any] = {}
        total_bias_updates = 0
        total_new_obs = sum(len(v) for v in buckets.values())

        for (country, ac), obs in buckets.items():
            cal = _calibrate_bucket(country, ac, obs)
            calibrations[f"{country}:{ac}"] = cal

            # Apply priors update
            if cal["n"] >= 5:
                _apply_prior_update(country, ac, cal)

            # Detect systematic bias → update country pack price bands
            if abs(cal["mu_post"]) > _BIAS_DETECTION_THRESHOLD:
                _update_country_pack(country, ac, cal["correction_factor"])
                total_bias_updates += 1
                logger.info(
                    "ValuationCalibration: %s/%s systematic bias %.1f%% → "
                    "country pack correction %.3f applied.",
                    country, ac,
                    cal["mu_post"] * 100,
                    cal["correction_factor"],
                )

        # ── 4. Trigger AVM retrain if threshold met ────────────────────────────
        retrain_triggered = False
        if total_new_obs >= _AVM_RETRAIN_THRESHOLD:
            retrain_triggered = await _trigger_avm_retrain(comparables)

        summary = {
            "comparables_found": len(comparables),
            "buckets_calibrated": len(calibrations),
            "bias_updates": total_bias_updates,
            "avm_retrain_triggered": retrain_triggered,
            "calibrations": calibrations,
        }
        logger.info(
            "ValuationCalibrationAgent: %d comparables, %d buckets, %d bias updates, retrain=%s.",
            len(comparables), len(calibrations), total_bias_updates, retrain_triggered,
        )
        return {
            "calibration_summary": summary,
            "agent_reports": self._report(
                status="ok",
                summary=(
                    f"Calibrated {len(calibrations)} buckets from {len(comparables)} comparables; "
                    f"{total_bias_updates} bias corrections; "
                    f"AVM retrain {'triggered' if retrain_triggered else 'not triggered'}."
                ),
                data=summary,
            ),
        }


# ── KG comparable loading ─────────────────────────────────────────────────────

async def _load_comparables_from_kg() -> list[dict[str, Any]]:
    """Query Neo4j (or JSON fallback) for parcels with both predicted and actual price."""
    try:
        kg_store_type = os.getenv("REOS_KG_STORE", "json").lower()
        if kg_store_type == "neo4j":
            return await _load_from_neo4j()
        return _load_from_json_store()
    except Exception as exc:
        logger.warning("Comparable loading failed: %s", exc)
        return []


async def _load_from_neo4j() -> list[dict[str, Any]]:
    """Cypher query: parcels with both predicted_gdv and actual_transaction_price."""
    try:
        from neo4j import AsyncGraphDatabase  # type: ignore[import-not-found]
        uri = os.getenv("NEO4J_URI", "")
        user = os.getenv("NEO4J_USERNAME", "neo4j")
        password = os.getenv("NEO4J_PASSWORD", "")
        database = os.getenv("NEO4J_DATABASE", "neo4j")
        if not uri:
            return []

        cypher = """
        MATCH (p:Parcel)
        WHERE p.predicted_gdv IS NOT NULL
          AND p.actual_transaction_price IS NOT NULL
          AND p.actual_transaction_price > 0
        RETURN p.uuid AS id,
               p.country_iso2 AS country_iso2,
               p.asset_class AS asset_class,
               p.predicted_gdv AS predicted_gdv,
               p.actual_transaction_price AS actual_transaction_price
        LIMIT 5000
        """
        async with AsyncGraphDatabase.driver(uri, auth=(user, password)) as driver:
            async with driver.session(database=database) as session:
                result = await session.run(cypher)
                return [dict(r) async for r in result]
    except Exception as exc:
        logger.debug("Neo4j comparable load failed: %s", exc)
        return []


def _load_from_json_store() -> list[dict[str, Any]]:
    """Scan JSON KG store for parcels with both predicted + actual price."""
    import glob
    import json
    from pathlib import Path

    store_dir = os.getenv("REOS_KG_JSON_DIR", "data/kg")
    parcel_files = glob.glob(str(Path(store_dir) / "parcel_*.json"))
    comparables: list[dict[str, Any]] = []
    for fp in parcel_files[:1000]:
        try:
            data = json.loads(Path(fp).read_text())
            if data.get("predicted_gdv") and data.get("actual_transaction_price"):
                comparables.append(data)
        except Exception:
            pass
    return comparables


# ── Bayesian calibration ──────────────────────────────────────────────────────

def _calibrate_bucket(
    country: str,
    asset_class: str,
    observations: list[dict[str, Any]],
) -> dict[str, Any]:
    """Bayesian Normal-Normal conjugate update for prediction errors."""
    errors: list[float] = []
    for o in observations:
        predicted = _sf(o.get("predicted_gdv")) or 0.0
        actual = _sf(o.get("actual_transaction_price")) or 0.0
        if actual > 0 and predicted > 0:
            errors.append((predicted - actual) / actual)

    n = len(errors)
    if n == 0:
        return {
            "country": country, "asset_class": asset_class, "n": 0,
            "mu_post": 0.0, "sigma_post": _PRIOR_SIGMA,
            "correction_factor": 1.0,
            "mean_error_pct": 0.0, "std_error_pct": 0.0,
        }

    x_bar = sum(errors) / n
    std_err = math.sqrt(sum((e - x_bar) ** 2 for e in errors) / max(1, n - 1))

    # Bayesian update
    tau_0 = 1 / (_PRIOR_SIGMA ** 2)
    tau_lik = n / (_LIKELIHOOD_SIGMA ** 2)
    mu_post = (tau_0 * 0.0 + tau_lik * x_bar) / (tau_0 + tau_lik)
    sigma_post = 1 / math.sqrt(tau_0 + tau_lik)

    # Correction: if we consistently over-predict by 15%, divide future by 1.15
    correction_factor = 1.0 / (1.0 + mu_post) if abs(mu_post) > 0.01 else 1.0

    return {
        "country": country,
        "asset_class": asset_class,
        "n": n,
        "mu_post": round(mu_post, 4),
        "sigma_post": round(sigma_post, 4),
        "correction_factor": round(correction_factor, 4),
        "mean_error_pct": round(x_bar * 100, 2),
        "std_error_pct": round(std_err * 100, 2),
    }


def _apply_prior_update(country: str, asset_class: str, cal: dict[str, Any]) -> None:
    """Apply the Bayesian posterior to LearnedValuationPriors (fail-soft)."""
    try:
        from src.business_case.land_valuation import LearnedValuationPriors  # type: ignore[import-not-found]
        LearnedValuationPriors.update_priors(
            country_iso2=country,
            asset_class=asset_class,
            correction_factor=cal["correction_factor"],
            n_observations=cal["n"],
        )
    except Exception as exc:
        logger.debug("LearnedValuationPriors.update_priors failed: %s", exc)


def _update_country_pack(country: str, asset_class: str, correction_factor: float) -> None:
    """Scale price band midpoints in the country pack YAML (fail-soft)."""
    import yaml  # type: ignore[import-not-found]
    from pathlib import Path

    pack_path = Path(f"config/country_packs/{country.lower()}.yaml")
    if not pack_path.exists():
        return
    try:
        data = yaml.safe_load(pack_path.read_text()) or {}
        price_bands = (data.get("asset_classes") or {}).get(asset_class, {}).get("price_bands") or {}
        if price_bands:
            for band_key in ("min_eur_sqm", "max_eur_sqm", "mid_eur_sqm"):
                if band_key in price_bands:
                    price_bands[band_key] = round(price_bands[band_key] * correction_factor, 1)
            pack_path.write_text(yaml.dump(data, allow_unicode=True))
            logger.info(
                "ValuationCalibration: updated %s/%s price bands (factor=%.4f).",
                country, asset_class, correction_factor,
            )
    except Exception as exc:
        logger.debug("Country pack update failed for %s/%s: %s", country, asset_class, exc)


async def _trigger_avm_retrain(comparables: list[dict[str, Any]]) -> bool:
    """Trigger AVM retraining via Academy job bus (fail-soft)."""
    try:
        from src.runtime.academy.bus import publish_job  # type: ignore[import-not-found]
        await publish_job(
            queue="ml_training",
            payload={
                "job_type": "avm_retrain",
                "n_comparables": len(comparables),
                "models": ["xgboost", "lightgbm"],
            },
        )
        logger.info("ValuationCalibration: AVM retrain job published (%d obs).", len(comparables))
        return True
    except Exception as exc:
        logger.debug("AVM retrain dispatch failed: %s", exc)
        # Direct retrain as fallback (no Academy bus available)
        try:
            from src.business_case.automated_valuation_model import retrain_from_comparables
            r2 = retrain_from_comparables(comparables)
            if r2 > 0.0:
                logger.info("ValuationCalibration: AVM retrained directly (R²=%.4f).", r2)
                return True
        except Exception as exc2:
            logger.debug("Direct AVM retrain failed: %s", exc2)
    return False


def _sf(v: Any) -> float | None:
    if v is None:
        return None
    try:
        f = float(v)
        return f if f == f else None  # noqa: PLR0124
    except (TypeError, ValueError):
        return None


if __name__ == "__main__":
    agent = ValuationCalibrationAgent()
    result = asyncio.run(agent.execute({}))
    import json
    print(json.dumps(result.get("calibration_summary", {}), indent=2))


__all__ = ["ValuationCalibrationAgent"]
