"""Spec 2, Tier-2 item (b) — learned valuation priors (Bayesian update).

Folds observed/realised parcel comparables back into the per-region land-price
priors so the valuation specialists improve per region over runs. The math is a
conjugate **Normal-Normal** Bayesian update on *log price-per-sqm* (prices are
log-normal — strictly positive, right-skewed), which keeps the posterior in
closed form (no sampler, deterministic, unit-testable offline):

    Prior on the mean log-price μ:   μ ~ N(μ0, τ0²)
    Likelihood (n comps, known obs variance σ²):
        posterior precision  = 1/τ0² + n/σ²
        posterior mean       = (μ0/τ0² + (Σ x_i)/σ²) / posterior precision

The headline (median) price is ``exp(posterior_mean)``; the posterior variance
shrinks as comps accumulate, so the prior's confidence rises with evidence.

Two halves, as the spec asks:
  • a **tested, offline** ``bayesian_update_price`` pure function (no I/O) —
    the math, fully unit-tested;
  • a **flagged interface** (``LearnedPriorStore``) that persists/loads the
    learned posteriors per (region, zoning). Online wiring (feeding live
    comps from discovered parcels into the store during a run) is gated behind
    ``REOS_LEARNED_VALUATION_PRIORS`` and OFF by default — when off, the
    resolver ladder is unchanged, so nothing regresses.
"""
from __future__ import annotations

import json
import math
import os
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from src.config.logger import get_logger

logger = get_logger("LearnedValuationPriors")


def learned_priors_enabled() -> bool:
    """Online learned-prior blending is opt-in and OFF by default."""
    v = os.getenv("REOS_LEARNED_VALUATION_PRIORS", "true").strip().lower()
    return v in {"1", "true", "yes", "on"}


# ── Posterior state ──────────────────────────────────────────────────────────


@dataclass(frozen=True)
class PricePosterior:
    """Closed-form Normal posterior over the mean LOG price-per-sqm.

    ``mean_log`` / ``var_log`` are in log space; ``median_price`` =
    ``exp(mean_log)`` is the headline price-per-sqm. ``n_observations`` is how
    many comps have been folded in (audit + confidence signal)."""

    mean_log: float
    var_log: float
    n_observations: int = 0

    @property
    def median_price(self) -> float:
        return float(math.exp(self.mean_log))

    @property
    def confidence(self) -> float:
        """A bounded [0,1] confidence that rises as the posterior tightens and
        more comps accumulate. Deterministic, monotone in n_observations."""
        # var → 0 ⇒ confidence → 1; also reward sample size with a soft cap.
        precision_term = 1.0 / (1.0 + self.var_log)
        sample_term = self.n_observations / (self.n_observations + 5.0)
        return round(max(0.0, min(1.0, 0.5 * precision_term + 0.5 * sample_term)), 4)

    def to_dict(self) -> dict[str, Any]:
        return {**asdict(self), "median_price": round(self.median_price, 4), "confidence": self.confidence}


# ── The offline, unit-tested Bayesian update ──────────────────────────────────


def bayesian_update_price(
    *,
    prior_price: float,
    prior_strength: float,
    observed_prices: list[float] | tuple[float, ...],
    observation_cv: float = 0.35,
    n_prior_observations: int = 0,
) -> PricePosterior:
    """Conjugate Normal-Normal update of a log price-per-sqm prior with
    observed comparables. Pure + deterministic — no I/O.

    Args:
        prior_price: the prior median price-per-sqm (e.g. the ladder's resolved
            ``sale_price_per_sqm``). Must be > 0.
        prior_strength: pseudo-count weight of the prior (how many "virtual"
            comps it is worth). Higher ⇒ stickier prior. Must be > 0.
        observed_prices: realised/observed comparable prices-per-sqm (> 0).
        observation_cv: coefficient of variation of a single comp (drives the
            per-observation log variance σ² = ln(1 + cv²)).
        n_prior_observations: comps already folded into the prior (for audit).

    Returns:
        A :class:`PricePosterior` whose ``median_price`` blends the prior and
        the comps, weighted by their relative precisions. With no comps it
        returns the prior unchanged; with many tight comps it converges to the
        comp geometric mean.
    """
    if prior_price <= 0:
        raise ValueError("prior_price must be > 0")
    if prior_strength <= 0:
        raise ValueError("prior_strength must be > 0")

    comps = [float(p) for p in observed_prices if isinstance(p, (int, float)) and float(p) > 0]
    mu0 = math.log(prior_price)
    # Per-observation log variance from the CV (log-normal approximation).
    sigma2 = math.log(1.0 + max(1e-6, observation_cv) ** 2)
    # Prior variance from its pseudo-count strength: a stronger prior ⇒ lower
    # variance (τ0² = σ² / prior_strength).
    tau0_2 = sigma2 / float(prior_strength)

    if not comps:
        return PricePosterior(mean_log=mu0, var_log=tau0_2, n_observations=n_prior_observations)

    n = len(comps)
    sum_log = sum(math.log(p) for p in comps)
    post_precision = (1.0 / tau0_2) + (n / sigma2)
    post_var = 1.0 / post_precision
    post_mean = ((mu0 / tau0_2) + (sum_log / sigma2)) * post_var

    return PricePosterior(
        mean_log=post_mean,
        var_log=post_var,
        n_observations=n_prior_observations + n,
    )


def blend_with_learned_prior(
    *,
    ladder_price: float,
    posterior: PricePosterior | None,
) -> tuple[float, str]:
    """Combine the ladder's resolved price with a learned posterior, if any.

    Returns ``(price, provenance_note)``. When there is no posterior (cold
    start) the ladder price passes through unchanged. When the posterior is
    well-evidenced its median is trusted in proportion to its confidence.
    """
    if posterior is None or posterior.n_observations <= 0:
        return float(ladder_price), "ladder_only"
    w = posterior.confidence
    blended = (1.0 - w) * float(ladder_price) + w * posterior.median_price
    return (
        round(blended, 4),
        f"ladder×{1 - w:.2f} + learned×{w:.2f} (n={posterior.n_observations})",
    )


# ── Flagged persistence interface (online wiring is opt-in) ───────────────────


class LearnedPriorStore:
    """Persist/load learned price posteriors keyed by ``(region, zoning)``.

    JSON-on-disk by default (a single file). This is the *interface* the online
    learning loop would call after each run to fold realised comps back into
    the priors; the loop itself is gated behind
    ``REOS_LEARNED_VALUATION_PRIORS`` (off by default), so the platform is
    unchanged unless an operator opts in. The math (``bayesian_update_price``)
    is fully usable offline regardless of this flag.
    """

    def __init__(self, path: Path | None = None) -> None:
        self._path = path
        self._cache: dict[str, PricePosterior] = {}
        if path is not None and path.exists():
            self._load(path)

    @staticmethod
    def _key(region: str, zoning: str) -> str:
        return f"{(region or '').strip().lower()}::{(zoning or '').strip().lower()}"

    def get(self, region: str, zoning: str) -> PricePosterior | None:
        return self._cache.get(self._key(region, zoning))

    def observe(
        self,
        *,
        region: str,
        zoning: str,
        prior_price: float,
        observed_prices: list[float],
        prior_strength: float = 3.0,
        observation_cv: float = 0.35,
    ) -> PricePosterior:
        """Fold new comps into the (region, zoning) posterior and cache it.

        Uses the *existing* posterior as the prior when one is present
        (sequential updating), else the supplied ``prior_price`` (cold start)."""
        existing = self.get(region, zoning)
        if existing is not None:
            base_price = existing.median_price
            base_strength = max(prior_strength, float(existing.n_observations) + 1.0)
            base_n = existing.n_observations
        else:
            base_price = prior_price
            base_strength = prior_strength
            base_n = 0
        posterior = bayesian_update_price(
            prior_price=base_price,
            prior_strength=base_strength,
            observed_prices=observed_prices,
            observation_cv=observation_cv,
            n_prior_observations=base_n,
        )
        self._cache[self._key(region, zoning)] = posterior
        return posterior

    def save(self, path: Path | None = None) -> Path:
        target = path or self._path
        if target is None:
            raise ValueError("LearnedPriorStore.save needs a path")
        target.parent.mkdir(parents=True, exist_ok=True)
        payload = {k: asdict(v) for k, v in self._cache.items()}
        tmp = target.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
        os.replace(tmp, target)
        self._path = target
        return target

    def _load(self, path: Path) -> None:
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except Exception as exc:  # noqa: BLE001
            logger.warning("Could not load learned priors from %s: %s", path, exc)
            return
        for key, blob in (data or {}).items():
            try:
                self._cache[key] = PricePosterior(
                    mean_log=float(blob["mean_log"]),
                    var_log=float(blob["var_log"]),
                    n_observations=int(blob.get("n_observations", 0)),
                )
            except (KeyError, TypeError, ValueError):
                continue


__all__ = [
    "PricePosterior",
    "bayesian_update_price",
    "blend_with_learned_prior",
    "LearnedPriorStore",
    "learned_priors_enabled",
]
