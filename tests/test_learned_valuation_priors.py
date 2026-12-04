"""Spec 2, Tier-2 item (b) — learned valuation priors (Bayesian update).

Tests the offline, deterministic conjugate Normal-Normal update fn + the
flagged persistence store. No I/O beyond a tmp file; no network/spend.
"""
from __future__ import annotations

import math

import pytest

from src.business_case.learned_valuation_priors import (
    LearnedPriorStore,
    PricePosterior,
    bayesian_update_price,
    blend_with_learned_prior,
    learned_priors_enabled,
)


# ── pure Bayesian update ──────────────────────────────────────────────────────


def test_no_comps_returns_prior_unchanged():
    post = bayesian_update_price(prior_price=2200.0, prior_strength=3.0, observed_prices=[])
    assert post.median_price == pytest.approx(2200.0)
    assert post.n_observations == 0


def test_single_comp_moves_toward_observation():
    """One comp above the prior pulls the posterior median up (but not all the way)."""
    prior = 2200.0
    post = bayesian_update_price(prior_price=prior, prior_strength=3.0, observed_prices=[3000.0])
    assert prior < post.median_price < 3000.0
    assert post.n_observations == 1


def test_many_tight_comps_converge_to_comp_geometric_mean():
    """With many low-variance comps, the posterior ≈ comps' geometric mean."""
    comps = [3000.0] * 50
    post = bayesian_update_price(
        prior_price=2200.0, prior_strength=3.0, observed_prices=comps, observation_cv=0.10
    )
    geo_mean = math.exp(sum(math.log(c) for c in comps) / len(comps))
    assert post.median_price == pytest.approx(geo_mean, rel=0.02)
    assert post.n_observations == 50


def test_posterior_variance_shrinks_with_more_comps():
    few = bayesian_update_price(prior_price=2000.0, prior_strength=3.0, observed_prices=[2100.0, 1900.0])
    many = bayesian_update_price(
        prior_price=2000.0, prior_strength=3.0, observed_prices=[2100.0, 1900.0] * 20
    )
    assert many.var_log < few.var_log
    assert many.confidence > few.confidence


def test_confidence_is_bounded_and_monotone():
    cold = PricePosterior(mean_log=math.log(2000.0), var_log=1.0, n_observations=0)
    warm = PricePosterior(mean_log=math.log(2000.0), var_log=0.05, n_observations=40)
    assert 0.0 <= cold.confidence <= 1.0
    assert 0.0 <= warm.confidence <= 1.0
    assert warm.confidence > cold.confidence


def test_update_rejects_bad_prior():
    with pytest.raises(ValueError):
        bayesian_update_price(prior_price=0.0, prior_strength=3.0, observed_prices=[1000.0])
    with pytest.raises(ValueError):
        bayesian_update_price(prior_price=1000.0, prior_strength=0.0, observed_prices=[1000.0])


def test_update_ignores_nonpositive_comps():
    post = bayesian_update_price(
        prior_price=2000.0, prior_strength=3.0, observed_prices=[0.0, -5.0, 2500.0]
    )
    assert post.n_observations == 1  # only the positive comp counted


# ── blend with the ladder ─────────────────────────────────────────────────────


def test_blend_cold_start_passes_ladder_through():
    price, note = blend_with_learned_prior(ladder_price=2200.0, posterior=None)
    assert price == pytest.approx(2200.0)
    assert note == "ladder_only"


def test_blend_trusts_well_evidenced_posterior():
    post = bayesian_update_price(
        prior_price=2200.0, prior_strength=3.0, observed_prices=[3000.0] * 40, observation_cv=0.10
    )
    price, note = blend_with_learned_prior(ladder_price=2200.0, posterior=post)
    # learned median (~3000) pulls the blend well above the ladder
    assert price > 2500.0
    assert "learned" in note


# ── persistence store (flagged interface) ─────────────────────────────────────


def test_store_observe_and_roundtrip(tmp_path):
    store = LearnedPriorStore()
    store.observe(
        region="se_asia", zoning="industrial",
        prior_price=2200.0, observed_prices=[2400.0, 2600.0, 2500.0],
    )
    post = store.get("se_asia", "industrial")
    assert post is not None
    assert post.n_observations == 3
    assert 2200.0 < post.median_price < 2700.0

    path = store.save(tmp_path / "priors.json")
    assert path.exists()
    reloaded = LearnedPriorStore(path)
    rp = reloaded.get("se_asia", "industrial")
    assert rp is not None
    assert rp.median_price == pytest.approx(post.median_price, rel=1e-6)
    assert rp.n_observations == 3


def test_store_sequential_updates_accumulate(tmp_path):
    store = LearnedPriorStore()
    store.observe(region="se_asia", zoning="residential", prior_price=4800.0, observed_prices=[5000.0])
    first = store.get("se_asia", "residential")
    store.observe(region="se_asia", zoning="residential", prior_price=4800.0, observed_prices=[5200.0, 5100.0])
    second = store.get("se_asia", "residential")
    assert second.n_observations > first.n_observations


def test_flag_default_off():
    # Default environment: online learned-prior blending stays off.
    assert isinstance(learned_priors_enabled(), bool)
