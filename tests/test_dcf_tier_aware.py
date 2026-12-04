"""P9.A3 — Tier-aware DCF regression tests.

The PO's audit highlighted that the headline IRR (23.89 %) was computed
against the full envelope of 121 candidates of which only 5.8 % carried
citations. After P9.A3 the DCF emits three IRR figures side-by-side:

  • ``irr_full_envelope_pct`` — legacy figure, treats every candidate
    as if equally well-sourced.
  • ``irr_high_confidence_pct`` — scales revenue by Tier-1+1.5+2+2.5
    share. Covers the "would survive a defensibility review" envelope.
  • ``irr_tier1_only_pct`` — scales revenue by Tier-1 share alone.
    Strictest figure; the one we can defend against an audit.

These tests lock the tier-share math and the IRR-scaling pipeline. They
do NOT exercise the full ``execute()`` flow (that requires a master
plan + sensitivity pareto JSON on disk); instead they unit-test the
two new helpers in isolation.
"""
from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from src.business_case.dcf_calculator import DCFCalculator


# ── Fixtures ──────────────────────────────────────────────────────────────


def _registry(candidates: list[dict]) -> dict:
    return {"candidates": candidates}


def _candidate(tons: float, tier: str) -> dict:
    return {
        "estimated_gdv": tons,
        "valuation_tier": tier,
    }


@pytest.fixture
def calculator(tmp_path: Path) -> DCFCalculator:
    """Build a DCFCalculator wired against a tmp run dir.

    The constructor reads ``config/dcf_defaults.json`` and instantiates
    a RunContext; we override the registry path used by
    ``_tier_share_from_registry`` so the test can inject any candidate set."""
    from src.config.runtime import build_legacy_run_context
    ctx = build_legacy_run_context()
    # Re-point the run_dir at tmp so the registry-discovery lookup is
    # deterministic.
    ctx_mock = MagicMock(wraps=ctx)
    ctx_mock.run_dir = tmp_path
    # Reuse the real processed_dir + paths the constructor reads.
    (tmp_path / "04_agentic").mkdir(parents=True, exist_ok=True)
    (tmp_path / "exports").mkdir(parents=True, exist_ok=True)
    calc = DCFCalculator(run_context=ctx_mock)
    return calc


# ── _tier_share_from_registry ─────────────────────────────────────────────


def test_tier_share_with_mixed_registry(calculator, tmp_path):
    (tmp_path / "04_agentic" / "approved_candidate_registry.json").write_text(
        json.dumps(_registry([
            _candidate(100.0, "web_evidence_cited"),       # tier 1
            _candidate(200.0, "public_registry_lookup"),    # tier 2 (high-conf)
            _candidate(700.0, "scaled_estimate"),           # tier 3
        ])),
        encoding="utf-8",
    )
    out = calculator._tier_share_from_registry()
    assert out["total_tons"] == 1000.0
    assert out["tier1_share"] == 0.1
    assert out["high_confidence_share"] == pytest.approx(0.3, rel=1e-3)
    assert out["tier_tons"]["web_evidence_cited"] == 100.0
    assert out["tier_tons"]["public_registry_lookup"] == 200.0
    assert out["tier_tons"]["scaled_estimate"] == 700.0
    assert out["registry_source"] is not None


def test_tier_share_prefers_enriched_sidecar(calculator, tmp_path):
    """When both legacy + enriched registries exist, the enriched one
    is preferred so post-P8 verdicts are honoured."""
    (tmp_path / "04_agentic" / "approved_candidate_registry.json").write_text(
        json.dumps(_registry([_candidate(500.0, "no_info_extracted")])),
        encoding="utf-8",
    )
    (tmp_path / "exports" / "approved_candidate_registry_enriched.json").write_text(
        json.dumps(_registry([
            _candidate(300.0, "web_evidence_cited"),
            _candidate(700.0, "scaled_estimate"),
        ])),
        encoding="utf-8",
    )
    out = calculator._tier_share_from_registry()
    assert out["total_tons"] == 1000.0
    assert out["tier1_share"] == 0.3   # 300/1000 from the enriched file


def test_tier_share_handles_missing_registry(calculator):
    out = calculator._tier_share_from_registry()
    assert out["total_tons"] == 0.0
    assert out["tier1_share"] == 0.0
    assert out["high_confidence_share"] == 0.0
    assert out["registry_source"] is None


def test_tier_share_ignores_zero_or_null_gdv(calculator, tmp_path):
    (tmp_path / "04_agentic" / "approved_candidate_registry.json").write_text(
        json.dumps(_registry([
            _candidate(0.0, "web_evidence_cited"),     # zero — ignored
            {"valuation_tier": "scaled_estimate"},      # null — ignored
            _candidate(500.0, "scaled_estimate"),
        ])),
        encoding="utf-8",
    )
    out = calculator._tier_share_from_registry()
    assert out["total_tons"] == 500.0
    assert out["tier1_share"] == 0.0


# ── _tier_aware_irr_npv ───────────────────────────────────────────────────


def test_tier_aware_irr_block_shape(calculator):
    """Returns the expected keys for any tier_share input."""
    out = calculator._tier_aware_irr_npv(
        capex_total_eur=10_000_000.0,
        annual_revenue=2_000_000.0,
        annual_opex=400_000.0,
        tax_rate=0.15,
        devex_eur=500_000.0,
        tier_share={"tier1_share": 0.1, "high_confidence_share": 0.4,
                    "tier_tons": {"web_evidence_cited": 100, "scaled_estimate": 900},
                    "total_tons": 1000.0},
    )
    expected_keys = {
        "share_tier1", "share_high_confidence",
        "irr_full_envelope_pct", "irr_high_confidence_pct", "irr_tier1_only_pct",
        "npv_full_envelope_eur", "npv_high_confidence_eur", "npv_tier1_only_eur",
        "tier_gdv_breakdown", "total_gdv",
        "registry_source", "explanation",
    }
    assert expected_keys <= set(out.keys())


def test_tier1_only_irr_is_strictly_lower_than_full_envelope(calculator):
    """Scaling revenue by tier1_share<1 must produce an IRR no higher
    than the full-envelope IRR (the platform's defensibility envelope
    cannot exceed its capability envelope)."""
    out = calculator._tier_aware_irr_npv(
        capex_total_eur=10_000_000.0,
        annual_revenue=2_500_000.0,
        annual_opex=500_000.0,
        tax_rate=0.15,
        devex_eur=500_000.0,
        tier_share={"tier1_share": 0.2, "high_confidence_share": 0.5,
                    "tier_tons": {}, "total_tons": 1000.0},
    )
    full = out["irr_full_envelope_pct"]
    hc = out["irr_high_confidence_pct"]
    t1 = out["irr_tier1_only_pct"]
    # Each tier-restricted IRR is <= the next-more-permissive one
    if t1 is not None and hc is not None:
        assert t1 <= hc + 0.01
    if hc is not None and full is not None:
        assert hc <= full + 0.01


def test_tier1_share_of_zero_yields_no_tier1_irr(calculator):
    """When no candidates are Tier-1 (share=0), the Tier-1-only revenue
    becomes 0 and the IRR is either None or strictly negative.

    Acceptance: NEVER returns the full-envelope IRR as if Tier 1 covered it."""
    out = calculator._tier_aware_irr_npv(
        capex_total_eur=10_000_000.0,
        annual_revenue=2_500_000.0,
        annual_opex=500_000.0,
        tax_rate=0.15,
        devex_eur=500_000.0,
        tier_share={"tier1_share": 0.0, "high_confidence_share": 0.0,
                    "tier_tons": {}, "total_tons": 1000.0},
    )
    full = out["irr_full_envelope_pct"]
    t1 = out["irr_tier1_only_pct"]
    assert full != t1, "Tier-1-only IRR must reflect the zero-cited reality"
    # With zero Tier-1 revenue, IRR is None (no positive cashflow) or strongly negative
    assert t1 is None or t1 < 0.0


def test_explanation_string_is_present(calculator):
    """A human-readable explanation that the report can lift directly."""
    out = calculator._tier_aware_irr_npv(
        capex_total_eur=1_000_000.0,
        annual_revenue=200_000.0,
        annual_opex=40_000.0,
        tax_rate=0.15,
        devex_eur=50_000.0,
        tier_share={"tier1_share": 0.5, "high_confidence_share": 0.7,
                    "tier_tons": {}, "total_tons": 100.0},
    )
    assert "irr_full_envelope_pct" in out["explanation"]
    assert "irr_tier1_only_pct" in out["explanation"]
