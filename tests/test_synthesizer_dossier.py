"""Tests for the Narrative Synthesizer's integration of specialist dossiers,
ensemble metrics, and the Constitutional audit (roadmap 3.1 / 3.2 / 3.3 — Step 3)."""
from __future__ import annotations

import pytest

from src.agentic_layer.graph.agents.synthesizer import (
    _build_deterministic_memo,
    _build_due_diligence_section,
    _build_tribunal_quality_section,
    _extract_specialist_dossier,
)


# ── Helpers ─────────────────────────────────────────────────────────────────


def _regulatory_report(**overrides):
    payload = {
        "status": "ok",
        "agent_name": "Regulatory Agent",
        "summary": "",
        "data": {
            "regulatory_risk_score": 0.42,
            "regulatory_verdict": "STANDARD",
            "permit_requirements": [
                {"permit": "Land development operating licence",
                 "authority": "local planning authority"},
                {"permit": "Zoning-change permit", "authority": "national land regulator"},
            ],
        },
    }
    payload.update(overrides)
    return payload


def _environmental_report(**overrides):
    payload = {
        "status": "warning",
        "agent_name": "Environmental Agent",
        "summary": "",
        "data": {
            "env_risk_score": 0.58,
            "env_verdict": "HIGH",
            "env_risk_flags": ["ODOUR_NUISANCE_RISK", "DRAINAGE_RUNOFF_RISK"],
            "stakeholder_concerns": ["Odour management", "Truck traffic"],
        },
    }
    payload.update(overrides)
    return payload


def _community_report(**overrides):
    payload = {
        "status": "warning",
        "agent_name": "Community Agent",
        "summary": "",
        "data": {
            "social_risk_score": 0.55,
            "social_verdict": "HIGH",
            "community_groups_identified": [
                "ADJACENT_RESIDENTS", "LOCAL_GOVERNMENT", "SMALLHOLDER_FARMERS",
            ],
            "engagement_requirements": [
                "Convene public information session before site clearance.",
                "Map and consult all corridor landowners.",
            ],
        },
    }
    payload.update(overrides)
    return payload


def _contract_report(**overrides):
    payload = {
        "status": "warning",
        "agent_name": "Contract Agent",
        "summary": "",
        "data": {
            "contract_risk_score": 0.62,
            "contract_verdict": "FRICTIONFUL",
            "counterparty_concentration_flag": True,
            "top_supplier_share_pct": 88.2,
            "contract_terms_recommended": [
                "TAKE_OR_PAY_BUYER", "MIN_VOLUME_FLOOR_SUPPLIER", "EXCLUSIVITY_RADIUS",
            ],
            "min_volume_requirements": [
                {"asset_class": "industrial_land", "monthly_tons_floor": 7000.0, "contract_term_years": 10},
                {"asset_class": "residential_land", "monthly_tons_floor": 900.0, "contract_term_years": 7},
            ],
        },
    }
    payload.update(overrides)
    return payload


def _baseline_state(**overrides):
    state = {
        "scenario_city": "CityK",
        "scenario_country": "CountryD",
        "pipeline_status": "completed",
        "pipeline_run_ref": "test_run",
        "goal_profile": {"risk_mode": "balanced"},
        "audits": {},
        "artifact_paths": {},
        "agent_reports": {},
        "debate_transcript": [],
        "investment_verdict": {
            "recommendation": "PROCEED",
            "consensus_reached": True,
            "rounds_completed": 1,
        },
    }
    state.update(overrides)
    return state


# ── _extract_specialist_dossier helper ──────────────────────────────────────


def test_extract_specialist_dossier_returns_data_payload():
    report = _regulatory_report()
    out = _extract_specialist_dossier(report)
    assert out["regulatory_verdict"] == "STANDARD"
    assert "permit_requirements" in out


def test_extract_specialist_dossier_returns_empty_for_skipped_status():
    report = _regulatory_report(status="skipped")
    assert _extract_specialist_dossier(report) == {}


def test_extract_specialist_dossier_returns_empty_for_none_or_invalid():
    assert _extract_specialist_dossier(None) == {}
    assert _extract_specialist_dossier({"status": "ok"}) == {}
    assert _extract_specialist_dossier({"status": "ok", "data": "not-a-dict"}) == {}


# ── _build_due_diligence_section helper ─────────────────────────────────────


def test_due_diligence_section_renders_all_four_subblocks_when_present():
    reports = {
        "regulatory_agent": _regulatory_report(),
        "environmental_agent": _environmental_report(),
        "community_agent": _community_report(),
        "contract_agent": _contract_report(),
    }
    lines = _build_due_diligence_section(reports)
    block = "\n".join(lines)
    assert "Marco Regulatorio" in block
    assert "Impacto Ambiental" in block
    assert "Licencia Social" in block
    assert "Arquitectura Contractual" in block


def test_due_diligence_section_omits_when_no_dossiers():
    assert _build_due_diligence_section({}) == []


def test_due_diligence_section_omits_skipped_subblocks():
    reports = {
        "regulatory_agent": _regulatory_report(status="skipped"),
        "environmental_agent": _environmental_report(),
        "community_agent": None,
        "contract_agent": None,
    }
    lines = _build_due_diligence_section(reports)
    block = "\n".join(lines)
    assert "Marco Regulatorio" not in block  # skipped
    assert "Licencia Social" not in block    # absent
    assert "Arquitectura Contractual" not in block  # absent
    assert "Impacto Ambiental" in block       # present


def test_contract_subblock_renders_concentration_flag_with_share_percentage():
    reports = {"contract_agent": _contract_report()}
    block = "\n".join(_build_due_diligence_section(reports))
    assert "Riesgo de concentración" in block
    assert "SI" in block
    assert "88.2" in block


def test_contract_subblock_no_concentration_when_flag_false():
    reports = {
        "contract_agent": _contract_report(
            data={
                "contract_risk_score": 0.30,
                "contract_verdict": "STANDARD",
                "counterparty_concentration_flag": False,
                "top_supplier_share_pct": 35.0,
                "contract_terms_recommended": ["TAKE_OR_PAY_BUYER"],
                "min_volume_requirements": [],
            }
        ),
    }
    block = "\n".join(_build_due_diligence_section(reports))
    assert "no material" in block.lower()


def test_contract_subblock_renders_volume_table():
    reports = {"contract_agent": _contract_report()}
    block = "\n".join(_build_due_diligence_section(reports))
    # Markdown table header (land vocabulary: per asset class, with a
    # monthly commitment column — the memo renders "Clase de activo" /
    # "Compromiso", not the retired legacy "Categoría" / "Piso mensual").
    assert "Clase de activo" in block
    assert "Compromiso" in block
    # Both rows present
    assert "industrial_land" in block
    assert "residential_land" in block


def test_environmental_subblock_renders_flags_and_concerns():
    reports = {"environmental_agent": _environmental_report()}
    block = "\n".join(_build_due_diligence_section(reports))
    assert "ODOUR_NUISANCE_RISK" in block
    assert "Odour management" in block


def test_community_subblock_renders_groups_and_top3_actions():
    reports = {"community_agent": _community_report()}
    block = "\n".join(_build_due_diligence_section(reports))
    assert "ADJACENT_RESIDENTS" in block
    assert "Convene public information" in block


# ── _build_tribunal_quality_section helper ──────────────────────────────────


def test_tribunal_quality_section_omits_when_single_run_no_violations():
    verdict = {
        "recommendation": "PROCEED",
        "constitutional_critic_enabled": False,
    }
    assert _build_tribunal_quality_section(verdict) == []


def test_tribunal_quality_section_renders_ensemble_when_present():
    verdict = {
        "recommendation": "PROCEED",
        "ensemble_summary": {
            "run_count": 4,
            "agreement_ratio": 0.75,
            "vote_counts": {"PROCEED": 3, "HALT": 1},
            "high_disagreement": True,
            "ensemble_recommendation": "PROCEED",
        },
    }
    block = "\n".join(_build_tribunal_quality_section(verdict))
    assert "Ensemble runs" in block
    assert "75%" in block
    assert "desacuerdo" in block.lower() or "señal de desacuerdo" in block.lower()


def test_tribunal_quality_section_renders_constitutional_with_unresolved():
    verdict = {
        "recommendation": "PROCEED",
        "constitutional_critic_enabled": True,
        "constitutional_violations": [{"rule_id": "TR2_RISK_HALT_UNGROUNDED"}],
        "constitutional_revisions_applied": 1,
        "constitutional_violations_unresolved": [
            {"rule_id": "TR2_RISK_HALT_UNGROUNDED", "severity": "critical"},
        ],
    }
    block = "\n".join(_build_tribunal_quality_section(verdict))
    assert "1 violación" in block or "violación(es)" in block
    assert "TR2_RISK_HALT_UNGROUNDED" in block
    assert "Implicación" in block


def test_tribunal_quality_section_omits_unresolved_implication_when_zero():
    verdict = {
        "recommendation": "PROCEED",
        "constitutional_critic_enabled": True,
        "constitutional_violations": [{"rule_id": "TR1_CFO_MISSING_UNCERTAINTY_CITATION"}],
        "constitutional_revisions_applied": 1,
        "constitutional_violations_unresolved": [],
    }
    block = "\n".join(_build_tribunal_quality_section(verdict))
    assert "Implicación" not in block
    assert "0 sin resolver" in block


def test_tribunal_quality_section_silent_when_critic_disabled_even_with_violations():
    """The audit line is gated by `constitutional_critic_enabled` to avoid leaking stale state."""
    verdict = {
        "recommendation": "PROCEED",
        "constitutional_critic_enabled": False,
        "constitutional_violations": [{"rule_id": "TR1_CFO_MISSING_UNCERTAINTY_CITATION"}],
        "constitutional_revisions_applied": 0,
        "constitutional_violations_unresolved": [],
    }
    assert _build_tribunal_quality_section(verdict) == []


# ── _build_deterministic_memo end-to-end integration ────────────────────────


def test_deterministic_memo_renders_full_dossier_block():
    state = _baseline_state(
        agent_reports={
            "regulatory_agent": _regulatory_report(),
            "environmental_agent": _environmental_report(),
            "community_agent": _community_report(),
            "contract_agent": _contract_report(),
        },
        investment_verdict={
            "recommendation": "CONDITIONAL",
            "consensus_reached": False,
            "rounds_completed": 3,
            "cfo_final_position": "PROCEED",
            "risk_final_position": "HALT",
            "risk_flags": ["P10_ROI_NEGATIVE"],
            "conditions": ["Require CAPEX de-risking"],
            "ensemble_summary": {
                "run_count": 3,
                "agreement_ratio": 0.67,
                "vote_counts": {"PROCEED": 2, "HALT": 1},
                "high_disagreement": True,
                "ensemble_recommendation": "PROCEED",
            },
            "constitutional_critic_enabled": True,
            "constitutional_violations": [{"rule_id": "TR2_RISK_HALT_UNGROUNDED"}],
            "constitutional_revisions_applied": 1,
            "constitutional_violations_unresolved": [],
        },
    )
    memo = _build_deterministic_memo(state)
    # All headers present in the canonical order
    assert "## Auditoría de Calidad del Tribunal" in memo
    assert "## Diligencia Debida — Dossier de Especialistas" in memo
    assert "### Marco Regulatorio" in memo
    assert "### Impacto Ambiental" in memo
    assert "### Licencia Social" in memo
    assert "### Arquitectura Contractual" in memo
    # Veredicto Final still terminates the memo
    assert "# Veredicto Final" in memo
    # Order: Tribunal Quality precedes Due-Diligence; both precede Veredicto Final.
    idx_quality = memo.index("## Auditoría de Calidad del Tribunal")
    idx_dossier = memo.index("## Diligencia Debida")
    idx_final = memo.index("# Veredicto Final")
    assert idx_quality < idx_dossier < idx_final


def test_deterministic_memo_omits_all_step3_sections_when_no_signals():
    """A vanilla pipeline run without specialist agents or ensemble must not gain empty headers."""
    state = _baseline_state()
    memo = _build_deterministic_memo(state)
    assert "## Auditoría de Calidad del Tribunal" not in memo
    assert "## Diligencia Debida" not in memo


def test_deterministic_memo_omits_dossier_when_only_ensemble_present():
    """Ensemble audit should render even if no specialist dossiers ran."""
    state = _baseline_state(
        investment_verdict={
            "recommendation": "PROCEED",
            "ensemble_summary": {
                "run_count": 3,
                "agreement_ratio": 1.0,
                "vote_counts": {"PROCEED": 3},
                "high_disagreement": False,
            },
            "constitutional_critic_enabled": False,
        },
    )
    memo = _build_deterministic_memo(state)
    assert "## Auditoría de Calidad del Tribunal" in memo
    assert "## Diligencia Debida" not in memo


def test_deterministic_memo_renders_specialist_agent_reports_section():
    """The per-agent ## section iteration must include the four new specialists."""
    state = _baseline_state(
        agent_reports={
            "regulatory_agent": _regulatory_report(),
            "environmental_agent": _environmental_report(),
            "community_agent": _community_report(),
            "contract_agent": _contract_report(),
        },
    )
    memo = _build_deterministic_memo(state)
    # The ## <agent_name> sections from the per-agent iteration
    assert "## Regulatory Agent" in memo
    assert "## Environmental Agent" in memo
    assert "## Community Agent" in memo
    assert "## Contract Agent" in memo
