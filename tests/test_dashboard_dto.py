"""TD-005 — tests for the backend dashboard DTO + typed endpoint.

These tests validate the Phase-1 contract: every field the backend now
owns must be produced correctly from a representative raw bundle.
Phase-2 fields (mapPoints/mapArcs/etc.) are emitted empty and validated
only for shape — the legacy frontend transformer still populates them
during the rollout window.
"""
from __future__ import annotations

from typing import Any

import pytest

from src.api.dashboard_dto import (
    build_anchored_summary,
    build_candidate_registry,
    build_cognitive,
    build_dashboard_payload_dto,
    build_financial,
    build_land_intel,
    build_meta,
    build_pricing,
    build_provenance,
    build_run_stages,
    build_tribunal_summary,
)
from src.api.dashboard_models import (
    DashboardPayload,
    GasUpgradingContext,
    PricingContext,
)


# ---------------------------------------------------------------------------
# Fixture: a minimal but realistic raw bundle
# ---------------------------------------------------------------------------


@pytest.fixture
def sample_bundle() -> dict[str, Any]:
    return {
        "run_ref": "20260514T100000Z",
        "city_name": "Test City",
        "city_slug": "test_city",
        "master_plan": {
            "total_facilities": 5,
            "execution_mode": "macro_region_hub_spoke",
            "coverage_radius_m": 25000.0,
            "financial_projection": {
                "total_site_value": 12000,
                "projected_capex_eur": 35_800_000,
                "projected_opex_eur": 4_500_000,
                "projected_revenue_eur": 8_500_000,
                "post_tax_roi_pct": 35.5,
                "post_tax_profit_eur": 1_200_000,
                "site_development_score": -25.23,
                "marketability_band": "favourable",
                "stochastic_metrics": {
                    "post_tax_roi_P10": 22.0,
                    "post_tax_roi_P50": 35.5,
                    "post_tax_roi_P90": 48.0,
                },
            },
            "selected_site": {
                "node_id": "site-1",
                "input_wgs84_lat": 10.5,
                "input_wgs84_lon": 20.5,
                "snapped_wgs84_lat": 10.5,
                "snapped_wgs84_lon": 20.5,
                "display_name": "Example Site Mas Reference",
                "site_context_label": "Operator-selected anchor",
            },
            "business_case_context": {
                "transport_cost_eur_per_ton_km": 0.15,
                "pricing_context": {
                    "electricity_price_eur_mwh": 180.0,
                    "co2_price_eur_ton": 90.0,
                    "heat_price_eur_mwh": 38.0,
                    "corporate_tax_rate_pct": 0.24,
                    "rag_assisted": True,
                },
            },
        },
        "business_case_projection": {
            "site_development_projection": {
                "estimated_gdv": 14_500_000,
                "development_potential_score": 0.61,
            },
            "summary": {"marketability_band": "favourable"},
            "dcf_analysis": {
                "irr_pct": 18.5,
                "npv_eur": 12_500_000,
                "payback_years": 6.4,
                "stochastic_irr": {"P10": 12.0, "P50": 18.5, "P90": 26.0},
                "stochastic_npv": {"P10": 8_000_000, "P50": 12_500_000, "P90": 18_000_000},
                "cash_flow_series": [
                    {
                        "year": 1, "label": "Year 1", "phase": "DEVEX",
                        "net_cf": -5_000_000, "discounted_cf": -4_800_000,
                        "cumulative_pv": -4_800_000,
                    },
                ],
            },
        },
        "sensitivity_pareto": {
            "post_tax_roi_pct": {
                "P10_pessimistic": 22.0,
                "P50_expected": 35.5,
                "P90_optimistic": 48.0,
            },
            "projected_capex_eur": {
                "P10_optimistic": 32_000_000,
                "P50_expected": 35_800_000,
                "P90_pessimistic": 41_000_000,
            },
        },
        "topological_insights": {
            "topological_void_radius_m": 8500.0,
            "recommended_anchor_node_id": "site-1",
            "elevation_data_source": "real",
            "elevation_source_counts": {"cache": 50, "local_dem": 20, "synthetic": 0},
        },
        "business_context": {
            "pricing_context": {
                "electricity_price_eur_mwh": 180.0,
                "co2_price_eur_ton": 90.0,
                "heat_price_eur_mwh": 38.0,
                "corporate_tax_rate_pct": 0.24,
                "rag_assisted": True,
            },
            "synthetic_market_context": {
                "primary_servicing_cost_eur_sqm": 12.5,
                "secondary_servicing_cost_eur_sqm": 8.0,
            },
        },
        "run_manifest": {
            "scenario_id": "reference_single_site_poc",
            "provider_overrides": {
                "providers": {"maps": True, "web": True, "rag": False},
                "site": {"lat": 10.5, "lon": 20.5, "label": "Anchor"},
            },
        },
        "run_status": {
            "workflow_state": "completed",
            "message": "Pipeline completed",
            "updated_at": "2026-05-14T10:30:00Z",
        },
        "agent_reports": {
            "debate_tribunal": {
                "status": "ok",
                "summary": "Tribunal reached conditional consensus.",
                "data": {
                    "cfo_final_position": "PROCEED",
                    "risk_final_position": "CONDITIONAL",
                },
            },
            "logistics_agent": {
                "agent_name": "Logistics Agent",
                "status": "ok",
                "summary": "Transport plan validated.",
            },
            "chemistry_agent": {
                "agent_name": "Chemistry Agent",
                "status": "warning",
                "summary": "Blend ratio borderline.",
            },
        },
        "investment_verdict": {
            "recommendation": "CONDITIONAL",
            "consensus_reached": True,
            "rounds_completed": 3,
            "cfo_final_position": "PROCEED",
            "risk_final_position": "CONDITIONAL",
            "field_operations_tasks": [
                {"target": "Mill A", "coordinates": "1.8,20.65958", "action": "site visit"},
            ],
            "risk_alerts": ["FX volatility", "Offtake uncertainty"],
        },
        "debate_transcript": [
            {
                "round": 1, "role": "cfo", "recommendation": "PROCEED",
                "argument": "Returns are strong.", "data_citations": ["ROI=35.5%"],
                "field_operations_tasks": [],
            },
            {
                "round": 1, "role": "risk", "recommendation": "CONDITIONAL",
                "argument": "FX risk material.", "data_citations": ["FX swing 12%"],
                "field_operations_tasks": [],
            },
        ],
        "maps_candidate_registry": {
            "status": "completed",
            "generated_at": "2026-05-14T11:00:00Z",
            "candidates": [
                {
                    "candidate_id": "c-1",
                    "company_name": "Test Mill",
                    "category": "industrial_land",
                    "location_label": "Region A",
                    "lat": 1.8, "lon": 20.65958,
                    "estimated_gdv": 350.0,
                    "confidence_score": 0.82,
                    "approval_state": "approved",
                    "source_type": "google_places",
                    "provider": "google_places",
                    "reasoning": "Verified.",
                    "matched_queries": ["prime land mill"],
                },
                {
                    "candidate_id": "c-2",
                    "company_name": "Borderline Mill",
                    "category": "industrial_land",
                    "location_label": "Region A",
                    "approval_state": "needs_review",
                    "confidence_score": 0.51,
                    "reasoning": "Borderline.",
                    "matched_queries": [],
                    "provider": "",
                    "source_type": "",
                },
            ],
        },
        "poi_registry": {
            "named_sites": [
                {
                    "source_id": "ns-1", "name": "Anchor Mill", "category": "industrial_land",
                    "wgs84_lat": 1.8, "wgs84_lon": 20.65958,
                },
            ],
        },
        "final_memo": (
            "Investment memo: project recommended with conditions on offtake security."
        ),
    }


# ---------------------------------------------------------------------------
# Top-level contract
# ---------------------------------------------------------------------------


def test_build_dashboard_payload_dto_returns_validated_pydantic_model(
    sample_bundle: dict[str, Any],
) -> None:
    payload = build_dashboard_payload_dto(bundle=sample_bundle)
    assert isinstance(payload, DashboardPayload)
    # JSON-serializable round-trip preserves the camelCase contract.
    dumped = payload.model_dump(by_alias=True)
    assert "meta" in dumped
    assert "mapPoints" in dumped  # camelCase alias applied
    assert "tribunalSummary" in dumped
    assert dumped["partial"] is True  # Phase-1 flag


def test_payload_meta_carries_scenario_identity(
    sample_bundle: dict[str, Any],
) -> None:
    payload = build_dashboard_payload_dto(bundle=sample_bundle)
    assert payload.meta.city_name == "Test City"
    assert payload.meta.city_slug == "test_city"
    assert payload.meta.run_ref == "20260514T100000Z"
    assert payload.meta.total_facilities == 5
    assert payload.meta.coverage_radius_m == 25000.0


def test_payload_meta_includes_selected_site(
    sample_bundle: dict[str, Any],
) -> None:
    payload = build_dashboard_payload_dto(bundle=sample_bundle)
    selected = payload.meta.selected_site
    assert selected is not None
    assert selected.node_id == "site-1"
    assert selected.input_wgs84_lat == 10.5
    assert selected.snapped_wgs84_lat == 10.5


# ---------------------------------------------------------------------------
# Financial / DCF
# ---------------------------------------------------------------------------


def test_financial_dcf_fields_populated(sample_bundle: dict[str, Any]) -> None:
    payload = build_dashboard_payload_dto(bundle=sample_bundle)
    fin = payload.financial
    assert fin.total_site_value == 12000
    assert fin.estimated_gdv == 14_500_000
    assert fin.projected_capex_eur == 35_800_000
    assert fin.post_tax_roi_pct == 35.5
    assert fin.site_development_score == -25.23
    assert fin.marketability_band == "favourable"
    assert fin.stochastic_roi.P10 == 22.0
    assert fin.stochastic_roi.P50 == 35.5
    assert fin.stochastic_roi.P90 == 48.0
    assert fin.stochastic_capex.P50 == 35_800_000
    # DCF
    assert fin.irr_pct == 18.5
    assert fin.npv_eur == 12_500_000
    assert fin.payback_years == 6.4
    assert fin.cash_flow_series is not None
    assert len(fin.cash_flow_series) == 1


def test_financial_band_normalization() -> None:
    fin = build_financial(
        master_plan={"financial_projection": {"marketability_band": "premium-grade"}},
        business_case_projection={},
        pareto={},
    )
    assert fin.marketability_band == "premium"


def test_financial_handles_missing_data_gracefully() -> None:
    fin = build_financial(
        master_plan={},
        business_case_projection={},
        pareto={},
    )
    assert fin.total_site_value == 0.0
    assert fin.projected_capex_eur == 0.0
    assert fin.marketability_band == "standard"
    assert fin.irr_pct is None
    assert fin.cash_flow_series is None


# ---------------------------------------------------------------------------
# Pricing
# ---------------------------------------------------------------------------


def test_pricing_corporate_tax_normalized_to_percentage(
    sample_bundle: dict[str, Any],
) -> None:
    pricing = build_pricing(
        business_context=sample_bundle["business_context"],
        master_plan=sample_bundle["master_plan"],
    )
    # Raw value was 0.24 — must be converted to 24.0 (percent).
    assert pricing.corporate_tax_rate_pct == 24.0
    assert pricing.electricity_price_eur_mwh == 180.0
    assert pricing.rag_assisted is True


def test_pricing_servicing_costs_pulled_from_synthetic_market(
    sample_bundle: dict[str, Any],
) -> None:
    pricing = build_pricing(
        business_context=sample_bundle["business_context"],
        master_plan=sample_bundle["master_plan"],
    )
    assert pricing.primary_servicing_cost_eur_sqm == 12.5
    assert pricing.secondary_servicing_cost_eur_sqm == 8.0


def test_pricing_defaults_when_context_missing() -> None:
    pricing = build_pricing(business_context={}, master_plan={})
    assert pricing.electricity_price_eur_mwh == 175.0
    assert pricing.corporate_tax_rate_pct > 0  # 0.17 * 100


# ---------------------------------------------------------------------------
# Cognitive board / Tribunal
# ---------------------------------------------------------------------------


def test_cognitive_board_contains_four_agents(sample_bundle: dict[str, Any]) -> None:
    payload = build_dashboard_payload_dto(bundle=sample_bundle)
    cog = payload.cognitive
    assert cog.cfo_agent.agent_name == "CFO Agent"
    assert cog.cfo_agent.recommendation == "PROCEED"
    assert cog.risk_agent.recommendation == "CONDITIONAL"
    assert cog.logistics_agent.agent_name == "Logistics Agent"
    assert cog.chemistry_agent.status == "warning"


def test_cognitive_debate_transcript_capped_at_six_rounds(
    sample_bundle: dict[str, Any],
) -> None:
    big_transcript = [
        {"round": i, "role": "cfo", "recommendation": "PROCEED", "argument": "x"}
        for i in range(10)
    ]
    payload_bundle = dict(sample_bundle)
    payload_bundle["debate_transcript"] = big_transcript
    payload = build_dashboard_payload_dto(bundle=payload_bundle)
    assert len(payload.cognitive.debate_transcript) == 6


def test_investment_verdict_extracts_field_operations(
    sample_bundle: dict[str, Any],
) -> None:
    payload = build_dashboard_payload_dto(bundle=sample_bundle)
    tasks = payload.cognitive.investment_verdict.field_operations_tasks
    assert len(tasks) == 1
    assert tasks[0].target == "Mill A"


def test_tribunal_summary_extracts_objections_from_risk_alerts(
    sample_bundle: dict[str, Any],
) -> None:
    payload = build_dashboard_payload_dto(bundle=sample_bundle)
    summary = payload.tribunal_summary
    assert summary.verdict == "CONDITIONAL"
    assert summary.cfo_position == "PROCEED"
    assert summary.risk_position == "CONDITIONAL"
    assert summary.top_objections == ["FX volatility", "Offtake uncertainty"]
    assert summary.memo_available is True
    assert summary.memo_snippet and "Investment memo" in summary.memo_snippet


# ---------------------------------------------------------------------------
# Candidate registry + LandIntel summary
# ---------------------------------------------------------------------------


def test_candidate_registry_counts_by_approval_state(
    sample_bundle: dict[str, Any],
) -> None:
    registry = build_candidate_registry(sample_bundle["maps_candidate_registry"])
    assert registry.counts.total == 2
    assert registry.counts.approved == 1
    assert registry.counts.needs_review == 1
    assert registry.candidates[0].candidate_id == "c-1"


def test_candidate_priority_derived_from_confidence_score(
    sample_bundle: dict[str, Any],
) -> None:
    registry = build_candidate_registry(sample_bundle["maps_candidate_registry"])
    # confidence 0.82 → high
    high_priority = next(c for c in registry.candidates if c.candidate_id == "c-1")
    assert high_priority.priority == "high"
    # confidence 0.51 → medium
    medium_priority = next(c for c in registry.candidates if c.candidate_id == "c-2")
    assert medium_priority.priority == "medium"


def test_land_intel_headline_when_no_discoveries() -> None:
    summary = build_land_intel(
        poi_registry={},
        candidate_registry=build_candidate_registry(None),
        llm_status={},
    )
    assert summary.status == "idle"
    assert "No discoveries" in summary.headline


def test_land_intel_headline_when_discoveries_present(
    sample_bundle: dict[str, Any],
) -> None:
    payload = build_dashboard_payload_dto(bundle=sample_bundle)
    assert payload.land_intel.counts.approved_candidates == 1
    assert payload.land_intel.status == "completed"


# ---------------------------------------------------------------------------
# Provenance / run stages / anchored summary
# ---------------------------------------------------------------------------


def test_provenance_evidence_mode_reflects_discoveries(
    sample_bundle: dict[str, Any],
) -> None:
    payload = build_dashboard_payload_dto(bundle=sample_bundle)
    assert payload.provenance.evidence_mode == "canonical + approved discoveries"
    assert payload.provenance.optimizer_input_mode == "approved_discoveries"
    assert payload.provenance.anchor_input is not None
    assert payload.provenance.anchor_snap is not None
    assert payload.provenance.anchor_snap.node_id == "site-1"


def test_run_stages_three_canonical_stages(sample_bundle: dict[str, Any]) -> None:
    payload = build_dashboard_payload_dto(bundle=sample_bundle)
    stages = {row.stage for row in payload.run_stages}
    assert stages == {"pipeline", "landintel", "tribunal"}


def test_anchored_summary_recommendation_badge_maps_verdict(
    sample_bundle: dict[str, Any],
) -> None:
    payload = build_dashboard_payload_dto(bundle=sample_bundle)
    assert payload.anchored_summary.recommendation_badge == "conditional"
    assert payload.anchored_summary.executive_summary.startswith("Anchored run")
    # Tribunal completed and approved candidates exist → only "Review memo"
    assert "Review investment memo" in payload.anchored_summary.next_actions


# ---------------------------------------------------------------------------
# Phase-2 markers (until ported)
# ---------------------------------------------------------------------------


def test_phase_2_fields_emitted_as_empty_defaults(
    sample_bundle: dict[str, Any],
) -> None:
    """Phase-2 transformations live in the frontend transformer until ported.
    The backend ships safe defaults so the contract still validates."""
    payload = build_dashboard_payload_dto(bundle=sample_bundle)
    assert payload.map_points == []
    assert payload.map_arcs == []
    assert payload.temporal_phases == []
    assert payload.devex is None
    assert isinstance(payload.gas_upgrading, GasUpgradingContext)
    assert payload.partial is True


# ---------------------------------------------------------------------------
# Pydantic round-trip
# ---------------------------------------------------------------------------


def test_payload_round_trips_through_pydantic(sample_bundle: dict[str, Any]) -> None:
    """The emitted JSON must re-parse into the same Pydantic model — proves
    the model is self-consistent and the wire format is stable."""
    payload = build_dashboard_payload_dto(bundle=sample_bundle)
    dumped = payload.model_dump(by_alias=True)
    reparsed = DashboardPayload.model_validate(dumped)
    assert reparsed.meta.run_ref == payload.meta.run_ref
    assert reparsed.financial.post_tax_roi_pct == payload.financial.post_tax_roi_pct
    assert reparsed.tribunal_summary.verdict == payload.tribunal_summary.verdict
