"""Tests for the four specialist agents (roadmap 3.3): Regulatory, Environmental, Community, Contract."""
from __future__ import annotations

from types import SimpleNamespace

import pytest

from src.agentic_layer.graph.agents import community_agent as com_mod
from src.agentic_layer.graph.agents import contract_agent as con_mod
from src.agentic_layer.graph.agents import environmental_agent as env_mod
from src.agentic_layer.graph.agents import regulatory_agent as reg_mod
from src.agentic_layer.graph.agents.community_agent import (
    _deterministic_community_review,
    _parse_llm_community_output,
    community_agent,
)
from src.agentic_layer.graph.agents.contract_agent import (
    _deterministic_contract_review,
    _facility_value_distribution,
    _parse_llm_contract_output,
    _parse_volume_entry,
    contract_agent,
)
from src.agentic_layer.graph.agents.environmental_agent import (
    _deterministic_environmental_review,
    _parse_llm_environmental_output,
    environmental_agent,
)
from src.agentic_layer.graph.agents.regulatory_agent import (
    _deterministic_regulatory_review,
    _parse_llm_regulatory_output,
    regulatory_agent,
)


def _stub_tool(payload):
    """Replace a LangChain StructuredTool with a duck-typed stub.

    `StructuredTool` is a frozen pydantic model so monkeypatching `.invoke`
    directly fails; we swap the module-level symbol with a SimpleNamespace
    that exposes a compatible `.invoke()` method.
    """
    return SimpleNamespace(invoke=lambda _kwargs: payload)


# ── Regulatory Agent ────────────────────────────────────────────────────────


def test_regulatory_deterministic_includes_baseline_permits():
    review = _deterministic_regulatory_review(
        business_projection={"summary": {"marketability_band": "low_carbon"}},
        master_plan={"facilities": [{}, {}, {}]},
    )
    permits = review["permit_requirements"]
    # Land-development baseline approvals: planning permission, zoning, rezoning
    assert any("planning" in p["permit"].lower() for p in permits)
    assert any("zoning" in p["permit"].lower() for p in permits)
    assert any("rezoning" in p["permit"].lower() for p in permits)
    # Low-carbon adds a green-building / sustainability certification permit
    assert any("green-building" in p["permit"].lower() or "sustainability" in p["permit"].lower() for p in permits)
    assert review["regulatory_verdict"] in {"ROUTINE", "STANDARD", "FRICTIONFUL", "BLOCKING"}
    assert 0.0 <= review["regulatory_risk_score"] <= 1.0


def test_regulatory_deterministic_escalates_with_high_carbon_band():
    review = _deterministic_regulatory_review(
        business_projection={"summary": {"marketability_band": "high_carbon"}},
        master_plan={"facilities": []},
    )
    assert review["regulatory_verdict"] == "FRICTIONFUL"
    assert review["regulatory_risk_score"] >= 0.45


def test_regulatory_parser_extracts_structured_sections():
    raw = """\
[REG_FINDINGS]
- The planning-permission framework is mature in the target jurisdiction.
- Rezoning eligibility depends on the municipal land-use registry.
[REG_PERMITS]
- Operating licence : national environment ministry
- Building permit : building-control authority
[REG_RISK]
regulatory_risk_score: 0.38
[REG_VERDICT]
STANDARD
"""
    parsed = _parse_llm_regulatory_output(raw)
    assert len(parsed["findings"]) == 2
    assert parsed["permit_requirements"][0]["permit"] == "Operating licence"
    assert parsed["regulatory_risk_score"] == pytest.approx(0.38)
    assert parsed["regulatory_verdict"] == "STANDARD"


def test_regulatory_parser_clamps_invalid_score():
    raw = """\
[REG_FINDINGS]
- nothing
[REG_RISK]
regulatory_risk_score: 4.7
[REG_VERDICT]
BLOCKING
"""
    parsed = _parse_llm_regulatory_output(raw)
    assert parsed["regulatory_risk_score"] == 1.0
    assert parsed["regulatory_verdict"] == "BLOCKING"


def test_regulatory_agent_node_falls_back_when_no_llm(monkeypatch):
    monkeypatch.setattr(reg_mod, "get_reasoning_llm", lambda: None)

    sample_master_plan = {
        "facilities": [{}, {}],
        "financial_projection": {"projected_revenue_eur": 1_000_000},
    }
    sample_projection = {"summary": {"marketability_band": "low_carbon"}}

    monkeypatch.setattr(reg_mod, "read_master_plan", _stub_tool(sample_master_plan))
    monkeypatch.setattr(reg_mod, "read_business_projection", _stub_tool(sample_projection))

    out = regulatory_agent({"scenario_city": "CityAF", "scenario_country": "CountryD"})
    report = out["agent_reports"]["regulatory_agent"]
    assert report["status"] in {"ok", "warning"}
    assert report["analysis_mode"] == "deterministic_v1"
    assert report["data"]["permit_requirements"], "must produce at least one permit"
    assert "regulatory" in out["audits"]
    assert "regulatory_risk_score" in out["audits"]["regulatory"]["metrics"]


def test_regulatory_agent_skipped_on_missing_artifacts(monkeypatch):
    monkeypatch.setattr(reg_mod, "read_master_plan", _stub_tool({"error": "master_plan_missing"}))
    monkeypatch.setattr(reg_mod, "read_business_projection", _stub_tool({"summary": {}}))
    out = regulatory_agent({})
    assert out["agent_reports"]["regulatory_agent"]["status"] == "skipped"
    assert any("Regulatory agent skipped" in w for w in out["warnings"])


# ── Environmental Agent ─────────────────────────────────────────────────────


def test_environmental_deterministic_intrinsic_flags():
    review = _deterministic_environmental_review(
        master_plan={
            "facilities": [{}, {}, {}],
            "business_case_context": {"pipeline_routing": {"pipeline_length_km": 4.0}},
            "financial_projection": {"total_buildable_area_sqm": 120_000.0},
        },
        topo_data={"topological_void_radius_m": 3500},
    )
    # Earthworks-heavy developments always carry soil + drainage risk
    assert "SOIL_CONTAMINATION_RISK" in review["env_risk_flags"]
    assert "DRAINAGE_RUNOFF_RISK" in review["env_risk_flags"]
    # Short access corridor should not trigger LAND_USE_CONFLICT
    assert "LAND_USE_CONFLICT" not in review["env_risk_flags"]
    # Wide void should not trigger COMMUNITY_PROXIMITY
    assert "COMMUNITY_PROXIMITY" not in review["env_risk_flags"]
    assert review["env_verdict"] in {"LOW", "MODERATE", "HIGH", "BLOCKING"}


def test_environmental_deterministic_long_pipeline_flags_landuse():
    review = _deterministic_environmental_review(
        master_plan={
            "facilities": [{}],
            "business_case_context": {"pipeline_routing": {"pipeline_length_km": 18.0}},
            "financial_projection": {"total_buildable_area_sqm": 50_000.0},
        },
        topo_data={"topological_void_radius_m": 800},
    )
    assert "LAND_USE_CONFLICT" in review["env_risk_flags"]
    assert "COMMUNITY_PROXIMITY" in review["env_risk_flags"]
    assert review["env_risk_score"] >= 0.45


def test_environmental_parser_ignores_invalid_flags():
    raw = """\
[ENV_FINDINGS]
- Soil-contamination screening is required.
[ENV_FLAGS]
- SOIL_CONTAMINATION_RISK
- NOT_A_REAL_FLAG
- COMMUNITY_PROXIMITY
[ENV_STAKEHOLDERS]
- Local residents object to construction traffic.
[ENV_RISK]
env_risk_score: 0.55
[ENV_VERDICT]
HIGH
"""
    parsed = _parse_llm_environmental_output(raw)
    assert "SOIL_CONTAMINATION_RISK" in parsed["env_risk_flags"]
    assert "COMMUNITY_PROXIMITY" in parsed["env_risk_flags"]
    assert "NOT_A_REAL_FLAG" not in parsed["env_risk_flags"]
    assert parsed["env_verdict"] == "HIGH"
    assert parsed["env_risk_score"] == pytest.approx(0.55)


def test_environmental_agent_node_falls_back_when_no_llm(monkeypatch):
    monkeypatch.setattr(env_mod, "get_reasoning_llm", lambda: None)
    monkeypatch.setattr(
        env_mod,
        "read_master_plan",
        _stub_tool({
            "facilities": [{}, {}],
            "business_case_context": {"pipeline_routing": {"pipeline_length_km": 6.0}},
            "financial_projection": {"total_buildable_area_sqm": 90_000.0},
        }),
    )
    monkeypatch.setattr(
        env_mod,
        "read_topological_insights",
        _stub_tool({"topological_void_radius_m": 2500}),
    )

    out = environmental_agent({"scenario_city": "Hue", "scenario_country": "CountryB"})
    report = out["agent_reports"]["environmental_agent"]
    assert report["analysis_mode"] == "deterministic_v1"
    assert report["data"]["env_risk_score"] >= 0.0
    assert "environmental" in out["audits"]


# ── Community Agent ────────────────────────────────────────────────────────


def test_community_deterministic_baseline_groups_and_engagement():
    review = _deterministic_community_review(
        master_plan={
            "facilities": [{}],
            "business_case_context": {"pipeline_routing": {"pipeline_length_km": 3.0}},
            "financial_projection": {"total_buildable_area_sqm": 40_000.0},
        },
        business_projection={"summary": {"marketability_band": "moderate"}},
        topo_data={"topological_void_radius_m": 4000},
    )
    # Baseline groups always present
    assert "ADJACENT_RESIDENTS" in review["community_groups_identified"]
    assert "LOCAL_GOVERNMENT" in review["community_groups_identified"]
    # Baseline engagement actions
    assert any("information session" in e.lower() for e in review["engagement_requirements"])
    assert any("grievance" in e.lower() for e in review["engagement_requirements"])
    assert review["social_verdict"] in {"LOW", "MODERATE", "HIGH", "BLOCKING"}
    assert 0.0 <= review["social_risk_score"] <= 1.0


def test_community_long_pipeline_escalates_to_high_with_farmers():
    review = _deterministic_community_review(
        master_plan={
            "facilities": [{}, {}, {}, {}, {}, {}],
            "business_case_context": {"pipeline_routing": {"pipeline_length_km": 18.0}},
            "financial_projection": {"total_buildable_area_sqm": 250_000.0},
        },
        business_projection={"summary": {"marketability_band": "low_carbon"}},
        topo_data={"topological_void_radius_m": 900},
    )
    assert "SMALLHOLDER_FARMERS" in review["community_groups_identified"]
    assert "NGO_ENVIRONMENTAL" in review["community_groups_identified"]
    assert review["social_risk_score"] >= 0.50
    assert review["social_verdict"] in {"HIGH", "BLOCKING"}


def test_community_groups_deduplicated():
    """Repeated escalations should not duplicate groups in the output."""
    review = _deterministic_community_review(
        master_plan={
            "facilities": [{}, {}],
            "business_case_context": {"pipeline_routing": {"pipeline_length_km": 15.0}},
            "financial_projection": {"total_buildable_area_sqm": 200_000.0},
        },
        business_projection={"summary": {"marketability_band": "low_carbon"}},
        topo_data={"topological_void_radius_m": 1000},
    )
    assert len(review["community_groups_identified"]) == len(set(review["community_groups_identified"]))


def test_community_parser_extracts_sections_and_drops_unknown_groups():
    raw = """\
[COM_FINDINGS]
- Residents are well-organised through a neighbourhood council.
- Local government is supportive in principle.
[COM_GROUPS]
- ADJACENT_RESIDENTS
- NOT_A_REAL_GROUP
- TRADITIONAL_LEADERS
[COM_ENGAGEMENT]
- Convene a quarterly liaison meeting with the council.
- Host bilingual community days within 1km buffer.
[COM_RISK]
social_risk_score: 0.62
[COM_VERDICT]
HIGH
"""
    parsed = _parse_llm_community_output(raw)
    assert "ADJACENT_RESIDENTS" in parsed["community_groups_identified"]
    assert "TRADITIONAL_LEADERS" in parsed["community_groups_identified"]
    assert "NOT_A_REAL_GROUP" not in parsed["community_groups_identified"]
    assert parsed["social_verdict"] == "HIGH"
    assert parsed["social_risk_score"] == pytest.approx(0.62)
    assert len(parsed["engagement_requirements"]) == 2


def test_community_parser_clamps_invalid_score():
    raw = """\
[COM_FINDINGS]
- nothing
[COM_RISK]
social_risk_score: 3.4
[COM_VERDICT]
BLOCKING
"""
    parsed = _parse_llm_community_output(raw)
    assert parsed["social_risk_score"] == 1.0
    assert parsed["social_verdict"] == "BLOCKING"


def test_community_agent_node_falls_back_when_no_llm(monkeypatch):
    monkeypatch.setattr(com_mod, "get_reasoning_llm", lambda: None)
    monkeypatch.setattr(com_mod, "read_master_plan", _stub_tool({
        "facilities": [{}, {}, {}],
        "business_case_context": {"pipeline_routing": {"pipeline_length_km": 5.0}},
        "financial_projection": {"total_buildable_area_sqm": 80_000.0},
    }))
    monkeypatch.setattr(com_mod, "read_business_projection", _stub_tool({"summary": {"marketability_band": "low_carbon"}}))
    monkeypatch.setattr(com_mod, "read_topological_insights", _stub_tool({"topological_void_radius_m": 2200}))

    out = community_agent({"scenario_city": "CityO", "scenario_country": "CountryA"})
    report = out["agent_reports"]["community_agent"]
    assert report["analysis_mode"] == "deterministic_v1"
    assert report["data"]["community_groups_identified"]
    assert report["data"]["engagement_requirements"]
    assert "community" in out["audits"]


def test_community_agent_skipped_on_missing_artifacts(monkeypatch):
    monkeypatch.setattr(com_mod, "read_master_plan", _stub_tool({"error": "missing"}))
    monkeypatch.setattr(com_mod, "read_business_projection", _stub_tool({"summary": {}}))
    monkeypatch.setattr(com_mod, "read_topological_insights", _stub_tool({}))
    out = community_agent({})
    assert out["agent_reports"]["community_agent"]["status"] == "skipped"
    assert any("Community agent skipped" in w for w in out["warnings"])


# ── Contract Agent ─────────────────────────────────────────────────────────


def test_facility_value_distribution_concentration_detection():
    facilities = [
        {"node_id": "A", "site_value": 90_000, "category": "residential_land"},
        {"node_id": "B", "site_value": 5_000, "category": "industrial_land"},
    ]
    per_facility, concentration, top_share = _facility_value_distribution(facilities, 95_000)
    assert concentration is True
    assert top_share > 60.0
    assert all("share_pct" in entry for entry in per_facility)


def test_facility_value_distribution_falls_back_to_equal_share():
    """When no explicit per-facility value is provided, fall back to equal share."""
    facilities = [{"node_id": "A"}, {"node_id": "B"}, {"node_id": "C"}, {"node_id": "D"}]
    per_facility, concentration, top_share = _facility_value_distribution(facilities, 200_000)
    assert concentration is False
    assert top_share == pytest.approx(25.0, abs=0.1)
    assert all(entry["site_value_y"] == pytest.approx(50_000.0, abs=1.0) for entry in per_facility)


def test_contract_deterministic_diversified_lands_at_standard():
    review = _deterministic_contract_review(
        master_plan={
            "facilities": [
                {"node_id": f"F{i}", "site_value": 30_000, "category": "residential_land"}
                for i in range(5)
            ],
            "financial_projection": {"total_buildable_area_sqm": 150_000},
        },
        business_projection={"summary": {"marketability_band": "moderate"}},
    )
    assert review["contract_verdict"] == "STANDARD"
    assert review["counterparty_concentration_flag"] is False
    # Baseline contract clauses always present
    assert "TAKE_OR_PAY_BUYER" in review["contract_terms_recommended"]
    assert "MIN_VOLUME_FLOOR_SUPPLIER" in review["contract_terms_recommended"]
    assert "LONG_TERM_DURATION" in review["contract_terms_recommended"]


def test_contract_deterministic_concentration_escalates_and_adds_clauses():
    review = _deterministic_contract_review(
        master_plan={
            "facilities": [
                {"node_id": "A", "site_value": 150_000, "category": "residential_land"},
                {"node_id": "B", "site_value": 20_000, "category": "industrial_land"},
            ],
            "financial_projection": {"total_buildable_area_sqm": 170_000},
        },
        business_projection={"summary": {"marketability_band": "low_carbon"}},
    )
    assert review["counterparty_concentration_flag"] is True
    assert review["top_supplier_share_pct"] > 60.0
    assert review["contract_verdict"] in {"FRICTIONFUL", "BLOCKING"}
    # Mitigation clauses should kick in
    assert "EXCLUSIVITY_RADIUS" in review["contract_terms_recommended"]
    assert "LIQUIDATED_DAMAGES" in review["contract_terms_recommended"]
    # CHANGE_IN_LAW for the low_carbon marketability band
    assert "CHANGE_IN_LAW" in review["contract_terms_recommended"]


def test_contract_min_volume_floor_computation():
    """Monthly floor should be 70% of annual / 12 per asset class."""
    review = _deterministic_contract_review(
        master_plan={
            "facilities": [
                {"node_id": "A", "site_value": 120_000, "category": "residential_land"},
                {"node_id": "B", "site_value": 60_000, "category": "industrial_land"},
            ],
            "financial_projection": {"total_buildable_area_sqm": 180_000},
        },
        business_projection={"summary": {"marketability_band": "moderate"}},
    )
    residential = next(v for v in review["min_volume_requirements"] if v["asset_class"] == "residential_land")
    industrial = next(v for v in review["min_volume_requirements"] if v["asset_class"] == "industrial_land")
    # 120_000 * 0.70 / 12 = 7000.0
    assert residential["monthly_tons_floor"] == pytest.approx(7000.0, abs=1.0)
    # 60_000 * 0.70 / 12 = 3500.0
    assert industrial["monthly_tons_floor"] == pytest.approx(3500.0, abs=1.0)
    assert residential["contract_term_years"] == 10


def test_contract_clauses_deduplicated():
    review = _deterministic_contract_review(
        master_plan={
            "facilities": [
                {"node_id": "A", "site_value": 200_000, "category": "residential_land"},
                {"node_id": "B", "site_value": 10_000, "category": "industrial_land"},
            ],
            "financial_projection": {"total_buildable_area_sqm": 210_000},
        },
        business_projection={"summary": {"marketability_band": "low_carbon"}},
    )
    clauses = review["contract_terms_recommended"]
    assert len(clauses) == len(set(clauses))


def test_contract_parser_extracts_sections_and_drops_unknown_clauses():
    raw = """\
[CON_FINDINGS]
- Three vendors control 85% of the land assembly.
[CON_TERMS]
- TAKE_OR_PAY_BUYER
- BOGUS_CLAUSE
- MIN_VOLUME_FLOOR_SUPPLIER
[CON_VOLUMES]
- asset_class=residential_land; monthly_tons_floor=6500.0; contract_term_years=10
- asset_class=industrial_land; monthly_tons_floor=900.0; contract_term_years=7
[CON_RISK]
contract_risk_score: 0.55
counterparty_concentration: true
[CON_VERDICT]
FRICTIONFUL
"""
    parsed = _parse_llm_contract_output(raw)
    assert "TAKE_OR_PAY_BUYER" in parsed["contract_terms_recommended"]
    assert "MIN_VOLUME_FLOOR_SUPPLIER" in parsed["contract_terms_recommended"]
    assert "BOGUS_CLAUSE" not in parsed["contract_terms_recommended"]
    assert len(parsed["min_volume_requirements"]) == 2
    assert parsed["min_volume_requirements"][0]["asset_class"] == "residential_land"
    assert parsed["contract_verdict"] == "FRICTIONFUL"
    assert parsed["counterparty_concentration_flag"] is True
    assert parsed["contract_risk_score"] == pytest.approx(0.55)


def test_contract_volume_entry_parser_rejects_invalid():
    # Missing required keys
    assert _parse_volume_entry("- asset_class=residential_land") is None
    # Non-numeric floor
    assert _parse_volume_entry("- asset_class=residential_land; monthly_tons_floor=abc") is None
    # Negative floor — rejected as non-physical
    assert _parse_volume_entry("- asset_class=residential_land; monthly_tons_floor=-100") is None
    # Valid entry
    out = _parse_volume_entry("- asset_class=residential_land; monthly_tons_floor=5000")
    assert out is not None
    assert out["asset_class"] == "residential_land"
    assert out["monthly_tons_floor"] == 5000.0


def test_contract_agent_node_falls_back_when_no_llm(monkeypatch):
    monkeypatch.setattr(con_mod, "get_reasoning_llm", lambda: None)
    monkeypatch.setattr(con_mod, "read_master_plan", _stub_tool({
        "facilities": [
            {"node_id": "A", "site_value": 60_000, "category": "residential_land"},
            {"node_id": "B", "site_value": 40_000, "category": "industrial_land"},
        ],
        "financial_projection": {"total_buildable_area_sqm": 100_000, "projected_revenue_eur": 5e6},
    }))
    monkeypatch.setattr(con_mod, "read_business_projection", _stub_tool({
        "summary": {"marketability_band": "low_carbon", "estimated_gdv": 8e5}
    }))

    out = contract_agent({"scenario_city": "CityE", "scenario_country": "CountryD"})
    report = out["agent_reports"]["contract_agent"]
    assert report["analysis_mode"] == "deterministic_v1"
    assert report["data"]["contract_terms_recommended"]
    assert report["data"]["min_volume_requirements"]
    assert "contract" in out["audits"]
    assert "top_supplier_share_pct" in out["audits"]["contract"]["metrics"]


def test_contract_agent_skipped_on_missing_artifacts(monkeypatch):
    monkeypatch.setattr(con_mod, "read_master_plan", _stub_tool({"error": "missing"}))
    monkeypatch.setattr(con_mod, "read_business_projection", _stub_tool({"summary": {}}))
    out = contract_agent({})
    assert out["agent_reports"]["contract_agent"]["status"] == "skipped"
    assert any("Contract agent skipped" in w for w in out["warnings"])


# ── Cross-agent integration: full specialist chain ────────────────────────


def test_supervisor_routing_chains_all_six_specialists():
    """Verify the deterministic routing sequence runs through all 4 due-diligence specialists."""
    from src.agentic_layer.graph.agents.supervisor import _deterministic_routing

    state = {
        "pipeline_status": "completed",
        "agent_reports": {
            "data_agent": {"status": "ok"},
            "logistics_agent": {"status": "ok"},
            "chemistry_agent": {"status": "ok"},
        },
        "missing_data_flags": {"blocking": False},
    }
    # Chemistry done → regulatory
    assert _deterministic_routing(state) == "regulatory_agent"
    state["agent_reports"]["regulatory_agent"] = {"status": "ok"}
    assert _deterministic_routing(state) == "environmental_agent"
    state["agent_reports"]["environmental_agent"] = {"status": "ok"}
    assert _deterministic_routing(state) == "community_agent"
    state["agent_reports"]["community_agent"] = {"status": "ok"}
    assert _deterministic_routing(state) == "contract_agent"
    state["agent_reports"]["contract_agent"] = {"status": "ok"}
    assert _deterministic_routing(state) == "debate_tribunal"
