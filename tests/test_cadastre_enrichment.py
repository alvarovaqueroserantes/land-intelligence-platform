"""Cadastre enrichment — offline tests for the resolve→apply pass, the
orchestrator hook (flag-gated), and strict-location-gate acceptance.
"""
from __future__ import annotations

from types import SimpleNamespace

from src.agentic_layer.services.cadastre.base import CadastreParcel
from src.agentic_layer.services.cadastre.enrichment import enrich_candidate


class _StubAdapter:
    protocol = "stub"
    authority = "Test Registry"

    def __init__(self, parcel: CadastreParcel | None):
        self._parcel = parcel

    def resolve_parcel(self, latitude: float, longitude: float) -> CadastreParcel | None:
        return self._parcel


def test_enrich_applies_authoritative_fields_and_snaps_coord():
    parcel = CadastreParcel(
        cadastral_reference="CAD-1",
        boundary_geojson='{"type":"Polygon","coordinates":[]}',
        latitude=40.0,
        longitude=-3.0,
        area_sqm=900.0,
        land_use="residential",
        tenure="freehold",
        legal_status="registered",
        source_authority="Example Cadastre",
    )
    c = {"latitude": 40.4, "longitude": -3.7}  # approximate listing coord
    assert enrich_candidate(c, _StubAdapter(parcel)) is True
    assert c["cadastral_reference"] == "CAD-1"
    assert c["registered_area_sqm"] == 900.0
    assert c["area_sqm"] == 900.0  # backfilled since listing had none
    assert c["land_use_official"] == "residential"
    assert c["tenure_type"] == "freehold"
    assert c["legal_status"] == "registered"
    assert c["cadastre_source_authority"] == "Example Cadastre"
    assert c["geocode_source"] == "cadastre"
    assert (c["latitude"], c["longitude"]) == (40.0, -3.0)  # snapped to parcel centroid


def test_enrich_no_coords_or_non_specific_returns_false():
    assert enrich_candidate({}, _StubAdapter(CadastreParcel(cadastral_reference="R", latitude=1.0, longitude=2.0))) is False
    # parcel with no reference/location → not specific → not applied
    c = {"latitude": 1.0, "longitude": 2.0}
    assert enrich_candidate(c, _StubAdapter(CadastreParcel(area_sqm=10.0))) is False
    assert "cadastral_reference" not in c


def test_strict_location_gate_accepts_cadastre():
    from src.agentic_layer.agents.relational_kg_graft import _is_accurately_located

    assert _is_accurately_located(
        {
            "geocode_source": "cadastre",
            "latitude": 40.0,
            "longitude": -3.0,
            "listing_url": "https://portal.example/listing/9",
        }
    )


def test_orchestrator_cadastre_hook_flag_gated(monkeypatch):
    from src.agentic_layer.land_discovery_orchestrator import LandDiscoveryOrchestrator

    orch = LandDiscoveryOrchestrator()
    parcel = CadastreParcel(cadastral_reference="R-1", latitude=51.9, longitude=19.1, area_sqm=800.0)
    monkeypatch.setattr(orch, "_cadastre_adapter_for", lambda iso: _StubAdapter(parcel))
    ctx = SimpleNamespace(country_iso2="XX")
    state = {"land_candidates": [{"latitude": 51.91, "longitude": 19.11}]}

    monkeypatch.delenv("REOS_CADASTRE_ENABLED", raising=False)
    orch._enrich_with_cadastre(ctx, state)
    assert "cadastral_reference" not in state["land_candidates"][0]  # flag off → no-op

    monkeypatch.setenv("REOS_CADASTRE_ENABLED", "1")
    orch._enrich_with_cadastre(ctx, state)
    assert state["land_candidates"][0]["cadastral_reference"] == "R-1"
    assert state["land_candidates"][0]["geocode_source"] == "cadastre"
