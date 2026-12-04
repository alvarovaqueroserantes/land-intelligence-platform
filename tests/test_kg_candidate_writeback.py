"""Tests for the discovery→cross-run-KG write-back (Neo4j accumulation)."""
from __future__ import annotations

import pytest

from src.agentic_layer.services import kg_candidate_writeback as wb


class _FakeStore:
    """Captures upserts; mirrors the KGStoreInterface.upsert_entity contract."""

    def __init__(self) -> None:
        self.upserts: list[tuple[str, str]] = []

    def upsert_entity(self, entity, *, run_ref: str):
        self.upserts.append((entity.entity_id, run_ref))
        return entity


def _candidate(**over):
    base = {
        "candidate_id": "c1",
        "company_name": "Harn Len Corporation Bhd",
        "category": "residential_land",
        "lat": 1.46538,
        "lon": 103.760494,
        "estimated_gdv": 900.0,
        "location_identity": {
            "country_iso2": "MY",
            "industry_code": "10.41",
            "industry_label": "Prime land production",
            "address_line": "Jln Kilang",
        },
    }
    base.update(over)
    return base


def test_candidate_to_entity_maps_core_fields():
    ent = wb.candidate_to_entity(_candidate(), run_ref="R1")
    assert ent is not None
    assert ent.canonical_name == "Harn Len Corporation Bhd"
    assert ent.country_iso2 == "MY"
    assert ent.asset_class == "residential_land"
    assert ent.latitude == pytest.approx(1.46538)
    assert ent.longitude == pytest.approx(103.760494)
    assert ent.industry_code == "10.41"
    assert ent.first_seen_run_ref == "R1"
    # monthly gdv → tpd
    assert ent.volume_gdv_known == pytest.approx(30.0)


def test_candidate_to_entity_maps_rich_fields():
    c = _candidate(
        valuation_citation="90 MT/hr at Ledang Mas, Region A",
        website="https://example.com",
        phone="+60 7-123 4567",
        evidence_link="https://maps.google.com/?cid=123",
        land_relevance_score=0.88,
        confidence_score=0.5,
        reasoning="x" * 400,  # long → truncated to ~280
        rating=4.2,
        reviews_count=37,
    )
    ent = wb.candidate_to_entity(c, run_ref="R1")
    assert ent.estimated_gdv == pytest.approx(900.0)
    assert ent.valuation_citation == "90 MT/hr at Ledang Mas, Region A"
    assert ent.website == "https://example.com"
    assert ent.phone == "+60 7-123 4567"
    assert ent.evidence_url == "https://maps.google.com/?cid=123"
    assert ent.land_relevance_score == pytest.approx(0.88)
    assert ent.confidence_score == pytest.approx(0.5)
    assert ent.rating == pytest.approx(4.2)
    assert ent.reviews_count == 37
    assert ent.assessment_summary is not None and len(ent.assessment_summary) <= 281


def test_unknown_placeholders_are_dropped_not_shown():
    c = _candidate()
    c["location_identity"]["locality"] = "Unknown"
    c["location_identity"]["address_line"] = "Address not recorded"
    ent = wb.candidate_to_entity(c, run_ref="R1")  # reverse-geocode off by default
    assert ent.locality is None  # "Unknown" is not surfaced as a real value
    assert ent.address_line is None


def test_reverse_geocode_fills_locality_when_enabled(monkeypatch):
    from src.agentic_layer.services.google_geocode import ReverseGeocode

    class _StubGeocoder:
        def resolve(self, lat, lon):
            return ReverseGeocode(
                country_iso2="MY", locality="Example Site", region="Region A",
                formatted_address="Example Site, Region A, CountryA", place_id="PID1",
            )

    monkeypatch.setenv("REOS_KG_REVERSE_GEOCODE", "1")
    monkeypatch.setattr(wb, "_geocoder", lambda: _StubGeocoder())
    c = _candidate()
    c["location_identity"]["locality"] = "Unknown"  # forces the geocode path
    ent = wb.candidate_to_entity(c, run_ref="R1")
    assert ent.locality == "Example Site"
    assert ent.region == "Region A"
    assert ent.formatted_address == "Example Site, Region A, CountryA"
    assert ent.place_id == "PID1"


def test_geocode_resolve_parses_address_components():
    from src.agentic_layer.services.google_geocode import GoogleReverseGeocoder

    body = {
        "status": "OK",
        "results": [
            {
                "formatted_address": "Jln Kilang, 81000 Example Site, Region A, CountryA",
                "place_id": "ChIJabc",
                "address_components": [
                    {"long_name": "Example Site", "short_name": "Example Site", "types": ["locality"]},
                    {"long_name": "Region A", "short_name": "JHR", "types": ["administrative_area_level_1"]},
                    {"long_name": "CountryA", "short_name": "MY", "types": ["country"]},
                ],
            }
        ],
    }
    rg = GoogleReverseGeocoder._extract_components(body)
    assert rg is not None
    assert rg.country_iso2 == "MY"
    assert rg.locality == "Example Site"
    assert rg.region == "Region A"
    assert rg.formatted_address.startswith("Jln Kilang")
    assert rg.place_id == "ChIJabc"


def test_coords_fall_back_to_location_identity():
    c = _candidate(lat=None, lon=None)
    c["location_identity"]["latitude"] = 2.0
    c["location_identity"]["longitude"] = 104.0
    ent = wb.candidate_to_entity(c, run_ref="R1")
    assert ent is not None and ent.latitude == 2.0 and ent.longitude == 104.0


def test_rows_without_name_or_coords_are_skipped():
    assert wb.candidate_to_entity({"lat": 1.0, "lon": 2.0}, run_ref="R1") is None  # no name
    assert wb.candidate_to_entity(_candidate(lat=None, lon=None, location_identity={}), run_ref="R1") is None


def test_same_facility_gets_stable_id_for_merge():
    a = wb.candidate_to_entity(_candidate(candidate_id="a"), run_ref="R1")
    b = wb.candidate_to_entity(_candidate(candidate_id="b"), run_ref="R2")
    assert a.entity_id == b.entity_id  # deterministic UUID5 → MERGE, not duplicate


def test_promote_registry_upserts_approved(monkeypatch):
    monkeypatch.setenv("REOS_KG_CROSS_RUN_WRITEBACK", "1")
    store = _FakeStore()
    registry = {"candidates": [_candidate(candidate_id="c1"), _candidate(candidate_id="c2", company_name="PeerC Kempas", lat=1.5, lon=103.7), {"company_name": "no coords"}]}
    counts = wb.promote_registry_to_kg(registry, "RUN9", kg_store=store)
    assert counts["read"] == 3
    assert counts["upserted"] == 2
    assert counts["skipped"] == 1  # the no-coords row
    assert all(rr == "RUN9" for _, rr in store.upserts)


def test_flag_off_is_a_noop(monkeypatch):
    monkeypatch.setenv("REOS_KG_CROSS_RUN_WRITEBACK", "0")
    store = _FakeStore()
    counts = wb.promote_registry_to_kg({"candidates": [_candidate()]}, "RUN9", kg_store=store)
    assert counts == {"read": 0, "upserted": 0, "skipped": 0, "errors": 0}
    assert store.upserts == []
