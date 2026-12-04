"""Phase-0 P0 — the candidate GeoJSON must surface the valuation reasoning so the
cockpit can render it (assessment summary + investment score + GDV), plus the
coordinate provenance (`geocodeSource`) so real geocodes are distinguishable from
~8km H3-centroid fallbacks.
"""
from __future__ import annotations

from src.agentic_layer.schemas.knowledge_graph import KGEntity, derive_entity_id
from src.runtime.swarm.candidate_map import candidate_geojson


class _StubStore:
    def __init__(self, entities):
        self._entities = entities

    def all_entities(self):
        return list(self._entities)


def _entity() -> KGEntity:
    return KGEntity(
        entity_id=derive_entity_id(country_iso2="MY", canonical_name="Example Town Industrial Parcel"),
        canonical_name="Example Town Industrial Parcel",
        entity_type="parcel",
        asset_class="industrial_land",
        country_iso2="MY",
        latitude=1.535,
        longitude=20.53532,
        assessment_summary="Strong catalyst proximity (Example Town airport 4km); rezoning upside.",
        investment_score=0.72,
        gdv=4_200_000.0,
        geocode_source="google_geocoding",
        price_per_sqm=95.0,
    )


def test_geojson_surfaces_reasoning_and_geocode_source():
    fc = candidate_geojson(kg_store=_StubStore([_entity()]))
    features = fc["features"]
    assert len(features) == 1
    props = features[0]["properties"]
    assert props["assessmentSummary"].startswith("Strong catalyst proximity")
    assert props["investmentScore"] == 0.72
    assert props["gdv"] == 4_200_000.0
    assert props["geocodeSource"] == "google_geocoding"


def test_geocode_source_distinguishes_fallback():
    ent = _entity()
    ent.geocode_source = "h3_cell_centroid"
    fc = candidate_geojson(kg_store=_StubStore([ent]))
    props = fc["features"][0]["properties"]
    # A fallback centroid is flagged so the FE can warn on ~8km precision.
    assert props["geocodeSource"] == "h3_cell_centroid"
