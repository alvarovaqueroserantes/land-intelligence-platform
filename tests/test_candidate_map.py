"""B — Flow-1 candidate map GeoJSON builder (hermetic; stub KG, no I/O)."""

from __future__ import annotations

from types import SimpleNamespace

from src.runtime.swarm.candidate_map import candidate_geojson


def _entity(**kw):
    base = dict(
        entity_id="e",
        canonical_name="Acme",
        entity_type="company",
        asset_class="industrial_land",
        country_iso2="MY",
        latitude=1.5,
        longitude=103.7,
        locality=None,
        region=None,
        volume_gdv_known=None,
        industry_label=None,
        first_seen_run_ref=None,
        last_seen_run_ref=None,
    )
    base.update(kw)
    return SimpleNamespace(**base)


class _StubKG:
    def __init__(self, entities):
        self._e = entities

    def all_entities(self):
        return self._e


def test_geojson_shape_and_skips_ungeocoded():
    kg = _StubKG(
        [
            _entity(entity_id="a", latitude=1.5, longitude=103.7),
            _entity(entity_id="b", latitude=None, longitude=None),  # dropped
        ]
    )
    fc = candidate_geojson(kg_store=kg)
    assert fc["type"] == "FeatureCollection"
    assert len(fc["features"]) == 1
    feat = fc["features"][0]
    assert feat["geometry"]["type"] == "Point"
    assert feat["geometry"]["coordinates"] == [103.7, 1.5]  # [lon, lat]
    assert feat["properties"]["entityId"] == "a"
    assert feat["properties"]["assetClass"] == "industrial_land"


def test_filters_by_asset_class_and_country():
    kg = _StubKG(
        [
            _entity(entity_id="p", asset_class="industrial_land", country_iso2="MY"),
            _entity(entity_id="f", asset_class="residential_land", country_iso2="MY"),
            _entity(entity_id="br", asset_class="industrial_land", country_iso2="BR"),
        ]
    )
    assert {
        f["properties"]["entityId"]
        for f in candidate_geojson(kg_store=kg, asset_class="industrial_land")["features"]
    } == {"p", "br"}
    assert {
        f["properties"]["entityId"]
        for f in candidate_geojson(kg_store=kg, country_iso2="MY")["features"]
    } == {"p", "f"}
    assert {
        f["properties"]["entityId"]
        for f in candidate_geojson(
            kg_store=kg, asset_class="industrial_land", country_iso2="my"
        )["features"]
    } == {"p"}


def test_summary_counts():
    kg = _StubKG(
        [
            _entity(asset_class="industrial_land", country_iso2="MY"),
            _entity(asset_class="industrial_land", country_iso2="MY"),
            _entity(asset_class="residential_land", country_iso2="ID"),
        ]
    )
    summary = candidate_geojson(kg_store=kg)["summary"]
    assert summary["total"] == 3
    assert summary["byAssetClass"]["industrial_land"] == 2
    assert summary["byCountry"]["MY"] == 2


def test_limit_caps_features():
    kg = _StubKG([_entity(entity_id=str(i)) for i in range(10)])
    assert len(candidate_geojson(kg_store=kg, limit=4)["features"]) == 4


def test_empty_kg_is_safe():
    fc = candidate_geojson(kg_store=_StubKG([]))
    assert fc["features"] == []
    assert fc["summary"]["total"] == 0
