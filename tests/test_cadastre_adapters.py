"""Cadastre adapter framework — offline unit tests (no network, no country logic).

Each protocol parses a canned authoritative response into a normalized
CadastreParcel; malformed/empty responses degrade to None; ownership fields are
suppressed unless the source declares the capability; the registry selects by
protocol and degrades gracefully for unknown/absent config. All fixtures are
generic — no real country, endpoint, or localized field name.
"""
from __future__ import annotations

import json

from src.agentic_layer.services.cadastre import CadastreParcel, adapter_for_country
from src.agentic_layer.services.cadastre.inspire_wfs import InspireWfsAdapter
from src.agentic_layer.services.cadastre.national_rest import NationalRestAdapter
from src.agentic_layer.services.cadastre.ogc_api_features import OgcApiFeaturesAdapter

_GML = """<wfs:FeatureCollection xmlns:wfs="http://www.opengis.net/wfs/2.0"
    xmlns:cp="urn:x-inspire:specification:gmlas:CadastralParcels:3.0"
    xmlns:gml="http://www.opengis.net/gml/3.2">
  <wfs:member>
    <cp:CadastralParcel>
      <cp:nationalCadastralReference>CAD-REF-999</cp:nationalCadastralReference>
      <cp:areaValue>850</cp:areaValue>
      <cp:geometry><gml:Polygon><gml:exterior><gml:LinearRing>
        <gml:posList>40.400 -3.700 40.401 -3.700 40.401 -3.699 40.400 -3.699 40.400 -3.700</gml:posList>
      </gml:LinearRing></gml:exterior></gml:Polygon></cp:geometry>
    </cp:CadastralParcel>
  </wfs:member>
</wfs:FeatureCollection>"""

_GEOJSON = {
    "type": "FeatureCollection",
    "features": [
        {
            "type": "Feature",
            "geometry": {
                "type": "Polygon",
                "coordinates": [[[-3.70, 40.40], [-3.70, 40.41], [-3.69, 40.41], [-3.69, 40.40], [-3.70, 40.40]]],
            },
            "properties": {
                "parcel_id": "PARCEL-42",
                "area": 1200,
                "land_use": "residential",
                "owner": "PRIVATE PERSON",
            },
        }
    ],
}


def test_inspire_wfs_parses_gml(monkeypatch):
    a = InspireWfsAdapter(
        endpoint="https://cadastre.example/wfs",
        layer="cp:CadastralParcel",
        field_map={"cadastral_reference": "nationalCadastralReference", "area_sqm": "areaValue"},
        capabilities={"geometry": True, "area": True},
        authority="Example WFS Cadastre",
    )
    monkeypatch.setattr(a, "_fetch_text", lambda url, params=None: _GML)
    p = a.resolve_parcel(latitude=40.4005, longitude=-3.6995)
    assert p is not None
    assert p.cadastral_reference == "CAD-REF-999"
    assert p.area_sqm == 850.0
    assert p.source_authority == "Example WFS Cadastre"
    assert p.boundary_geojson and json.loads(p.boundary_geojson)["type"] == "Polygon"
    assert p.is_specific()


def test_ogc_api_features_maps_and_suppresses_owner_without_capability(monkeypatch):
    a = OgcApiFeaturesAdapter(
        endpoint="https://cadastre.example/ogc",
        layer="parcels",
        field_map={
            "cadastral_reference": "parcel_id",
            "area_sqm": "area",
            "land_use": "land_use",
            "owner_name": "owner",
        },
        capabilities={"geometry": True, "ownership": False},  # ownership NOT open
        authority="Example OGC Cadastre",
    )
    monkeypatch.setattr(a, "_fetch_json", lambda url, params=None: _GEOJSON)
    p = a.resolve_parcel(latitude=40.405, longitude=-3.695)
    assert p.cadastral_reference == "PARCEL-42"
    assert p.area_sqm == 1200.0
    assert p.land_use == "residential"
    assert p.owner_name is None  # suppressed: capability ownership is false


def test_national_rest_delimited(monkeypatch):
    a = NationalRestAdapter(
        endpoint="https://cadastre.example/",
        params={
            "query_template": "?xy={lon},{lat},{srid}&result=id,geom_wkt",
            "response_format": "delimited",
            "srid": "4326",
            "coord_order": "lon_lat",
        },
        authority="Example REST Cadastre",
    )
    resp = "0\nPARCEL-REF-1234|POLYGON((19.10 51.90,19.11 51.90,19.11 51.91,19.10 51.91,19.10 51.90))"
    monkeypatch.setattr(a, "_fetch_text", lambda url, params=None: resp)
    p = a.resolve_parcel(latitude=51.905, longitude=19.105)
    assert p is not None
    assert p.cadastral_reference == "PARCEL-REF-1234"
    assert p.is_specific()


def test_national_rest_json_feature_collection_geom_param(monkeypatch):
    # A geom-point-query API that returns a GeoJSON FeatureCollection: the geom is
    # passed as an encoded HTTP param (not embedded raw in the URL), the nearest
    # feature is selected, and its geometry becomes the authoritative boundary.
    a = NationalRestAdapter(
        endpoint="https://cadastre.example/parcelle",
        field_map={"cadastral_reference": "idu", "area_sqm": "contenance"},
        capabilities={"geometry": True, "area": True},
        authority="Example Geo Cadastre",
        params={"geom_param": "geom", "response_format": "json"},
    )
    fc = {
        "type": "FeatureCollection",
        "features": [
            {
                "type": "Feature",
                "geometry": {"type": "Polygon", "coordinates": [[[2.35, 48.85], [2.35, 48.86], [2.36, 48.86], [2.36, 48.85], [2.35, 48.85]]]},
                "properties": {"idu": "CAD-XYZ", "contenance": 15168},
            }
        ],
    }
    captured: dict = {}

    def _fake_json(url, params=None):
        captured["params"] = params
        return fc

    monkeypatch.setattr(a, "_fetch_json", _fake_json)
    p = a.resolve_parcel(latitude=48.855, longitude=2.355)
    assert p is not None
    assert p.cadastral_reference == "CAD-XYZ"
    assert p.area_sqm == 15168.0
    assert p.boundary_geojson  # geometry extracted from the feature
    assert "geom" in captured["params"] and "Point" in captured["params"]["geom"]  # encoded param


def test_national_rest_delimited_miss_returns_none(monkeypatch):
    a = NationalRestAdapter(endpoint="https://cadastre.example/", params={"response_format": "delimited"})
    monkeypatch.setattr(a, "_fetch_text", lambda url, params=None: "-1 parcel not found")
    assert a.resolve_parcel(latitude=51.9, longitude=19.1) is None


def test_malformed_and_empty_degrade_to_none(monkeypatch):
    wfs = InspireWfsAdapter(endpoint="https://x/wfs", layer="p")
    monkeypatch.setattr(wfs, "_fetch_text", lambda url, params=None: "<not-xml")
    assert wfs.resolve_parcel(latitude=1.0, longitude=2.0) is None
    monkeypatch.setattr(wfs, "_fetch_text", lambda url, params=None: None)  # circuit/timeout
    assert wfs.resolve_parcel(latitude=1.0, longitude=2.0) is None

    ogc = OgcApiFeaturesAdapter(endpoint="https://x", layer="p")
    monkeypatch.setattr(ogc, "_fetch_json", lambda url, params=None: {"features": []})
    assert ogc.resolve_parcel(latitude=1.0, longitude=2.0) is None


def test_registry_selects_and_degrades(monkeypatch):
    # Isolate authoritative selection: disable the universal OSM baseline so an
    # unresolved authoritative config degrades to None (the OSM fallback itself is
    # covered in test_cadastre_overpass.py).
    monkeypatch.setenv("REOS_CADASTRE_UNIVERSAL_OSM", "0")
    # unknown protocol / absent config → None (discovery unaffected)
    assert adapter_for_country({"cadastre": {"protocol": "zzz", "endpoint": "x"}}) is None
    assert adapter_for_country({"no_cadastre": True}) is None
    # missing endpoint → None
    assert adapter_for_country({"cadastre": {"protocol": "ogc_api_features"}}) is None
    # valid → the right adapter with capabilities threaded through
    a = adapter_for_country(
        {"cadastre": {"protocol": "inspire_wfs", "endpoint": "https://x/wfs", "capabilities": {"geometry": True}}}
    )
    assert isinstance(a, InspireWfsAdapter)
    assert a.capabilities() == {"geometry": True}


def test_cadastre_parcel_is_specific_requires_ref_and_location():
    assert CadastreParcel(cadastral_reference="R", latitude=1.0, longitude=2.0).is_specific()
    assert not CadastreParcel(latitude=1.0, longitude=2.0).is_specific()  # no ref
    assert not CadastreParcel(cadastral_reference="R").is_specific()  # no location
