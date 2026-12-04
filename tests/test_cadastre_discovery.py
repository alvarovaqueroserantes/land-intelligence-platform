"""Cadastre auto-discovery — offline unit tests (no network, no country logic).

Proves the self-sustaining layer detects a country's authoritative endpoint from
open geospatial *standards* alone: a WFS GetCapabilities advertising a cadastral
FeatureType → inspire_wfs; an OGC API /collections listing a parcel collection →
ogc_api_features; a service with neither → None (universal OSM stays in charge);
and a verified config is written as a DRAFT (never live). All fixtures are generic.
"""
from __future__ import annotations

import yaml

from src.agentic_layer.services.cadastre.discovery import (
    CadastreDiscoveryAgent,
    probe_ogc_collections,
    probe_wfs_capabilities,
)

_WFS_CAPS = """<wfs:WFS_Capabilities xmlns:wfs="http://www.opengis.net/wfs/2.0"
    xmlns:cp="urn:x-inspire:specification:gmlas:CadastralParcels:3.0">
  <wfs:FeatureTypeList>
    <wfs:FeatureType><wfs:Name>gn:GeographicalNames</wfs:Name><wfs:Title>Names</wfs:Title></wfs:FeatureType>
    <wfs:FeatureType><wfs:Name>cp:CadastralParcel</wfs:Name><wfs:Title>Cadastral Parcels</wfs:Title></wfs:FeatureType>
  </wfs:FeatureTypeList>
</wfs:WFS_Capabilities>"""

_OGC_COLLECTIONS = {
    "collections": [
        {"id": "addresses", "title": "Addresses"},
        {"id": "cadastralparcels", "title": "Cadastral Parcels"},
    ]
}


def test_probe_wfs_detects_cadastral_featuretype():
    frag = probe_wfs_capabilities(_WFS_CAPS)
    assert frag is not None
    assert frag["protocol"] == "inspire_wfs"
    assert frag["layer"] == "cp:CadastralParcel"


def test_probe_wfs_none_when_no_parcel_layer():
    caps = _WFS_CAPS.replace("cp:CadastralParcel", "gn:OtherLayer").replace("Cadastral Parcels", "Other")
    assert probe_wfs_capabilities(caps) is None
    assert probe_wfs_capabilities("<not-xml") is None


def test_probe_ogc_detects_parcel_collection():
    frag = probe_ogc_collections(_OGC_COLLECTIONS)
    assert frag is not None
    assert frag["protocol"] == "ogc_api_features"
    assert frag["layer"] == "cadastralparcels"


def test_probe_ogc_none_when_no_parcel_collection():
    assert probe_ogc_collections({"collections": [{"id": "roads"}]}) is None
    assert probe_ogc_collections("nope") is None


def test_probe_endpoint_prefers_wfs(monkeypatch):
    agent = CadastreDiscoveryAgent()
    monkeypatch.setattr(agent, "_get_text", lambda url, params=None: _WFS_CAPS)
    monkeypatch.setattr(agent, "_get_json", lambda url, params=None: _OGC_COLLECTIONS)
    frag = agent.probe_endpoint("https://geo.example/cadastre/wfs?foo=bar")
    assert frag["protocol"] == "inspire_wfs"
    assert frag["endpoint"] == "https://geo.example/cadastre/wfs"  # query stripped
    assert frag["discovered_via"] == "wfs_get_capabilities"


def test_probe_endpoint_ogc_when_not_wfs(monkeypatch):
    agent = CadastreDiscoveryAgent()
    monkeypatch.setattr(agent, "_get_text", lambda url, params=None: "<html>not a wfs</html>")
    monkeypatch.setattr(agent, "_get_json", lambda url, params=None: _OGC_COLLECTIONS)
    frag = agent.probe_endpoint("https://geo.example/ogc")
    assert frag["protocol"] == "ogc_api_features"
    assert frag["discovered_via"] == "ogc_api_collections"


def test_probe_endpoint_none_for_unrelated_service(monkeypatch):
    agent = CadastreDiscoveryAgent()
    monkeypatch.setattr(agent, "_get_text", lambda url, params=None: "<html/>")
    monkeypatch.setattr(agent, "_get_json", lambda url, params=None: {"collections": []})
    assert agent.probe_endpoint("https://example.com/") is None
    assert agent.probe_endpoint("") is None


def test_search_skipped_without_key(monkeypatch):
    monkeypatch.delenv("BRAVE_SEARCH_API_KEY", raising=False)
    assert CadastreDiscoveryAgent().search_candidates("Someland", "ZZ") == []


def test_discover_and_draft_writes_review_file(tmp_path, monkeypatch):
    monkeypatch.setenv("REOS_CADASTRE_DRAFT_DIR", str(tmp_path))
    agent = CadastreDiscoveryAgent()
    monkeypatch.setattr(agent, "search_candidates", lambda name, iso2: [])
    monkeypatch.setattr(agent, "probe_endpoint", lambda url: {
        "protocol": "inspire_wfs", "endpoint": "https://geo.example/wfs",
        "layer": "cp:CadastralParcel", "capabilities": {"geometry": True},
        "discovered_via": "wfs_get_capabilities",
    })
    path = agent.discover_and_draft("ZZ", "Someland", candidate_urls=["https://geo.example/wfs"])
    assert path is not None and path.exists()
    body = path.read_text(encoding="utf-8")
    assert "DRAFT" in body  # explicitly a draft, not a live config
    data = yaml.safe_load(body)
    assert data["ZZ"]["protocol"] == "inspire_wfs"
    assert data["ZZ"]["_discovery"]["status"] == "unverified_draft"


def test_discover_returns_none_when_nothing_verifies(monkeypatch):
    agent = CadastreDiscoveryAgent()
    monkeypatch.setattr(agent, "search_candidates", lambda name, iso2: ["https://x", "https://y"])
    monkeypatch.setattr(agent, "probe_endpoint", lambda url: None)
    assert agent.discover("ZZ", "Someland") is None
    assert agent.discover_and_draft("ZZ", "Someland") is None
