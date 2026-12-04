"""kg_search facet normalization — the bug the swarm hit (country='CountryA',
asset_class='INDUSTRIAL', verbose query) must now return the right entities.
"""
from __future__ import annotations

from pathlib import Path

from src.agentic_layer.schemas.knowledge_graph import KGEntity, derive_entity_id
from src.agentic_layer.services.kg_store import KGStore
from src.api.kg_service import kg_search


def _store(tmp_path: Path) -> KGStore:
    store = KGStore(store_path=tmp_path / "kg.json")
    rows = [
        ("PeerC Estate", "MY", "industrial_land"),
        ("Peer B Logistics Park", "MY", "industrial_land"),
        ("CITYA Residences", "MY", "residential_land"),
        ("CityJ Plaza", "TH", "commercial_land"),
    ]
    for name, iso2, asset in rows:
        store.upsert_entity(
            KGEntity(
                entity_id=derive_entity_id(country_iso2=iso2, canonical_name=name),
                canonical_name=name, entity_type="company", country_iso2=iso2,
                asset_class=asset, first_seen_run_ref="t", land_relevance_score=0.7,
            ),
            run_ref="t",
        )
    return store


def test_full_country_name_and_uppercase_asset_class_match(tmp_path: Path) -> None:
    # The exact shape the swarm sent: full country name + uppercase asset class +
    # a verbose query that matches no entity name.
    data = kg_search(
        kg_store=_store(tmp_path),
        query="INDUSTRIAL land logistics estate CountryA",
        country="CountryA",
        asset_class="INDUSTRIAL_LAND",
    )
    names = {r["name"] for r in data["results"]}
    # MY + industrial_land, despite the noisy query
    assert names == {"PeerC Estate", "Peer B Logistics Park"}


def test_iso2_and_canonical_asset_class_still_work(tmp_path: Path) -> None:
    data = kg_search(kg_store=_store(tmp_path), country="MY", asset_class="industrial_land")
    assert {r["name"] for r in data["results"]} == {"PeerC Estate", "Peer B Logistics Park"}


def test_asset_class_synonym_industrial(tmp_path: Path) -> None:
    data = kg_search(kg_store=_store(tmp_path), country="MY", asset_class="industrial")
    assert {r["name"] for r in data["results"]} == {"PeerC Estate", "Peer B Logistics Park"}


def test_name_token_query_still_narrows(tmp_path: Path) -> None:
    data = kg_search(kg_store=_store(tmp_path), query="PeerC", country="MY")
    assert {r["name"] for r in data["results"]} == {"PeerC Estate"}


def test_free_text_query_no_facets_no_name_hit_returns_empty(tmp_path: Path) -> None:
    # No facets + a query that matches no name → empty (not the whole graph).
    data = kg_search(kg_store=_store(tmp_path), query="nonexistent zzz")
    assert data["results"] == []
