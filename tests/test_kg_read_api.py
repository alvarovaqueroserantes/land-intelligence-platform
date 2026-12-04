"""KG read API (Flow-1 Graph tab) — `src/api/kg_service.py` + `all_edges()`.

Locks the `{nodes, links}` graph payload + the stats summary the cockpit
``Graph`` tab consumes: server-side filtering (country / asset class / predicate
/ min-confidence / since-run), degree-ranked truncation with a ``truncated``
flag, and the cumulative growth series. Built on the JSON `KGStore` (with an
injected temp path) so the tests never touch the singleton or the inventory
seed.
"""
from __future__ import annotations

from pathlib import Path

from src.agentic_layer.schemas.knowledge_graph import (
    KGEdge,
    KGEntity,
    derive_edge_id,
    derive_entity_id,
)
from src.agentic_layer.services.kg_store import KGStore
from src.api.kg_service import kg_graph, kg_stats


def _entity(name: str, *, country: str, asset_class: str, run: str, **extra: object) -> KGEntity:
    return KGEntity(
        entity_id=derive_entity_id(country_iso2=country, canonical_name=name),
        canonical_name=name,
        entity_type="company",
        country_iso2=country,
        asset_class=asset_class,
        first_seen_run_ref=run,
        **extra,  # type: ignore[arg-type]
    )


def _edge(subj: KGEntity, obj: KGEntity, predicate: str, confidence: float, run: str) -> KGEdge:
    return KGEdge(
        edge_id=derive_edge_id(
            subject_id=subj.entity_id, predicate=predicate, object_id=obj.entity_id
        ),
        subject_id=subj.entity_id,
        predicate=predicate,
        object_id=obj.entity_id,
        confidence=confidence,
        evidence_run_refs=[run],
    )


def _seed_store(tmp_path: Path) -> tuple[KGStore, dict[str, KGEntity]]:
    store = KGStore(store_path=tmp_path / "kg.json")
    a = _entity(
        "Alpha Industrial", country="MY", asset_class="industrial_land", run="20260101T000000Z",
        latitude=3.1, longitude=101.6, land_relevance_score=0.8, industry_label="Industrial estate",
        region="Region B", locality="CityB",
    )
    b = _entity(
        "Beta Homes", country="MY", asset_class="residential_land", run="20260201T000000Z",
        latitude=3.2, longitude=101.7,
    )
    c = _entity(
        "Gamma Industrial", country="TH", asset_class="industrial_land", run="20260301T000000Z",
        latitude=13.7, longitude=100.5,
    )
    for ent in (a, b, c):
        store.upsert_entity(ent, run_ref=ent.first_seen_run_ref or "r")
    # Re-read so we hold the merged (first_seen/last_seen-stamped) instances.
    entities = {e.canonical_name: store.get_entity(e.entity_id) for e in (a, b, c)}
    store.upsert_edge(
        _edge(a, b, "OWNS", 0.9, "20260201T000000Z"),
        run_ref="20260201T000000Z",
    )
    store.upsert_edge(
        _edge(a, c, "NEAR", 0.3, "20260301T000000Z"),
        run_ref="20260301T000000Z",
    )
    return store, entities  # type: ignore[return-value]


# ---------------------------------------------------------------------------
# all_edges()
# ---------------------------------------------------------------------------


def test_all_edges_returns_every_edge(tmp_path: Path) -> None:
    store, _ = _seed_store(tmp_path)
    edges = store.all_edges()
    assert len(edges) == 2
    assert {e.predicate for e in edges} == {
        "OWNS",
        "NEAR",
    }


# ---------------------------------------------------------------------------
# kg_graph — shape + filters + truncation
# ---------------------------------------------------------------------------


def test_kg_graph_shape_and_totals(tmp_path: Path) -> None:
    store, _ = _seed_store(tmp_path)
    out = kg_graph(kg_store=store)
    assert len(out["nodes"]) == 3
    assert len(out["links"]) == 2
    assert out["truncated"] is False
    assert out["total"] == {"nodes": 3, "edges": 2, "matchedNodes": 3}
    node = next(n for n in out["nodes"] if n["label"] == "Alpha Industrial")
    # Alpha touches both edges → degree 2; carries its assessment fields.
    assert node["degree"] == 2
    assert node["assetClass"] == "industrial_land"
    assert node["country"] == "MY"
    assert node["relevance"] == 0.8
    assert node["lat"] == 3.1 and node["lon"] == 101.6
    link = out["links"][0]
    assert set(link) == {"source", "target", "predicate", "confidence", "evidenceRunRefs"}


def test_kg_graph_country_filter(tmp_path: Path) -> None:
    store, _ = _seed_store(tmp_path)
    out = kg_graph(kg_store=store, country="my")  # case-insensitive
    assert {n["country"] for n in out["nodes"]} == {"MY"}
    assert len(out["nodes"]) == 2
    # The MY↔TH NEAR edge is dropped (TH node not in the kept set).
    assert all(link["predicate"] != "NEAR" for link in out["links"])


def test_kg_graph_asset_class_filter(tmp_path: Path) -> None:
    store, _ = _seed_store(tmp_path)
    out = kg_graph(kg_store=store, asset_class="INDUSTRIAL_LAND")  # case-insensitive
    assert {n["assetClass"] for n in out["nodes"]} == {"industrial_land"}
    assert len(out["nodes"]) == 2


def test_kg_graph_predicate_filter(tmp_path: Path) -> None:
    store, _ = _seed_store(tmp_path)
    out = kg_graph(kg_store=store, predicates="near")
    assert len(out["links"]) == 1
    assert out["links"][0]["predicate"] == "NEAR"


def test_kg_graph_min_confidence_filter(tmp_path: Path) -> None:
    store, _ = _seed_store(tmp_path)
    out = kg_graph(kg_store=store, min_confidence=0.5)
    # Only the 0.9 OWNS edge clears the bar; the 0.3 NEAR edge is gone.
    assert len(out["links"]) == 1
    assert out["links"][0]["confidence"] == 0.9


def test_kg_graph_since_run_filter(tmp_path: Path) -> None:
    store, _ = _seed_store(tmp_path)
    out = kg_graph(kg_store=store, since_run="20260201T000000Z")
    labels = {n["label"] for n in out["nodes"]}
    # Alpha (Jan) is excluded; Beta (Feb) + Gamma (Mar) remain.
    assert labels == {"Beta Homes", "Gamma Industrial"}


def test_kg_graph_limit_truncates_by_degree(tmp_path: Path) -> None:
    store, _ = _seed_store(tmp_path)
    out = kg_graph(kg_store=store, limit=1)
    assert out["truncated"] is True
    assert len(out["nodes"]) == 1
    # Highest-degree node (Alpha, degree 2) survives the cap.
    assert out["nodes"][0]["label"] == "Alpha Industrial"
    assert out["total"]["matchedNodes"] == 3


def test_kg_graph_empty_store_is_safe(tmp_path: Path) -> None:
    empty = KGStore(store_path=tmp_path / "empty.json")
    out = kg_graph(kg_store=empty)
    assert out["nodes"] == [] and out["links"] == []
    assert out["truncated"] is False
    assert out["total"] == {"nodes": 0, "edges": 0, "matchedNodes": 0}


# ---------------------------------------------------------------------------
# kg_stats
# ---------------------------------------------------------------------------


def test_kg_stats_counts_and_growth(tmp_path: Path) -> None:
    store, _ = _seed_store(tmp_path)
    stats = kg_stats(kg_store=store)
    assert stats["entityCount"] == 3
    assert stats["edgeCount"] == 2
    assert stats["byAssetClass"] == {"industrial_land": 2, "residential_land": 1}
    assert stats["byCountry"] == {"MY": 2, "TH": 1}
    assert stats["byPredicate"] == {
        "OWNS": 1,
        "NEAR": 1,
    }
    assert stats["byEntityType"] == {"company": 3}
    # Growth is cumulative and monotonic across the three run refs.
    cumulative = [pt["cumulativeNodes"] for pt in stats["growth"]]
    assert cumulative == [1, 2, 3]


# ---------------------------------------------------------------------------
# region/locality fields (drive the cockpit cluster + hull territories)
# ---------------------------------------------------------------------------


def test_kg_graph_nodes_carry_region_and_locality(tmp_path: Path) -> None:
    store, _ = _seed_store(tmp_path)
    out = kg_graph(kg_store=store)
    # Every node exposes the grouping fields (None when the entity lacks them).
    for node in out["nodes"]:
        assert "region" in node and "locality" in node
    alpha = next(n for n in out["nodes"] if n["label"] == "Alpha Industrial")
    assert alpha["region"] == "Region B"
    assert alpha["locality"] == "CityB"


# ---------------------------------------------------------------------------
# focus / ego-expand mode (click-to-expand)
# ---------------------------------------------------------------------------


def test_kg_graph_focus_returns_ego_net(tmp_path: Path) -> None:
    store, entities = _seed_store(tmp_path)
    alpha_id = entities["Alpha Industrial"].entity_id
    out = kg_graph(kg_store=store, focus=alpha_id)
    # Alpha (degree 2) + both neighbours (Beta, Gamma) = 3 nodes, 2 links.
    assert {n["label"] for n in out["nodes"]} == {
        "Alpha Industrial", "Beta Homes", "Gamma Industrial"
    }
    assert len(out["links"]) == 2
    assert out["focus"] == alpha_id
    assert out["truncated"] is False


def test_kg_graph_focus_leaf_node(tmp_path: Path) -> None:
    store, entities = _seed_store(tmp_path)
    beta_id = entities["Beta Homes"].entity_id
    out = kg_graph(kg_store=store, focus=beta_id)
    # Beta only touches Alpha (one OWNS edge).
    assert {n["label"] for n in out["nodes"]} == {"Beta Homes", "Alpha Industrial"}
    assert len(out["links"]) == 1


def test_kg_graph_focus_ignores_filters(tmp_path: Path) -> None:
    store, entities = _seed_store(tmp_path)
    alpha_id = entities["Alpha Industrial"].entity_id
    # A country/asset-class filter that would normally exclude the TH neighbour is
    # ignored in ego mode, so expand always reveals the full neighbourhood.
    out = kg_graph(kg_store=store, focus=alpha_id, country="MY", asset_class="industrial_land")
    assert "Gamma Industrial" in {n["label"] for n in out["nodes"]}


def test_kg_graph_focus_unknown_id_is_empty(tmp_path: Path) -> None:
    store, _ = _seed_store(tmp_path)
    out = kg_graph(kg_store=store, focus="no-such-entity")
    assert out["nodes"] == [] and out["links"] == []
    assert out["focus"] == "no-such-entity"
