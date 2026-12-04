"""Cluster investment thesis — spatial clustering + combined thesis + persistence."""
from __future__ import annotations

from types import SimpleNamespace

from src.agentic_layer.agents.modular_investment_thesis_agent import ModularInvestmentThesisAgent
from src.agentic_layer.services.cluster_theses import build_cluster_theses, persist_clusters
from src.agentic_layer.services.spatial_clustering import cluster_parcels


def _p(eid, lat, lon, *, suit=0.9, suitable=True, gdv=100000.0, ref=None, area=1000.0):
    return {
        "entity_id": eid,
        "latitude": lat,
        "longitude": lon,
        "country_iso2": "XX",
        "modular_suitability_score": suit,
        "modular_suitable": suitable,
        "gdv": gdv,
        "registered_area_sqm": area,
        "cadastral_reference": ref or f"REF-{eid}",
        "land_use_official": "residential",
    }


def test_clustering_groups_nearby_and_drops_distant_and_unsuitable():
    parcels = [
        _p("a", 40.400, -3.700),
        _p("b", 40.402, -3.701),
        _p("c", 40.401, -3.699),
        _p("far", 41.5, -4.5),  # ~150 km away → not in the cluster; alone < min_parcels
        _p("bad", 40.4005, -3.6995, suitable=False),  # nearby but not modular-suitable → filtered
    ]
    clusters = cluster_parcels(parcels, max_spacing_km=5.0, min_parcels=3)
    assert len(clusters) == 1
    cl = clusters[0]
    assert cl.parcel_count == 3
    assert {p["entity_id"] for p in cl.parcels} == {"a", "b", "c"}
    assert cl.total_area_sqm == 3000.0
    assert cl.country_iso2 == "XX"
    assert cl.span_km < 1.0  # tightly grouped


def test_no_cluster_when_too_few():
    assert cluster_parcels([_p("a", 40.4, -3.7), _p("b", 40.401, -3.701)], min_parcels=3) == []


class _FakeLLM:
    def __init__(self, text):
        self.text = text
        self.seen = None

    def invoke(self, messages):
        self.seen = messages
        return SimpleNamespace(content=self.text)


def test_cluster_thesis_combines_and_sums_gdv_deterministically():
    clusters = cluster_parcels(
        [_p("a", 40.400, -3.700, gdv=100000), _p("b", 40.402, -3.701, gdv=150000), _p("c", 40.401, -3.699, gdv=200000)],
        min_parcels=3,
    )
    agent = ModularInvestmentThesisAgent()
    fake = _FakeLLM("A 3-parcel modular assembly totalling 3000 m²; combined GDV 450000.")
    thesis = agent.generate_cluster_thesis(clusters[0], llm=fake)
    assert thesis and "assembly" in thesis.lower()
    user_msg = fake.seen[1].content
    assert "Combined GDV (pre-computed sum" in user_msg
    assert "450000" in user_msg  # 100k+150k+200k summed deterministically


class _StubStore:
    def __init__(self):
        self.entities = []
        self.edges = []

    def upsert_entity(self, entity, *, run_ref):
        self.entities.append(entity)
        return entity

    def upsert_edge(self, edge, *, run_ref):
        self.edges.append(edge)
        return edge


def test_persist_clusters_writes_cluster_node_and_adjacency_edges():
    clusters = cluster_parcels(
        [_p("a", 40.400, -3.700), _p("b", 40.402, -3.701), _p("c", 40.401, -3.699)], min_parcels=3
    )
    store = _StubStore()
    n = persist_clusters(store, [(clusters[0], "combined thesis text")], run_ref="r1")
    assert n == 1
    cluster_nodes = [e for e in store.entities if e.entity_type == "parcel_cluster"]
    assert len(cluster_nodes) == 1
    assert cluster_nodes[0].investment_thesis == "combined thesis text"
    # 3 members → 2 chained ADJACENT_TO edges.
    assert len(store.edges) == 2
    assert all(e.predicate == "ADJACENT_TO" for e in store.edges)


def test_build_cluster_theses_end_to_end():
    parcels = [_p("a", 40.400, -3.700), _p("b", 40.402, -3.701), _p("c", 40.401, -3.699)]
    # build_cluster_theses doesn't expose the llm arg, so inject a stub agent.
    stub_agent = SimpleNamespace(generate_cluster_thesis=lambda cluster: "cluster thesis")
    out = build_cluster_theses(parcels, agent=stub_agent, min_parcels=3)
    assert len(out) == 1
    cluster, thesis = out[0]
    assert cluster.parcel_count == 3
    assert thesis == "cluster thesis"
