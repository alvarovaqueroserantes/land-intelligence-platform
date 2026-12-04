"""Stage-5 entity-resolution intelligence rules (RelationalKGGraftAgent).

Hermetic: no live Neo4j and no `neo4j` package connection. We mirror
``tests/test_kg_store_neo4j.py`` — a ``Neo4jKGStore`` subclass overrides the
single ``_run`` seam (and reports ``is_ready()==True``) so every
``upsert_entity`` / ``upsert_edge`` is recorded and asserted.

Covered:
  • Rule 2 — an agriculture-zoned parcel < 500 m from a just-rezoned-industrial
    parcel gets ``rezoning_probability="high"`` + a ``REZONING_CANDIDATE_OF``
    edge to the industrial parcel's zoning district (High Rezoning Probability).
  • Rule 1 — two parcels owned by the same company are connected (owner → each
    parcel ``OWNS`` edge; the shared owner is the connected-component hub).
"""

from __future__ import annotations

import asyncio

import pytest

from src.agentic_layer.agents.relational_kg_graft import (
    REZONING_PROXIMITY_M,
    RelationalKGGraftAgent,
)
from src.agentic_layer.schemas.knowledge_graph import KGEdge, KGEntity
from src.agentic_layer.services.kg_store_neo4j import Neo4jKGStore


class RecordingNeo4jKGStore(Neo4jKGStore):
    """Fake Neo4j store: records upserts in memory, never touches a database.

    Bypasses driver construction exactly like ``tests/test_kg_store_neo4j.py``;
    ``upsert_entity`` / ``upsert_edge`` are overridden to record (rather than
    re-deriving Cypher through ``_run``) so the assertions read cleanly off the
    typed ``KGEntity`` / ``KGEdge`` the agent produced."""

    def __init__(self) -> None:
        self._ready = True
        self._driver = object()  # truthy → is_ready() passes
        self._database = "neo4j"
        self.entities: list[KGEntity] = []
        self.edges: list[KGEdge] = []

    # Override the high-level surface (no Cypher needed for these rule tests).
    def upsert_entity(self, entity: KGEntity, *, run_ref: str) -> KGEntity:  # type: ignore[override]
        self.entities.append(entity)
        return entity

    def upsert_edge(self, edge: KGEdge, *, run_ref: str) -> KGEdge:  # type: ignore[override]
        self.edges.append(edge)
        return edge

    # Defensive: any accidental low-level call returns no rows.
    def _run(self, cypher, params=None, *, write=False):  # type: ignore[override]
        return []

    # ── helpers for assertions ────────────────────────────────────────────
    def edges_with(self, predicate: str) -> list[KGEdge]:
        return [e for e in self.edges if e.predicate == predicate.upper()]


def _run_graft(candidates: list[dict]) -> tuple[dict, RecordingNeo4jKGStore]:
    store = RecordingNeo4jKGStore()
    agent = RelationalKGGraftAgent(kg_store=store)
    state = {"land_candidates": candidates, "run_ref": "TEST_RUN"}
    result = asyncio.run(agent.execute(state))
    return result, store


# ──────────────────────────────────────────────────────────────────────────
# Rule 2 — High Rezoning Probability
# ──────────────────────────────────────────────────────────────────────────
def test_rezoning_candidate_flag_for_agri_parcel_near_rezoned_industrial():
    # Two parcels ~150 m apart (well within the 500 m rule): one agriculture,
    # one industrial. The agri parcel must be flagged + linked.
    agri = {
        "candidate_id": "AGRI-1",
        "country_iso2": "MY",
        "h3_index": "8a1f000000001",
        "latitude": 10.89468,
        "longitude": 21.07951,
        "current_zoning_type": "agricultural",
        "title": "Agri lot",
    }
    industrial = {
        "candidate_id": "IND-1",
        "country_iso2": "MY",
        "h3_index": "8a1f000000002",
        "latitude": 1.50100,  # ~111 m north
        "longitude": 103.74050,  # ~55 m east → ~124 m total (< 500 m)
        "current_zoning_type": "industrial",
        "recently_rezoned": True,
        "title": "Industrial lot",
    }

    result, store = _run_graft([agri, industrial])

    # Flag landed on the agri candidate dict.
    assert agri["rezoning_probability"] == "high"
    assert agri.get("rezoning_reference_parcel_id")

    # Exactly one REZONING_CANDIDATE_OF edge: agri parcel → industrial's zoning
    # district.
    rezoning_edges = store.edges_with("REZONING_CANDIDATE_OF")
    assert len(rezoning_edges) == 1
    edge = rezoning_edges[0]
    assert edge.subject_id == RelationalKGGraftAgent._parcel_entity_id(agri)
    assert edge.object_id == agri["rezoning_target_district_id"]
    assert 0.0 < edge.confidence <= 1.0

    assert result["kg_graft_summary"]["rezoning_candidates"] == 1
    assert result["kg_graft_summary"]["neo4j_ready"] is True


def test_no_rezoning_flag_when_parcels_far_apart():
    # Same zonings but ~1.5 km apart → beyond the 500 m rule → no flag/edge.
    agri = {
        "candidate_id": "AGRI-2",
        "country_iso2": "MY",
        "h3_index": "8a1f000000003",
        "latitude": 10.89468,
        "longitude": 21.07951,
        "current_zoning_type": "agricultural",
    }
    far_industrial = {
        "candidate_id": "IND-2",
        "country_iso2": "MY",
        "h3_index": "8a1f000000004",
        "latitude": 1.51500,  # ~1.6 km north
        "longitude": 21.07951,
        "current_zoning_type": "industrial",
        "recently_rezoned": True,
    }

    result, store = _run_graft([agri, far_industrial])

    assert "rezoning_probability" not in agri or agri.get("rezoning_probability") != "high"
    assert store.edges_with("REZONING_CANDIDATE_OF") == []
    assert result["kg_graft_summary"]["rezoning_candidates"] == 0


def test_rezoning_proximity_threshold_is_500m():
    # Guard the documented threshold so a refactor can't silently move it.
    assert REZONING_PROXIMITY_M == 500.0


# ──────────────────────────────────────────────────────────────────────────
# Rule 1 — Same-owner network
# ──────────────────────────────────────────────────────────────────────────
def test_same_owner_parcels_are_connected():
    # Two parcels owned by the same company (discovered weeks apart in the doc's
    # narrative; here in one run) → owner connected to BOTH via OWNS.
    p_a = {
        "candidate_id": "P-A",
        "country_iso2": "MY",
        "h3_index": "8a1f00000000a",
        "latitude": 1.40,
        "longitude": 20.5,
        "owner_name": "XYZ Holdings Ltd",
        "current_zoning_type": "commercial",
        "title": "Plot A",
    }
    p_b = {
        "candidate_id": "P-B",
        "country_iso2": "MY",
        "h3_index": "8a1f00000000b",
        "latitude": 1.42,
        "longitude": 20.5,
        "owner_name": "XYZ Holdings Ltd",  # same owner (legal suffix normalised)
        "current_zoning_type": "commercial",
        "title": "Plot B",
    }

    result, store = _run_graft([p_a, p_b])

    owns_edges = store.edges_with("OWNS")
    # The shared owner is one connected-component hub: same subject id on both.
    owner_subjects = {e.subject_id for e in owns_edges}
    assert len(owner_subjects) == 1, "both parcels must hang off ONE owner node"

    owned_objects = {e.object_id for e in owns_edges}
    assert RelationalKGGraftAgent._parcel_entity_id(p_a) in owned_objects
    assert RelationalKGGraftAgent._parcel_entity_id(p_b) in owned_objects

    # The summary reports the owner-network links (2 parcels → 2 OWNS links).
    assert result["kg_graft_summary"]["owner_network_links"] == 2

    # An owner-company node was upserted.
    owner_id = next(iter(owner_subjects))
    assert any(
        e.entity_id == owner_id and e.entity_type == "company" for e in store.entities
    )


def test_distinct_owners_are_not_networked():
    p_a = {
        "candidate_id": "P-C",
        "country_iso2": "MY",
        "h3_index": "8a1f00000000c",
        "latitude": 1.40,
        "longitude": 20.5,
        "owner_name": "Alpha Estates Ltd",
        "current_zoning_type": "commercial",
    }
    p_b = {
        "candidate_id": "P-D",
        "country_iso2": "MY",
        "h3_index": "8a1f00000000d",
        "latitude": 1.42,
        "longitude": 20.5,
        "owner_name": "Beta Land Bhd",
        "current_zoning_type": "commercial",
    }

    result, _store = _run_graft([p_a, p_b])

    # Each owner owns exactly one parcel → no connected component, no network links.
    assert result["kg_graft_summary"]["owner_network_links"] == 0


# ──────────────────────────────────────────────────────────────────────────
# Graceful degradation — no Neo4j
# ──────────────────────────────────────────────────────────────────────────
def test_graft_dry_runs_when_store_not_ready():
    class NotReadyStore(RecordingNeo4jKGStore):
        def is_ready(self) -> bool:  # type: ignore[override]
            return False

    store = NotReadyStore()
    agent = RelationalKGGraftAgent(kg_store=store)
    agri = {
        "candidate_id": "AGRI-X",
        "country_iso2": "MY",
        "h3_index": "8a1f0000000ff",
        "latitude": 1.50,
        "longitude": 21.07951,
        "current_zoning_type": "agricultural",
    }
    industrial = {
        "candidate_id": "IND-X",
        "country_iso2": "MY",
        "h3_index": "8a1f0000000fe",
        "latitude": 1.5005,
        "longitude": 103.7402,
        "current_zoning_type": "industrial",
        "recently_rezoned": True,
    }
    result = asyncio.run(agent.execute({"land_candidates": [agri, industrial], "run_ref": "R"}))

    # No DB → no upserts, but the rules still COMPUTE (flag on dict + counts).
    assert store.edges == []
    assert agri["rezoning_probability"] == "high"
    assert result["kg_graft_summary"]["neo4j_ready"] is False
    assert result["kg_graft_summary"]["rezoning_candidates"] == 1


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(pytest.main([__file__, "-v"]))
