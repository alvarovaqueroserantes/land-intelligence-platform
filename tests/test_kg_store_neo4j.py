"""Hermetic tests for the Neo4j KG backbone (B0).

No `neo4j` package connection and no live database are required: the adapter
funnels every read/write through the `_run` seam, so the tests subclass it with
a recording responder and assert on the generated Cypher + parameter shape and
the row→model mapping. The factory-selection and migration-dry-run tests round
out the milestone.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

from src.agentic_layer.schemas.knowledge_graph import KGEdge, KGEntity
from src.agentic_layer.services import kg_store as kg_store_mod
from src.agentic_layer.services.kg_store import KGStore
from src.agentic_layer.services.kg_store_neo4j import Neo4jKGStore, _name_prefix

ROOT = Path(__file__).resolve().parents[1]


# ─────────────────────────────────────────────────────────────────────────
# A recording fake that bypasses driver construction.
# ─────────────────────────────────────────────────────────────────────────
class RecordingNeo4jKGStore(Neo4jKGStore):
    def __init__(self, responder):
        self._responder = responder
        self._calls: list[dict] = []
        self._ready = True
        self._driver = object()  # truthy → is_ready() passes
        self._database = "neo4j"

    def _run(self, cypher, params=None, *, write=False):
        params = params or {}
        self._calls.append({"cypher": cypher, "params": params, "write": write})
        return self._responder(cypher, params, write)


def _entity(**kw) -> KGEntity:
    base = dict(
        entity_id="ent-x",
        canonical_name="Acme Foods Ltd",
        entity_type="company",
        country_iso2="MY",
        asset_class="commercial_land",
    )
    base.update(kw)
    return KGEntity(**base)


# ─────────────────────────────────────────────────────────────────────────
# upsert_entity
# ─────────────────────────────────────────────────────────────────────────
def test_upsert_entity_cypher_shape_and_roundtrip():
    def responder(cypher, params, write):
        # echo the params back as a node map, including the internal-only
        # `name_prefix` + `location` props that must be stripped on read-back.
        return [
            {
                "e": {
                    "entity_id": params["entity_id"],
                    "canonical_name": params["canonical_name"],
                    "entity_type": params["entity_type"],
                    "country_iso2": params["country_iso2"],
                    "asset_class": params["asset_class"],
                    "aliases": params["aliases"],
                    "source_ids": params["source_ids"],
                    "first_seen_run_ref": params["run_ref"],
                    "last_seen_run_ref": params["run_ref"],
                    "latitude": params["latitude"],
                    "longitude": params["longitude"],
                    "name_prefix": params["name_prefix"],  # internal — must be dropped
                    "location": "POINT(...)",  # internal — must be dropped
                }
            }
        ]

    store = RecordingNeo4jKGStore(responder)
    out = store.upsert_entity(_entity(latitude=3.1, longitude=101.6), run_ref="run1")

    assert out.entity_id == "ent-x"
    assert out.canonical_name == "Acme Foods Ltd"
    assert out.latitude == 3.1
    call = store._calls[-1]
    assert call["write"] is True
    assert "MERGE (e:Entity {entity_id: $entity_id})" in call["cypher"]
    # the blocking prefix is computed + passed as a param
    assert call["params"]["name_prefix"] == _name_prefix("Acme Foods Ltd")
    assert call["params"]["name_prefix"] == "acme foods"


def test_upsert_entity_persists_parcel_and_cadastre_fields():
    """Regression: the parcel-economics, geocode-provenance, modular-reasoning,
    and cadastre fields must round-trip through Neo4j. Previously they were set
    on the KGEntity by the graft but silently dropped by the store (absent from
    the param builder + upsert Cypher + read-back whitelist), so every persisted
    parcel showed geocode_source / investment_thesis / cadastral_reference = None."""
    def responder(cypher, params, write):
        # Echo every param back as a node map (what a real MERGE ... RETURN e {.*}
        # yields), so the read-back whitelist is exercised too.
        return [{"e": dict(params)}]

    store = RecordingNeo4jKGStore(responder)
    ent = _entity(
        entity_type="parcel",
        geocode_source="google_geocoding",
        formatted_address="Jl. Surya Pratama, CityV, West RegionN",
        address_line="Jl. Surya Pratama",
        locality="CityV",
        investment_thesis="Strong modular-home fit: flat, near motorway, residential zoning.",
        modular_suitability_score=0.82,
        cadastral_reference="ES-2801-13",
        registered_area_sqm=12345.0,
        land_use_official="residential",
        tenure_type="freehold",
        legal_status="registered",
        permitted_far=1.5,
        cadastre_source_authority="Catastro",
        encumbrances="none registered",
    )
    out = store.upsert_entity(ent, run_ref="run1")

    params = store._calls[-1]["params"]
    cypher = store._calls[-1]["cypher"]
    # 1) written into the param map
    for k in (
        "geocode_source", "formatted_address", "address_line", "locality",
        "investment_thesis", "modular_suitability_score", "cadastral_reference",
        "registered_area_sqm", "land_use_official", "tenure_type", "legal_status",
        "permitted_far", "cadastre_source_authority", "encumbrances",
    ):
        assert k in params, f"{k} missing from write params"
        # 2) written into the upsert Cypher SET clause
        assert f"e.{k} = coalesce(${k}, e.{k})" in cypher, f"{k} missing from SET clause"
    # 3) round-tripped back onto the reconstructed KGEntity
    assert out.geocode_source == "google_geocoding"
    assert out.formatted_address == "Jl. Surya Pratama, CityV, West RegionN"
    assert out.locality == "CityV"
    assert out.investment_thesis and "modular" in out.investment_thesis.lower()
    assert out.modular_suitability_score == 0.82
    assert out.cadastral_reference == "ES-2801-13"
    assert out.registered_area_sqm == 12345.0
    assert out.tenure_type == "freehold"
    assert out.permitted_far == 1.5


def test_upsert_entity_caps_aliases_and_sources_at_32():
    store = RecordingNeo4jKGStore(lambda c, p, w: [])
    ent = _entity(
        aliases=[f"a{i}" for i in range(40)],
        source_ids=[f"s{i}" for i in range(40)],
    )
    store.upsert_entity(ent, run_ref="r")
    params = store._calls[-1]["params"]
    assert len(params["aliases"]) == 32
    assert len(params["source_ids"]) == 32


def test_upsert_entity_fail_soft_when_not_ready():
    store = Neo4jKGStore(ensure_schema=False, uri=None, username=None, password=None)
    assert store.is_ready() is False
    ent = _entity()
    assert store.upsert_entity(ent, run_ref="r") is ent
    assert store.get_entity("ent-x") is None
    assert store.entity_count() == 0
    assert store.edge_count() == 0
    assert store.all_entities() == []
    assert store.get_hints_for_geography(country_iso2="MY") == []


# ─────────────────────────────────────────────────────────────────────────
# upsert_edge
# ─────────────────────────────────────────────────────────────────────────
def test_upsert_edge_interpolates_predicate_and_weights():
    def responder(cypher, params, write):
        return [
            {
                "edge_id": params["edge_id"],
                "subject_id": params["subject_id"],
                "predicate": "ANCHORED_BY",
                "object_id": params["object_id"],
                "confidence": params["confidence"],
                "evidence_run_refs": params["run_refs"],
            }
        ]

    store = RecordingNeo4jKGStore(responder)
    edge = KGEdge(
        edge_id="e1",
        subject_id="a",
        predicate="ANCHORED_BY",
        object_id="b",
        confidence=0.8,
    )
    out = store.upsert_edge(edge, run_ref="run1")
    assert out.confidence == 0.8
    call = store._calls[-1]
    assert "MERGE (s)-[r:`ANCHORED_BY`]->(o)" in call["cypher"]
    assert call["write"] is True
    assert call["params"]["run_refs"] == ["run1"]
    assert call["params"]["n_new"] == 1


def test_upsert_edge_drops_invalid_predicate_without_query():
    store = RecordingNeo4jKGStore(lambda c, p, w: [])
    good = KGEdge(
        edge_id="e1",
        subject_id="a",
        predicate="OWNS",
        object_id="b",
        confidence=0.5,
    )
    # model_copy bypasses field validation → simulate a corrupted predicate.
    bad = good.model_copy(update={"predicate": "BOGUS_PREDICATE"})
    n_before = len(store._calls)
    out = store.upsert_edge(bad, run_ref="r")
    assert out.predicate == "BOGUS_PREDICATE"  # returned unchanged
    assert len(store._calls) == n_before  # no Cypher issued


# ─────────────────────────────────────────────────────────────────────────
# hints + blocking
# ─────────────────────────────────────────────────────────────────────────
def test_get_hints_sorted_desc_and_params_normalized():
    def responder(cypher, params, write):
        return [
            {
                "entity_id": "a",
                "canonical_name": "A",
                "entity_type": "company",
                "country_iso2": "MY",
                "asset_class": "residential_land",
                "related_predicates": ["OWNS", "ANCHORED_BY"],
                "related_run_count": 2,
            },
            {
                "entity_id": "b",
                "canonical_name": "B",
                "entity_type": "company",
                "country_iso2": "MY",
                "asset_class": "residential_land",
                "related_predicates": ["OWNS"],
                "related_run_count": 5,
            },
        ]

    store = RecordingNeo4jKGStore(responder)
    hints = store.get_hints_for_geography(country_iso2="my", asset_class="residential_land")
    assert [h.entity_id for h in hints] == ["b", "a"]  # sorted by run-count desc
    # predicates re-sorted for stable output
    assert hints[1].related_predicates == [
        "ANCHORED_BY",
        "OWNS",
    ]
    # country upper-cased, category lower-cased before the query
    assert store._calls[-1]["params"] == {"country": "MY", "category": "residential_land"}


def test_blocking_empty_prefix_short_circuits():
    store = RecordingNeo4jKGStore(lambda c, p, w: [])
    n_before = len(store._calls)
    assert store.iter_entities_for_blocking(country="MY", prefix="") == []
    assert len(store._calls) == n_before  # no query


def test_blocking_passes_prefix_type_and_country():
    def responder(cypher, params, write):
        return [
            {
                "e": {
                    "entity_id": "ent-x",
                    "canonical_name": "Acme Foods",
                    "entity_type": "company",
                    "country_iso2": "MY",
                }
            }
        ]

    store = RecordingNeo4jKGStore(responder)
    out = store.iter_entities_for_blocking(country="my", prefix="acme foods", entity_type="company")
    assert [e.entity_id for e in out] == ["ent-x"]
    params = store._calls[-1]["params"]
    assert params == {"prefix": "acme foods", "entity_type": "company", "country": "MY"}


# ─────────────────────────────────────────────────────────────────────────
# counts + index hash + all_entities
# ─────────────────────────────────────────────────────────────────────────
def test_counts_and_all_entities():
    def responder(cypher, params, write):
        if "count(e)" in cypher:
            return [{"n": 7}]
        if "count(r)" in cypher:
            return [{"n": 3}]
        if "RETURN e {.*} AS e" in cypher:
            return [
                {"e": {"entity_id": "a", "canonical_name": "A", "entity_type": "company"}},
                {"e": {"entity_id": "b", "canonical_name": "B", "entity_type": "parcel"}},
            ]
        return []

    store = RecordingNeo4jKGStore(responder)
    assert store.entity_count() == 7
    assert store.edge_count() == 3
    ents = store.all_entities()
    assert {e.entity_id for e in ents} == {"a", "b"}


def test_store_index_hash_matches_json_backend_for_same_ids():
    """The Neo4j fingerprint must be byte-identical to the JSON store's for the
    same entity/edge id sets, so a migration can be verified by hash."""
    json_store = KGStore(store_path=ROOT / "tests" / "_nonexistent_kg.json")
    json_store._entities = {"e2": object(), "e1": object()}  # type: ignore[assignment]
    json_store._edges = {"x9": object(), "x1": object()}  # type: ignore[assignment]
    expected = json_store.store_index_hash()

    def responder(cypher, params, write):
        if "e.entity_id AS id" in cypher:
            return [{"id": "e2"}, {"id": "e1"}]
        if "r.edge_id AS id" in cypher:
            return [{"id": "x9"}, {"id": "x1"}]
        return []

    store = RecordingNeo4jKGStore(responder)
    assert store.store_index_hash() == expected


# ─────────────────────────────────────────────────────────────────────────
# factory selection
# ─────────────────────────────────────────────────────────────────────────
def test_factory_selects_neo4j_when_ready(monkeypatch):
    monkeypatch.setenv("REOS_KG_STORE", "neo4j")
    monkeypatch.setenv("NEO4J_URI", "neo4j+s://example.databases.neo4j.io")
    monkeypatch.setenv("NEO4J_USERNAME", "neo4j")
    monkeypatch.setenv("NEO4J_PASSWORD", "pw")

    class _ReadyFake:
        def is_ready(self):
            return True

        def upsert_entity(self, entity, *, run_ref):  # seed no-op
            return entity

    monkeypatch.setattr(
        "src.agentic_layer.services.kg_store_neo4j.Neo4jKGStore",
        lambda **kw: _ReadyFake(),
    )
    monkeypatch.setattr(kg_store_mod, "_DEFAULT_STORE", None)
    store = kg_store_mod.get_default_kg_store()
    assert isinstance(store, _ReadyFake)


def test_factory_falls_back_to_json_without_creds(monkeypatch):
    monkeypatch.setenv("REOS_KG_STORE", "neo4j")
    monkeypatch.delenv("NEO4J_URI", raising=False)
    monkeypatch.delenv("NEO4J_USERNAME", raising=False)
    monkeypatch.delenv("NEO4J_PASSWORD", raising=False)
    monkeypatch.setattr(kg_store_mod, "_DEFAULT_STORE", None)
    store = kg_store_mod.get_default_kg_store()
    assert isinstance(store, KGStore)


def test_neo4j_is_a_registered_backend():
    assert "neo4j" in kg_store_mod.KG_STORE_BACKENDS


# ─────────────────────────────────────────────────────────────────────────
# swarm wiring uses the factory
# ─────────────────────────────────────────────────────────────────────────
def test_conductor_and_candidate_map_use_factory(monkeypatch):
    sentinel = object()
    monkeypatch.setattr(
        "src.agentic_layer.services.kg_store.get_default_kg_store", lambda: sentinel
    )
    import src.runtime.swarm.candidate_map as cm
    import src.runtime.swarm.conductor as cond

    assert cm._default_kg_store() is sentinel
    assert cond._default_kg_store() is sentinel


# ─────────────────────────────────────────────────────────────────────────
# Postgres gained all_entities()
# ─────────────────────────────────────────────────────────────────────────
def test_postgres_all_entities_when_not_ready():
    from src.agentic_layer.services.kg_store_postgres import PostgresKGStore

    store = PostgresKGStore(ensure_schema=False)  # no DSN → not ready
    assert store.is_ready() is False
    assert store.all_entities() == []


# ─────────────────────────────────────────────────────────────────────────
# migration script (dry-run, no live DB)
# ─────────────────────────────────────────────────────────────────────────
def _load_migration_module():
    spec = importlib.util.spec_from_file_location(
        "migrate_kg_to_neo4j", ROOT / "scripts" / "migrate_kg_to_neo4j.py"
    )
    mod = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture()
def _no_neo4j_env(monkeypatch):
    monkeypatch.delenv("NEO4J_URI", raising=False)
    monkeypatch.delenv("NEO4J_USERNAME", raising=False)
    monkeypatch.delenv("NEO4J_PASSWORD", raising=False)


def test_migration_dry_run_succeeds_without_target(tmp_path, _no_neo4j_env):
    src_path = tmp_path / "kg.json"
    src = KGStore(store_path=src_path)
    src.upsert_entity(_entity(), run_ref="seed")
    mod = _load_migration_module()
    rc = mod.main(["--source", str(src_path)])  # dry-run, no --apply
    assert rc == 0


def test_migration_apply_without_target_is_error(tmp_path, _no_neo4j_env):
    src_path = tmp_path / "kg.json"
    KGStore(store_path=src_path).upsert_entity(_entity(), run_ref="seed")
    mod = _load_migration_module()
    rc = mod.main(["--source", str(src_path), "--apply"])
    assert rc == 1


def test_migration_collect_edges_dedupes(tmp_path):
    src_path = tmp_path / "kg.json"
    src = KGStore(store_path=src_path)
    src.upsert_entity(_entity(entity_id="a", canonical_name="A Co"), run_ref="r")
    src.upsert_entity(_entity(entity_id="b", canonical_name="B Co"), run_ref="r")
    src.upsert_edge(
        KGEdge(
            edge_id="e1",
            subject_id="a",
            predicate="ANCHORED_BY",
            object_id="b",
            confidence=0.7,
        ),
        run_ref="r",
    )
    mod = _load_migration_module()
    edges = mod._collect_edges(src)
    assert [e.edge_id for e in edges] == ["e1"]  # one edge, not two (deduped)
