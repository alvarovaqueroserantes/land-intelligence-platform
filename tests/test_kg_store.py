"""Phase 7 (G-11 / G-12) — KG schemas + KGStore JSON-on-disk adapter tests.

Locks the typed contract every backend (JSON-on-disk now, pgvector future)
must conform to: deterministic entity / edge IDs, run-ref accumulation on
re-observation, hint surfacing per geography, defensive load against a
corrupt file.

Reference: docs-vault:docs/08-knowledge/wtb/improvement-plan/2026-05-09_sitescout-improvement-plan.md §8 G-12.
"""
from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path

import pytest
from pydantic import ValidationError

from src.agentic_layer.schemas.knowledge_graph import (
    KG_ENTITY_TYPES,
    KGEdge,
    KGEdgeRef,
    KGEntity,
    KGHint,
    derive_edge_id,
    derive_entity_id,
    normalize_canonical_name,
)
from src.agentic_layer.services.kg_store import (
    KG_STORE_SCHEMA_VERSION,
    KGStore,
    KGUpserter,
    get_default_kg_store,
    reset_default_kg_store,
)


# ---------------------------------------------------------------------------
# Identity helpers
# ---------------------------------------------------------------------------


def test_normalize_canonical_name_strips_legal_suffixes() -> None:
    assert normalize_canonical_name("Acme Prime Land Mill Ltd") == "acme prime land mill"
    assert normalize_canonical_name("Beta Foods Pte Ltd") == "beta foods"
    assert normalize_canonical_name("") == ""


def test_derive_entity_id_is_deterministic() -> None:
    a = derive_entity_id(country_iso2="MY", canonical_name="Acme Prime Land Mill Ltd")
    b = derive_entity_id(country_iso2="MY", canonical_name="Acme Prime Land Mill Ltd")
    assert a == b


def test_derive_entity_id_treats_legal_suffix_variants_as_same_entity() -> None:
    """The Phase-7 floor: same company, different suffix → same entity_id."""
    a = derive_entity_id(country_iso2="MY", canonical_name="Acme Prime Land Mill Ltd")
    b = derive_entity_id(country_iso2="MY", canonical_name="Acme Prime Land Mill")
    assert a == b


def test_derive_entity_id_differs_by_country() -> None:
    my = derive_entity_id(country_iso2="MY", canonical_name="Acme Prime Land Mill")
    sg = derive_entity_id(country_iso2="SG", canonical_name="Acme Prime Land Mill")
    assert my != sg


def test_derive_entity_id_uppercases_country() -> None:
    a = derive_entity_id(country_iso2="my", canonical_name="Acme")
    b = derive_entity_id(country_iso2="MY", canonical_name="Acme")
    assert a == b


def test_derive_edge_id_is_deterministic() -> None:
    e1 = derive_edge_id(subject_id="A", predicate="NEAR", object_id="B")
    e2 = derive_edge_id(subject_id="A", predicate="NEAR", object_id="B")
    assert e1 == e2


def test_derive_edge_id_directional() -> None:
    """A→B and B→A are distinct edges (directed)."""
    forward = derive_edge_id(subject_id="A", predicate="WITHIN", object_id="B")
    reverse = derive_edge_id(subject_id="B", predicate="WITHIN", object_id="A")
    assert forward != reverse


# ---------------------------------------------------------------------------
# KGEntity validators
# ---------------------------------------------------------------------------


def test_kg_entity_constructs_with_minimum_fields() -> None:
    entity = KGEntity(
        entity_id="ent-1",
        canonical_name="Acme Prime Land Mill",
        entity_type="company",
    )
    assert entity.entity_id == "ent-1"
    assert entity.country_iso2 is None


def test_kg_entity_rejects_unknown_entity_type() -> None:
    with pytest.raises(ValidationError):
        KGEntity(entity_id="x", canonical_name="x", entity_type="unicorn")


def test_kg_entity_rejects_invalid_country_iso2() -> None:
    with pytest.raises(ValidationError):
        KGEntity(entity_id="x", canonical_name="x", entity_type="company", country_iso2="MYS")


def test_kg_entity_normalizes_country_uppercase() -> None:
    entity = KGEntity(
        entity_id="x",
        canonical_name="x",
        entity_type="company",
        country_iso2="my",
    )
    assert entity.country_iso2 == "MY"


def test_kg_entity_types_match_documented_set() -> None:
    assert KG_ENTITY_TYPES == {"company", "parcel", "catalyst", "zoning_district", "region"}


# ---------------------------------------------------------------------------
# KGEdge validators
# ---------------------------------------------------------------------------


def test_kg_edge_constructs_with_minimum_fields() -> None:
    edge = KGEdge(
        edge_id="e1",
        subject_id="s",
        predicate="NEAR",
        object_id="o",
    )
    assert edge.predicate == "NEAR"
    assert edge.confidence == 0.0


def test_kg_edge_rejects_unknown_predicate() -> None:
    with pytest.raises(ValidationError):
        # `COMPETES_FOR_PARCEL_WITH` is a retired legacy predicate,
        # not in the land-domain GRAPHRAG_PREDICATES set → must be rejected.
        KGEdge(edge_id="e", subject_id="s", predicate="COMPETES_FOR_PARCEL_WITH", object_id="o")


def test_kg_edge_predicate_uppercased() -> None:
    edge = KGEdge(
        edge_id="e",
        subject_id="s",
        predicate="near",
        object_id="o",
    )
    assert edge.predicate == "NEAR"


def test_kg_edge_rejects_out_of_range_confidence() -> None:
    with pytest.raises(ValidationError):
        KGEdge(
            edge_id="e",
            subject_id="s",
            predicate="NEAR",
            object_id="o",
            confidence=1.5,
        )


# ---------------------------------------------------------------------------
# KGEdgeRef
# ---------------------------------------------------------------------------


def test_kg_edge_ref_role_validated() -> None:
    with pytest.raises(ValidationError):
        KGEdgeRef(
            edge_id="e",
            subject_id="s",
            predicate="NEAR",
            object_id="o",
            object_canonical_name="Other",
            confidence=0.5,
            role="bystander",
        )


def test_kg_edge_ref_role_subject_or_object() -> None:
    for role in ("subject", "object"):
        ref = KGEdgeRef(
            edge_id="e",
            subject_id="s",
            predicate="NEAR",
            object_id="o",
            object_canonical_name="Other",
            confidence=0.5,
            role=role,
        )
        assert ref.role == role


# ---------------------------------------------------------------------------
# KGStore basics
# ---------------------------------------------------------------------------


def _store(tmp_path: Path) -> KGStore:
    return KGStore(store_path=tmp_path / "kg.json")


def _entity(name: str = "Acme Prime Land Mill", country: str = "MY") -> KGEntity:
    return KGEntity(
        entity_id=derive_entity_id(country_iso2=country, canonical_name=name),
        canonical_name=name,
        entity_type="company",
        country_iso2=country,
        asset_class="residential_land",
    )


def test_store_starts_empty(tmp_path: Path) -> None:
    store = _store(tmp_path)
    assert store.entity_count() == 0
    assert store.edge_count() == 0


def test_upsert_entity_persists_to_disk(tmp_path: Path) -> None:
    store = _store(tmp_path)
    store.upsert_entity(_entity(), run_ref="run-1")
    assert store.entity_count() == 1
    # File on disk reflects the upsert.
    blob = json.loads((tmp_path / "kg.json").read_text(encoding="utf-8"))
    assert blob["schema_version"] == KG_STORE_SCHEMA_VERSION
    assert len(blob["entities"]) == 1


def test_upsert_entity_merges_on_repeat_observation(tmp_path: Path) -> None:
    """Same entity_id observed twice → first_seen unchanged, last_seen updated."""
    store = _store(tmp_path)
    store.upsert_entity(_entity(), run_ref="run-1")
    persisted = store.upsert_entity(_entity(), run_ref="run-2")
    assert persisted.first_seen_run_ref == "run-1"
    assert persisted.last_seen_run_ref == "run-2"
    assert store.entity_count() == 1  # not duplicated


def test_upsert_edge_accumulates_run_refs(tmp_path: Path) -> None:
    store = _store(tmp_path)
    a = store.upsert_entity(_entity("Acme"), run_ref="run-1")
    b = store.upsert_entity(_entity("Beta", country="MY"), run_ref="run-1")
    edge = KGEdge(
        edge_id=derive_edge_id(
            subject_id=a.entity_id,
            predicate="NEAR",
            object_id=b.entity_id,
        ),
        subject_id=a.entity_id,
        predicate="NEAR",
        object_id=b.entity_id,
        confidence=0.6,
    )
    store.upsert_edge(edge, run_ref="run-1")
    store.upsert_edge(edge, run_ref="run-2")
    persisted = store.get_edges_for_entity(a.entity_id)[0]
    assert persisted.evidence_run_refs == ["run-1", "run-2"]


def test_upsert_edge_averages_confidence_across_observations(tmp_path: Path) -> None:
    store = _store(tmp_path)
    a = store.upsert_entity(_entity("Acme"), run_ref="run-1")
    b = store.upsert_entity(_entity("Beta"), run_ref="run-1")
    eid = derive_edge_id(
        subject_id=a.entity_id,
        predicate="NEAR",
        object_id=b.entity_id,
    )
    store.upsert_edge(
        KGEdge(edge_id=eid, subject_id=a.entity_id, predicate="NEAR", object_id=b.entity_id, confidence=0.4),
        run_ref="run-1",
    )
    store.upsert_edge(
        KGEdge(edge_id=eid, subject_id=a.entity_id, predicate="NEAR", object_id=b.entity_id, confidence=0.8),
        run_ref="run-2",
    )
    edge = store.get_edges_for_entity(a.entity_id)[0]
    # Averaged: (0.4 × 1 + 0.8 × 1) / 2 = 0.6
    assert edge.confidence == pytest.approx(0.6, abs=0.01)


def test_get_edges_for_entity_filters_by_id(tmp_path: Path) -> None:
    store = _store(tmp_path)
    a = store.upsert_entity(_entity("Acme"), run_ref="run-1")
    b = store.upsert_entity(_entity("Beta"), run_ref="run-1")
    c = store.upsert_entity(_entity("Gamma"), run_ref="run-1")
    store.upsert_edge(
        KGEdge(
            edge_id=derive_edge_id(subject_id=a.entity_id, predicate="NEAR", object_id=b.entity_id),
            subject_id=a.entity_id,
            predicate="NEAR",
            object_id=b.entity_id,
        ),
        run_ref="run-1",
    )
    a_edges = store.get_edges_for_entity(a.entity_id)
    c_edges = store.get_edges_for_entity(c.entity_id)
    assert len(a_edges) == 1
    assert c_edges == []


def test_get_edge_refs_for_entity_attaches_role(tmp_path: Path) -> None:
    store = _store(tmp_path)
    a = store.upsert_entity(_entity("Acme"), run_ref="run-1")
    b = store.upsert_entity(_entity("Beta"), run_ref="run-1")
    store.upsert_edge(
        KGEdge(
            edge_id=derive_edge_id(subject_id=a.entity_id, predicate="NEAR", object_id=b.entity_id),
            subject_id=a.entity_id,
            predicate="NEAR",
            object_id=b.entity_id,
        ),
        run_ref="run-1",
    )
    a_refs = store.get_edge_refs_for_entity(a.entity_id)
    assert a_refs[0].role == "subject"
    b_refs = store.get_edge_refs_for_entity(b.entity_id)
    assert b_refs[0].role == "object"


# ---------------------------------------------------------------------------
# Hints
# ---------------------------------------------------------------------------


def test_get_hints_for_geography_filters_by_country(tmp_path: Path) -> None:
    store = _store(tmp_path)
    my = store.upsert_entity(_entity("Acme", country="MY"), run_ref="run-1")
    sg = store.upsert_entity(_entity("Beta", country="SG"), run_ref="run-1")
    store.upsert_edge(
        KGEdge(
            edge_id=derive_edge_id(subject_id=my.entity_id, predicate="NEAR", object_id=sg.entity_id),
            subject_id=my.entity_id,
            predicate="NEAR",
            object_id=sg.entity_id,
        ),
        run_ref="run-1",
    )
    my_hints = store.get_hints_for_geography(country_iso2="MY")
    sg_hints = store.get_hints_for_geography(country_iso2="SG")
    assert len(my_hints) == 1
    assert my_hints[0].canonical_name == "Acme"
    assert len(sg_hints) == 1
    assert sg_hints[0].canonical_name == "Beta"


def test_get_hints_for_geography_filters_by_asset_class(tmp_path: Path) -> None:
    store = _store(tmp_path)
    residential = _entity("Acme", country="MY")  # asset_class="residential_land"
    industrial_entity = KGEntity(
        entity_id=derive_entity_id(country_iso2="MY", canonical_name="Beta Industrial"),
        canonical_name="Beta Industrial",
        entity_type="company",
        country_iso2="MY",
        asset_class="industrial_land",
    )
    a = store.upsert_entity(residential, run_ref="run-1")
    b = store.upsert_entity(industrial_entity, run_ref="run-1")
    store.upsert_edge(
        KGEdge(
            edge_id=derive_edge_id(subject_id=a.entity_id, predicate="NEAR", object_id=b.entity_id),
            subject_id=a.entity_id,
            predicate="NEAR",
            object_id=b.entity_id,
        ),
        run_ref="run-1",
    )
    residential_hints = store.get_hints_for_geography(country_iso2="MY", asset_class="residential_land")
    industrial_hints = store.get_hints_for_geography(country_iso2="MY", asset_class="industrial_land")
    assert len(residential_hints) == 1 and residential_hints[0].canonical_name == "Acme"
    assert len(industrial_hints) == 1 and industrial_hints[0].canonical_name == "Beta Industrial"


def test_hints_skip_entities_with_no_edges(tmp_path: Path) -> None:
    """An isolated entity (no observed relationships) should not appear as a hint —
    it carries no cross-run signal worth surfacing."""
    store = _store(tmp_path)
    store.upsert_entity(_entity("Acme"), run_ref="run-1")
    hints = store.get_hints_for_geography(country_iso2="MY")
    assert hints == []


def test_hints_sort_by_run_count_descending(tmp_path: Path) -> None:
    store = _store(tmp_path)
    a = store.upsert_entity(_entity("Acme"), run_ref="run-1")
    b = store.upsert_entity(_entity("Beta"), run_ref="run-1")
    c = store.upsert_entity(_entity("Gamma"), run_ref="run-1")
    # b is observed in 3 runs; a is observed in 2; c in 1.
    eid_ab = derive_edge_id(subject_id=a.entity_id, predicate="NEAR", object_id=b.entity_id)
    eid_bc = derive_edge_id(subject_id=b.entity_id, predicate="ADJACENT_TO", object_id=c.entity_id)
    for run in ("run-1", "run-2"):
        store.upsert_edge(
            KGEdge(edge_id=eid_ab, subject_id=a.entity_id, predicate="NEAR", object_id=b.entity_id),
            run_ref=run,
        )
    store.upsert_edge(
        KGEdge(edge_id=eid_bc, subject_id=b.entity_id, predicate="ADJACENT_TO", object_id=c.entity_id),
        run_ref="run-3",
    )
    hints = store.get_hints_for_geography(country_iso2="MY")
    names = [h.canonical_name for h in hints]
    assert names[0] == "Beta"  # most-observed first


# ---------------------------------------------------------------------------
# Persistence
# ---------------------------------------------------------------------------


def test_store_round_trips_through_disk(tmp_path: Path) -> None:
    store_path = tmp_path / "kg.json"
    store_a = KGStore(store_path=store_path)
    a = store_a.upsert_entity(_entity("Acme"), run_ref="run-1")
    b = store_a.upsert_entity(_entity("Beta"), run_ref="run-1")
    store_a.upsert_edge(
        KGEdge(
            edge_id=derive_edge_id(subject_id=a.entity_id, predicate="NEAR", object_id=b.entity_id),
            subject_id=a.entity_id,
            predicate="NEAR",
            object_id=b.entity_id,
            confidence=0.7,
        ),
        run_ref="run-1",
    )

    # Fresh store at the same path → loads existing state.
    store_b = KGStore(store_path=store_path)
    assert store_b.entity_count() == 2
    assert store_b.edge_count() == 1
    edge = store_b.get_edges_for_entity(a.entity_id)[0]
    assert edge.confidence == 0.7


def test_store_recovers_from_corrupt_file(tmp_path: Path) -> None:
    store_path = tmp_path / "kg.json"
    store_path.write_text("not-json", encoding="utf-8")
    store = KGStore(store_path=store_path)
    assert store.entity_count() == 0
    # Subsequent upserts succeed and overwrite the corrupt file.
    store.upsert_entity(_entity("Acme"), run_ref="run-1")
    assert store.entity_count() == 1


def test_store_index_hash_is_stable_when_entities_unchanged(tmp_path: Path) -> None:
    """Phase-7 contract for `landintel_health.kg.store_index_hash` stability."""
    store = _store(tmp_path)
    store.upsert_entity(_entity("Acme"), run_ref="run-1")
    h1 = store.store_index_hash()
    h2 = store.store_index_hash()
    assert h1 == h2


def test_store_index_hash_changes_when_entity_added(tmp_path: Path) -> None:
    store = _store(tmp_path)
    store.upsert_entity(_entity("Acme"), run_ref="run-1")
    h1 = store.store_index_hash()
    store.upsert_entity(_entity("Beta"), run_ref="run-1")
    h2 = store.store_index_hash()
    assert h1 != h2


# ---------------------------------------------------------------------------
# Default singleton
# ---------------------------------------------------------------------------


def test_default_store_is_singleton(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    reset_default_kg_store()
    a = get_default_kg_store()
    b = get_default_kg_store()
    assert a is b


# ---------------------------------------------------------------------------
# KGUpserter
# ---------------------------------------------------------------------------


def test_upserter_writes_entities_and_edges_for_triplets(tmp_path: Path) -> None:
    store = _store(tmp_path)
    upserter = KGUpserter(store=store)
    triplets = [
        {
            "subject": "Acme Prime Land Mill Ltd",
            "predicate": "NEAR",
            "object": "Beta Estate",
        },
        {
            "subject": "Acme Prime Land Mill Ltd",
            "predicate": "ADJACENT_TO",
            "object": "Gamma Logistics",
        },
    ]
    summary = upserter.upsert_triplets(triplets, run_ref="run-1", country_iso2="MY")
    assert summary["upserted_edges"] == 2
    assert summary["entity_count_after"] == 3  # Acme, Beta, Gamma
    # Same entity reused in two triplets — only one entity created.
    acme_id = derive_entity_id(country_iso2="MY", canonical_name="Acme Prime Land Mill Ltd")
    assert store.get_entity(acme_id) is not None
    assert len(store.get_edges_for_entity(acme_id)) == 2


def test_upserter_skips_invalid_triplets(tmp_path: Path) -> None:
    store = _store(tmp_path)
    upserter = KGUpserter(store=store)
    triplets = [
        {"subject": "Acme", "predicate": "NEAR", "object": "Beta"},
        {"subject": "", "predicate": "x", "object": ""},  # invalid
        "garbage",  # non-dict
    ]
    summary = upserter.upsert_triplets(triplets, run_ref="run-1", country_iso2="MY")
    assert summary["upserted_edges"] == 1


def test_upserter_uses_candidate_lookup_to_enrich_entities(tmp_path: Path) -> None:
    """When a triplet's subject matches a known candidate, the entity inherits
    the candidate's category + country."""
    store = _store(tmp_path)
    upserter = KGUpserter(store=store)
    cand_lookup = {
        "acme prime land mill": {
            "category": "residential_land",
            "location_identity": {"country_iso2": "MY"},
        }
    }
    summary = upserter.upsert_triplets(
        [
            {
                "subject": "Acme Prime Land Mill",
                "predicate": "NEAR",
                "object": "Beta",
            }
        ],
        run_ref="run-1",
        country_iso2="MY",
        candidates_by_canonical_name=cand_lookup,
    )
    assert summary["upserted_edges"] == 1
    acme_id = derive_entity_id(country_iso2="MY", canonical_name="Acme Prime Land Mill")
    persisted = store.get_entity(acme_id)
    assert persisted is not None
    assert persisted.asset_class == "residential_land"
