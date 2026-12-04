"""P4 — discovery plan service universal-ID enrichment tests.

When ``DiscoveryPlanService.seed_from_kg`` builds the cross-run seed
dossier, every seed whose canonical name has any universal ID stored in
``EntityCapacityKG`` must surface those IDs on the seed entry under
``universal_ids``. The qualify path's ``_maybe_apply_kg_seed`` then uses
those to fall through to cross-country prior verdicts.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from src.agentic_layer.schemas.knowledge_graph import (
    KGEdge,
    KGEntity,
    derive_edge_id,
    derive_entity_id,
)
from src.agentic_layer.services.discovery_plan_service import DiscoveryPlanService
from src.agentic_layer.services.entity_capacity_kg import EntityCapacityKG
from src.agentic_layer.services.kg_store import KGStore


class _FakeGraphRagExtractor:
    """Just enough surface for `seed_from_kg` to read the store handle."""

    def __init__(self, store: KGStore) -> None:
        self.kg_store = store


class _FakeAgent:
    def __init__(self, store: KGStore) -> None:
        self.graphrag_extractor = _FakeGraphRagExtractor(store)


@pytest.fixture()
def kg_store_with_entity(tmp_path: Path) -> KGStore:
    store = KGStore(store_path=tmp_path / "kg.json")
    eid = derive_entity_id(country_iso2="MY", canonical_name="Meridian Land Holdings")
    entity = KGEntity(
        entity_id=eid,
        canonical_name="meridian land holdings",
        entity_type="company",
        country_iso2="MY",
        asset_class="industrial_land",
        latitude=10.5,
        longitude=20.5,
        first_seen_run_ref="r1",
        last_seen_run_ref="r1",
    )
    store.upsert_entity(entity, run_ref="r1")
    # Need an edge so the entity is hint-eligible.
    other = KGEntity(
        entity_id=derive_entity_id(country_iso2="MY", canonical_name="Other Parcel"),
        canonical_name="other parcel",
        entity_type="parcel",
        country_iso2="MY",
        asset_class="industrial_land",
        latitude=1.85,
        longitude=20.53532,
        first_seen_run_ref="r1",
        last_seen_run_ref="r1",
    )
    store.upsert_entity(other, run_ref="r1")
    edge = KGEdge(
        edge_id=derive_edge_id(
            subject_id=eid,
            predicate="ADJACENT_TO",
            object_id=other.entity_id,
        ),
        subject_id=eid,
        predicate="ADJACENT_TO",
        object_id=other.entity_id,
        confidence=0.7,
        evidence_run_refs=["r1"],
    )
    store.upsert_edge(edge, run_ref="r1")
    return store


@pytest.fixture()
def ecap_kg_with_qid(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> EntityCapacityKG:
    kg = EntityCapacityKG(db_path=tmp_path / "ecap.sqlite3")
    kg.upsert(
        canonical_name="meridian land holdings",
        h3_r10_cell="8a2a1072b59ffff",
        category="industrial_land",
        estimated_gdv=12_000.0,
        confidence=0.85,
        valuation_tier="public_registry_lookup",
        citation="AGENCYA valuation + local plan consensus",
        sources=["agencya", "ptg", "local_plan"],
        run_ref="prior_run",
        wikidata_qid="Q1684141",
        opencorporates_id="my/197801006236",
        gleif_lei=None,
        ror_id=None,
    )
    # Make the global accessor return our fixture instance so the service
    # plumbing reads the right DB.
    monkeypatch.setattr(
        "src.agentic_layer.services.entity_capacity_kg.get_entity_capacity_kg",
        lambda: kg,
    )
    return kg


def test_seed_dossier_includes_universal_ids(
    kg_store_with_entity: KGStore,
    ecap_kg_with_qid: EntityCapacityKG,
    tmp_path: Path,
) -> None:
    agent = _FakeAgent(kg_store_with_entity)
    service = DiscoveryPlanService(agent=agent)

    dossier = service.seed_from_kg(country_iso2="MY", asset_class="industrial_land")
    assert dossier["seed_yield"] >= 1
    assert dossier["universal_id_seed_yield"] >= 1
    seeds_with_uids = [s for s in dossier["seeds"] if s.get("universal_ids")]
    assert seeds_with_uids, "no seed carried universal_ids"
    target = seeds_with_uids[0]
    assert target["universal_ids"]["wikidata_qid"] == "Q1684141"
    assert target["universal_ids"]["opencorporates_id"] == "my/197801006236"
    # None-valued IDs must not pollute the dict.
    assert "gleif_lei" not in target["universal_ids"]
    assert "ror_id" not in target["universal_ids"]


def test_seed_dossier_no_op_when_universal_ids_absent(
    kg_store_with_entity: KGStore,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When EntityCapacityKG has no record for the seed → dossier still
    builds, ``universal_id_seed_yield`` is 0, ``universal_ids`` key is
    absent on every seed."""
    empty_kg = EntityCapacityKG(db_path=tmp_path / "empty_ecap.sqlite3")
    monkeypatch.setattr(
        "src.agentic_layer.services.entity_capacity_kg.get_entity_capacity_kg",
        lambda: empty_kg,
    )

    agent = _FakeAgent(kg_store_with_entity)
    service = DiscoveryPlanService(agent=agent)
    dossier = service.seed_from_kg(country_iso2="MY", asset_class="industrial_land")

    assert dossier["universal_id_seed_yield"] == 0
    for seed in dossier["seeds"]:
        assert "universal_ids" not in seed
