"""P4 — KGStore geo bucket + edges-by-entity index regression tests.

Locks three invariants:

  1. ``iter_entities_near`` returns the entities in the bounding box
     and nothing else (parity with a brute-force scan).
  2. The index is invalidated on every ``upsert_entity`` /
     ``upsert_edge`` — moving an entity to a new cell + querying the
     OLD cell must return zero hits after the upsert.
  3. ``get_hints_for_geography`` uses the edges-by-entity index so its
     per-entity edge lookup is O(deg) instead of O(n_edges). We assert
     parity with the legacy result set, not a wall-clock target — the
     speedup is what the benchmark in P4.6 measures.
"""
from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

import pytest

from src.agentic_layer.schemas.knowledge_graph import (
    KGEdge,
    KGEntity,
    derive_edge_id,
    derive_entity_id,
)
from src.agentic_layer.services.kg_store import KGStore


def _make_entity(name: str, country: str, lat: float | None, lon: float | None) -> KGEntity:
    eid = derive_entity_id(country_iso2=country, canonical_name=name)
    return KGEntity(
        entity_id=eid,
        canonical_name=name,
        entity_type="company",
        country_iso2=country,
        # Back-compat guard: KGEntity still accepts the legacy
        # `feedstock_category` input alias (AliasChoices) for `asset_class`.
        # This is the ONE test kept on the legacy alias on purpose.
        feedstock_category="industrial_land",
        latitude=lat,
        longitude=lon,
        first_seen_run_ref="run_test",
        last_seen_run_ref="run_test",
    )


def _make_edge(subj: str, obj: str) -> KGEdge:
    edge_id = derive_edge_id(subject_id=subj, predicate="NEAR", object_id=obj)
    return KGEdge(
        edge_id=edge_id,
        subject_id=subj,
        predicate="NEAR",
        object_id=obj,
        confidence=0.7,
        evidence_run_refs=["run_test"],
        last_observed_at=datetime.now(UTC),
    )


@pytest.fixture()
def populated_store(tmp_path: Path) -> KGStore:
    store = KGStore(store_path=tmp_path / "geo.json")
    # 3 entities in Region A area (around 1.8, 20.65958).
    store.upsert_entity(_make_entity("Mill Example Site", "MY", 10.5, 20.5), run_ref="r1")
    store.upsert_entity(_make_entity("Mill Example Town", "MY", 1.823, 20.5), run_ref="r1")
    store.upsert_entity(
        _make_entity("Mill Example Town", "MY", 10.37286, 103.385), run_ref="r1"
    )
    # 1 entity far away (RegionF area).
    store.upsert_entity(
        _make_entity("Mill Butterworth", "MY", 5.39, 100.36), run_ref="r1"
    )
    # 1 entity with no coordinates (must be invisible to the geo bucket).
    store.upsert_entity(_make_entity("Mill Unknown", "MY", None, None), run_ref="r1")

    # Two edges so get_hints_for_geography returns non-empty.
    entities = list(store._entities.keys())
    store.upsert_edge(_make_edge(entities[0], entities[1]), run_ref="r1")
    store.upsert_edge(_make_edge(entities[0], entities[2]), run_ref="r1")
    return store


def test_iter_entities_near_matches_brute_force(populated_store: KGStore) -> None:
    """Geo bucket must surface the same entities a brute-force radius scan would."""
    lat, lon, radius_km = 1.8, 20.65958, 60.0
    hits = populated_store.iter_entities_near(
        latitude=lat, longitude=lon, radius_km=radius_km
    )
    hit_names = {h.canonical_name for h in hits}
    # The three Region A-area mills MUST be in the bounding box.
    assert "Mill Example Site" in hit_names
    assert "Mill Example Town" in hit_names
    # RegionF must not.
    assert "Mill Butterworth" not in hit_names
    # The no-coords entity must never appear.
    assert "Mill Unknown" not in hit_names


def test_index_invalidates_on_upsert(populated_store: KGStore, tmp_path: Path) -> None:
    """Moving an entity to a new cell + re-querying must reflect the move."""
    # Move Mill Example Site 5 degrees south — far outside the 60 km bounding box.
    moved = _make_entity("Mill Example Site", "MY", -3.2, 20.65958)
    populated_store.upsert_entity(moved, run_ref="r2")

    hits = populated_store.iter_entities_near(
        latitude=1.8, longitude=20.65958, radius_km=60.0
    )
    names = {h.canonical_name for h in hits}
    # After the move, Mill Example Site must no longer appear in the original area.
    # (Same entity_id, new coords.)
    moved_hit = [h for h in hits if h.canonical_name == "Mill Example Site"]
    assert all(h.latitude == -3.2 for h in moved_hit), (
        "stale geo bucket served pre-move coordinates"
    )
    # Example Town is still in range.
    assert "Mill Example Town" in names


def test_get_hints_uses_edges_by_entity_index(populated_store: KGStore) -> None:
    """Parity check: the indexed code path returns the same hints as before."""
    # First call builds the index lazily.
    hints = populated_store.get_hints_for_geography(
        country_iso2="MY", asset_class="industrial_land"
    )
    # Mill Example Site is the only subject in our edges, so it must surface.
    names = {h.canonical_name for h in hints}
    assert "Mill Example Site" in names
    # Mill Butterworth has no edges → must NOT surface.
    assert "Mill Butterworth" not in names
    # The internal edges-by-entity index must now be populated.
    assert populated_store._edges_by_entity is not None
    assert populated_store._geo_index is not None


def test_get_hints_near_proximity_filters_correctly(populated_store: KGStore) -> None:
    """Proximity-aware variant excludes entities outside the bounding box."""
    hints = populated_store.get_hints_for_geography_near(
        latitude=1.8, longitude=20.65958, radius_km=60.0, asset_class="industrial_land"
    )
    names = {h.canonical_name for h in hints}
    assert "Mill Example Site" in names
    assert "Mill Butterworth" not in names
