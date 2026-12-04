"""S4.1 — Active learning queue tests."""
from __future__ import annotations

from pathlib import Path

import pytest

from src.agentic_layer.services.active_learning_queue import (
    ActiveLearningQueue,
    QueueReason,
    QueueStatus,
    reset_active_learning_queue_singleton,
)
from src.agentic_layer.services.entity_capacity_kg import (
    EntityCapacityKG,
    reset_entity_capacity_kg_singleton,
)


@pytest.fixture(autouse=True)
def _isolate_kg(tmp_path, monkeypatch):
    monkeypatch.setenv("REOS_ENTITY_CAPACITY_KG_PATH", str(tmp_path / "kg.sqlite3"))
    reset_entity_capacity_kg_singleton()
    reset_active_learning_queue_singleton()
    yield
    reset_entity_capacity_kg_singleton()
    reset_active_learning_queue_singleton()


@pytest.fixture
def queue() -> ActiveLearningQueue:
    return ActiveLearningQueue()


# ── Enqueue ────────────────────────────────────────────────────────────────


def test_enqueue_creates_row(queue):
    qid = queue.enqueue(
        canonical_name="op", h3_r10_cell="cell", category="industrial_land",
        reason=QueueReason.REGISTRY_DISAGREEMENT,
        payload={"x": 1}, country_iso2="MY",
    )
    assert qid > 0
    entry = queue.get(qid)
    assert entry is not None
    assert entry.canonical_name == "op"
    assert entry.reason == "registry_disagreement"
    assert entry.payload == {"x": 1}
    assert entry.status == "pending"


def test_enqueue_weak_support_uses_correct_reason(queue):
    qid_weak = queue.enqueue_weak_support(
        canonical_name="a", h3_r10_cell="c", category="industrial_land",
        gdv_support="weak", country_iso2="MY",
    )
    qid_uncited = queue.enqueue_weak_support(
        canonical_name="b", h3_r10_cell="c", category="industrial_land",
        gdv_support="uncited", country_iso2="MY",
    )
    assert queue.get(qid_weak).reason == "weak_gdv_support"
    assert queue.get(qid_uncited).reason == "uncited_gdv"


def test_enqueue_from_fanout_skips_clean_verdict(queue):
    """A verdict with disagreement=False produces no queue entry."""
    class FakeVerdict:
        disagreement = False
        sources = ("cadastre", "land_registry")
        median_gdv = 12000
        agreement_count = 2
        unified_ids = {}
        warnings = ()
        hits = ()
    result = queue.enqueue_from_fanout_verdict(
        candidate={"company_name": "Peer B Example Site", "lat": 10.83921, "lon": 20.65958},
        verdict=FakeVerdict(),
        category="industrial_land", country_iso2="MY",
    )
    assert result is None
    assert queue.pending_count() == 0


def test_enqueue_from_fanout_enqueues_disagreement(queue):
    class FakeVerdict:
        disagreement = True
        sources = ("cadastre", "land_registry", "land_office")
        median_gdv = 12000
        agreement_count = 1
        unified_ids = {"wikidata_qid": "Q1684141"}
        warnings = ("registry_disagreement: 3 sources span 8000-15000",)
        hits = (1, 2, 3)
    qid = queue.enqueue_from_fanout_verdict(
        candidate={"company_name": "Peer B Example Site", "lat": 10.83921, "lon": 20.65958},
        verdict=FakeVerdict(),
        category="industrial_land", country_iso2="MY",
    )
    assert qid is not None
    entry = queue.get(qid)
    assert entry.payload["sources"] == ["cadastre", "land_registry", "land_office"]
    assert entry.payload["unified_ids"] == {"wikidata_qid": "Q1684141"}


# ── Resolve ────────────────────────────────────────────────────────────────


def test_resolve_marks_status(queue):
    qid = queue.enqueue(
        canonical_name="x", h3_r10_cell="c", category="industrial_land",
        reason=QueueReason.REGISTRY_DISAGREEMENT,
    )
    ok = queue.resolve(queue_id=qid, resolver="operator", resolution_note="OK")
    assert ok
    entry = queue.get(qid)
    assert entry.status == "resolved"
    assert entry.resolver == "operator"


def test_resolve_dismissed_status(queue):
    qid = queue.enqueue(
        canonical_name="x", h3_r10_cell="c", category="industrial_land",
        reason=QueueReason.UNCITED_GDV,
    )
    queue.resolve(queue_id=qid, resolver="operator", status=QueueStatus.DISMISSED)
    assert queue.get(qid).status == "dismissed"


# ── Queries ────────────────────────────────────────────────────────────────


def test_pending_filters_by_country(queue):
    queue.enqueue(canonical_name="a", h3_r10_cell="c", category="industrial_land",
                  reason=QueueReason.REGISTRY_DISAGREEMENT, country_iso2="MY")
    queue.enqueue(canonical_name="b", h3_r10_cell="c", category="industrial_land",
                  reason=QueueReason.REGISTRY_DISAGREEMENT, country_iso2="BR")
    my_pending = queue.pending(country_iso2="MY")
    br_pending = queue.pending(country_iso2="BR")
    assert len(my_pending) == 1 and my_pending[0].canonical_name == "a"
    assert len(br_pending) == 1 and br_pending[0].canonical_name == "b"


def test_pending_count_excludes_resolved(queue):
    qid1 = queue.enqueue(canonical_name="a", h3_r10_cell="c", category="industrial_land",
                         reason=QueueReason.UNCITED_GDV)
    queue.enqueue(canonical_name="b", h3_r10_cell="c", category="industrial_land",
                  reason=QueueReason.UNCITED_GDV)
    assert queue.pending_count() == 2
    queue.resolve(queue_id=qid1, resolver="op")
    assert queue.pending_count() == 1


# ── Lessons ────────────────────────────────────────────────────────────────


def test_record_lesson_and_query_back(queue):
    lid = queue.record_lesson(
        country_iso2="MY", category="industrial_land", kind="factor_corrected",
        run_ref="r1", note="Cadastre factor lifted to 0.68",
    )
    assert lid > 0
    lessons = queue.lessons_for_country("MY")
    assert len(lessons) == 1
    assert lessons[0]["kind"] == "factor_corrected"
    assert lessons[0]["note"] == "Cadastre factor lifted to 0.68"


def test_reset_drops_tables(queue):
    queue.enqueue(canonical_name="x", h3_r10_cell="c", category="industrial_land",
                  reason=QueueReason.UNCITED_GDV)
    assert queue.pending_count() == 1
    queue.reset()
    assert queue.pending_count() == 0
