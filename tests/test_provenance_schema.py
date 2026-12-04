"""Phase 3 (G-07) — ProvenanceBundle schema unit tests.

Locks the per-candidate provenance contract. Failures here mean a
contract regression — Phase 3+ refactors that legitimately change the
schema must update both this file AND the §15 Registry Changelog row.

Reference: docs-vault:docs/08-knowledge/wtb/improvement-plan/2026-05-09_sitescout-improvement-plan.md §8 G-07,
docs-vault:docs/08-knowledge/wtb/improvement-plan/2026-05-09_sitescout-improvement-plan.md §10.1.
"""
from __future__ import annotations

from datetime import UTC, datetime

import pytest
from pydantic import ValidationError

from src.agentic_layer.schemas.provenance import (
    EVIDENCE_SOURCES,
    GRAPHRAG_PREDICATES,
    EvidenceItem,
    GraphRAGTripletRef,
    ProvenanceBundle,
    RAGPassageRef,
    compute_provenance_strength,
)


def _evidence(**overrides) -> dict:
    base = {
        "source": "google_places",
        "query": "prime land mill",
        "url": "https://maps.google.com/?cid=123",
        "snippet": "Acme Prime Land Mill is the largest mill in the district.",
        "retrieved_at": datetime(2026, 5, 9, 12, 0, tzinfo=UTC),
        "confidence": 0.85,
    }
    base.update(overrides)
    return base


def _passage(**overrides) -> dict:
    base = {"doc_id": "spatial_methods_corpus.pdf", "chunk_id": "p3", "score": 0.74}
    base.update(overrides)
    return base


def _triplet(**overrides) -> dict:
    base = {
        "subject": "Acme Prime Land Mill",
        "predicate": "NEAR",
        "object": "Beta Estate",
    }
    base.update(overrides)
    return base


def _bundle(**overrides) -> dict:
    base = {
        "primary_source": "google_places",
        "retrieval_path": ["scout_plan:greenfield", "google_places:prime land mill"],
        "evidence_items": [_evidence()],
        "rag_passages": [_passage()],
        "graphrag_triplets": [_triplet()],
        "provenance_strength": 0.58,
    }
    base.update(overrides)
    return base


# ---------------------------------------------------------------------------
# EvidenceItem
# ---------------------------------------------------------------------------


def test_evidence_item_constructs_valid() -> None:
    item = EvidenceItem(**_evidence())
    assert item.source == "google_places"
    assert item.confidence == 0.85


@pytest.mark.parametrize("bad_source", ["google_maps", "yelp", ""])
def test_evidence_source_must_be_in_allowlist(bad_source: str) -> None:
    with pytest.raises(ValidationError):
        EvidenceItem(**_evidence(source=bad_source))


@pytest.mark.parametrize("bad_confidence", [-0.1, 1.1, 99.0])
def test_evidence_confidence_range(bad_confidence: float) -> None:
    with pytest.raises(ValidationError):
        EvidenceItem(**_evidence(confidence=bad_confidence))


def test_evidence_url_can_be_none() -> None:
    item = EvidenceItem(**_evidence(url=None))
    assert item.url is None


def test_evidence_extra_fields_forbidden() -> None:
    with pytest.raises(ValidationError):
        EvidenceItem(**_evidence(unexpected_field="oops"))


# ---------------------------------------------------------------------------
# RAGPassageRef
# ---------------------------------------------------------------------------


def test_rag_passage_ref_basic() -> None:
    passage = RAGPassageRef(**_passage())
    assert passage.doc_id == "spatial_methods_corpus.pdf"


def test_rag_passage_score_must_be_non_negative() -> None:
    with pytest.raises(ValidationError):
        RAGPassageRef(**_passage(score=-0.1))


# ---------------------------------------------------------------------------
# GraphRAGTripletRef
# ---------------------------------------------------------------------------


def test_graphrag_triplet_basic() -> None:
    triplet = GraphRAGTripletRef(**_triplet())
    assert triplet.predicate == "NEAR"


@pytest.mark.parametrize("bad_predicate", ["COMPETES", "FRIEND_OF", "OWNS_SUBSIDIARY", ""])
def test_graphrag_predicate_must_be_in_allowlist(bad_predicate: str) -> None:
    with pytest.raises(ValidationError):
        GraphRAGTripletRef(**_triplet(predicate=bad_predicate))


def test_graphrag_predicate_is_uppercased() -> None:
    """Producer is allowed to send lowercase; schema normalizes."""
    # When the cleaned-uppercase value matches the allowlist (i.e. "compete..." → "COMPETE..."), it passes.
    # All four documented predicates only need uppercase.
    item = GraphRAGTripletRef(
        subject="A", predicate="near", object="B"
    )
    assert item.predicate == "NEAR"


# ---------------------------------------------------------------------------
# ProvenanceBundle
# ---------------------------------------------------------------------------


def test_provenance_bundle_basic_constructs() -> None:
    bundle = ProvenanceBundle(**_bundle())
    assert bundle.primary_source == "google_places"
    assert bundle.provenance_strength == 0.58


def test_provenance_bundle_primary_source_must_be_known() -> None:
    with pytest.raises(ValidationError):
        ProvenanceBundle(**_bundle(primary_source="some_unknown"))


def test_provenance_bundle_strength_range() -> None:
    with pytest.raises(ValidationError):
        ProvenanceBundle(**_bundle(provenance_strength=1.1))
    with pytest.raises(ValidationError):
        ProvenanceBundle(**_bundle(provenance_strength=-0.1))


def test_provenance_bundle_to_serializable_round_trips() -> None:
    bundle = ProvenanceBundle(**_bundle())
    payload = bundle.to_serializable()
    reconstructed = ProvenanceBundle(**payload)
    assert reconstructed == bundle


def test_provenance_bundle_extra_fields_forbidden() -> None:
    with pytest.raises(ValidationError):
        ProvenanceBundle(**_bundle(unexpected="oops"))


def test_evidence_sources_includes_brightdata_variants() -> None:
    """Operational decision (project lead): BrightData is the primary source.
    The schema must accept both BrightData variants as evidence sources."""
    assert "brightdata_dataset" in EVIDENCE_SOURCES
    assert "brightdata_google_maps" in EVIDENCE_SOURCES


def test_graphrag_predicates_match_documented_set() -> None:
    """The documented land-domain KG predicates must be the only allowed values."""
    assert GRAPHRAG_PREDICATES == {
        "OWNS",
        "LISTED_BY",
        "ANCHORED_BY",
        "NEAR",
        "WITHIN",
        "ADJACENT_TO",
        "REZONING_CANDIDATE_OF",
    }


# ---------------------------------------------------------------------------
# compute_provenance_strength
# ---------------------------------------------------------------------------


def test_strength_is_zero_when_no_evidence() -> None:
    assert compute_provenance_strength(
        evidence_items=[], rag_passages=[], graphrag_triplets=[]
    ) == 0.0


def test_strength_grows_with_distinct_sources() -> None:
    one = compute_provenance_strength(
        evidence_items=[EvidenceItem(**_evidence())], rag_passages=[], graphrag_triplets=[]
    )
    two = compute_provenance_strength(
        evidence_items=[
            EvidenceItem(**_evidence()),
            EvidenceItem(**_evidence(source="brightdata_dataset", query="prime land mill")),
        ],
        rag_passages=[],
        graphrag_triplets=[],
    )
    five = compute_provenance_strength(
        evidence_items=[
            EvidenceItem(**_evidence()),
            EvidenceItem(**_evidence(source="brightdata_dataset", query="prime land mill")),
            EvidenceItem(**_evidence(source="brave_search", query="servicing cost")),
            EvidenceItem(**_evidence(source="overpass_osm", query="industrial")),
            EvidenceItem(**_evidence(source="ddgs", query="land CountryA")),
        ],
        rag_passages=[],
        graphrag_triplets=[],
    )
    assert one > 0.0
    assert two > one
    assert five > two
    assert 0.0 <= five <= 1.0


def test_strength_caps_at_1_for_many_sources() -> None:
    items = [
        EvidenceItem(**_evidence(source="google_places", query=f"q{i}", url=f"https://x.com/{i}"))
        for i in range(20)
    ]
    assert compute_provenance_strength(
        evidence_items=items, rag_passages=[], graphrag_triplets=[]
    ) == 1.0


def test_strength_dedups_identical_evidence() -> None:
    """Two identical evidence items should count as one (same source + query + url)."""
    item = EvidenceItem(**_evidence())
    s_two_distinct = compute_provenance_strength(
        evidence_items=[
            item,
            EvidenceItem(**_evidence(source="brightdata_dataset", query="other")),
        ],
        rag_passages=[],
        graphrag_triplets=[],
    )
    s_one_doubled = compute_provenance_strength(
        evidence_items=[item, item], rag_passages=[], graphrag_triplets=[]
    )
    assert s_one_doubled < s_two_distinct


def test_strength_combines_evidence_rag_and_graphrag() -> None:
    s = compute_provenance_strength(
        evidence_items=[EvidenceItem(**_evidence())],
        rag_passages=[RAGPassageRef(**_passage())],
        graphrag_triplets=[GraphRAGTripletRef(**_triplet())],
    )
    # 3 distinct contributions ⇒ same as 3 distinct evidence items.
    s_three_evidence = compute_provenance_strength(
        evidence_items=[
            EvidenceItem(**_evidence()),
            EvidenceItem(**_evidence(source="brightdata_dataset", query="x")),
            EvidenceItem(**_evidence(source="brave_search", query="y")),
        ],
        rag_passages=[],
        graphrag_triplets=[],
    )
    assert s == pytest.approx(s_three_evidence, rel=1e-6)


def test_strength_accepts_dict_inputs() -> None:
    """The builder may pass dicts (pre-Pydantic) — the function must tolerate both."""
    s = compute_provenance_strength(
        evidence_items=[_evidence()],
        rag_passages=[_passage()],
        graphrag_triplets=[_triplet()],
    )
    assert 0.0 < s <= 1.0
