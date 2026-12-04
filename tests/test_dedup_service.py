"""Phase 3 (G-06) — DedupClusterer unit + precision/recall tests.

Locks the four-step deterministic dedup pipeline:
  1. Normalize company name (strip legal suffixes).
  2. Cluster by coordinate proximity ≤ 150 m.
  3. Cluster by address-line token Jaccard ≥ 0.7.
  4. Within a cluster, keep the highest priority_score; merge other rows'
     evidence into the kept row's provenance bundle.

Acceptance criteria from reference §8 G-06:
  • ≥ 95% precision and ≥ 80% recall against a hand-labeled merge set.
  • Decision Room "Show duplicates of this row" affordance — surfaced via
    `DedupResult.clusters[*].members`.

Reference: docs-vault:docs/08-knowledge/wtb/improvement-plan/2026-05-09_sitescout-improvement-plan.md §8 G-06.
"""
from __future__ import annotations

from typing import Any

from src.agentic_layer.services.dedup import (
    cluster_and_keep_winners,
    _normalize_company,
    _jaccard,
)


def _candidate(
    *,
    candidate_id: str,
    company: str,
    address: str,
    lat: float,
    lon: float,
    priority: float = 0.5,
    provider: str = "brightdata_dataset",
    evidence: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    return {
        "candidate_id": candidate_id,
        "company_name": company,
        "lat": lat,
        "lon": lon,
        "priority_score": priority,
        "priority_components": {"dedup_penalty": 0.0},
        "provider": provider,
        "location_label": address,
        "location_identity": {
            "company_name": company,
            "address_line": address,
            "latitude": lat,
            "longitude": lon,
        },
        "provenance_bundle": {
            "primary_source": provider,
            "evidence_items": list(evidence or []),
            "rag_passages": [],
            "graphrag_triplets": [],
        },
    }


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def test_normalize_company_strips_suffixes() -> None:
    assert _normalize_company("Acme Prime Land Mill Ltd") == "acme prime land mill"
    assert _normalize_company("Beta Foods Pte Ltd") == "beta foods"
    assert _normalize_company("Gamma Berhad Co.") == "gamma"
    assert _normalize_company("ACME PRIME LAND MILL") == "acme prime land mill"
    assert _normalize_company("") == ""


def test_jaccard_basic() -> None:
    assert _jaccard("foo bar baz", "foo bar baz") == 1.0
    assert _jaccard("foo bar", "foo bar baz") == 2 / 3
    assert _jaccard("alpha", "omega") == 0.0
    assert _jaccard("", "anything") == 0.0


# ---------------------------------------------------------------------------
# Trivial cases
# ---------------------------------------------------------------------------


def test_no_candidates_returns_empty_result() -> None:
    result = cluster_and_keep_winners([])
    assert result.candidates == []
    assert result.clusters == []
    assert result.raw_count == 0
    assert result.duplicate_count == 0


def test_single_candidate_returns_itself() -> None:
    cands = [_candidate(candidate_id="A", company="Acme", address="Lot 1", lat=1.0, lon=21.07366)]
    result = cluster_and_keep_winners(cands)
    assert len(result.candidates) == 1
    assert result.duplicate_count == 0
    assert result.candidates[0]["dedup_cluster_id"]
    assert result.candidates[0]["is_duplicate"] is False


# ---------------------------------------------------------------------------
# Coordinate-proximity branch (≤ 150 m + name overlap)
# ---------------------------------------------------------------------------


def test_two_candidates_within_150m_with_name_overlap_cluster() -> None:
    cands = [
        _candidate(
            candidate_id="A",
            company="Acme Prime Land Mill Ltd",
            address="Lot 42, Jalan Example Site-Example Town",
            lat=10.16001,
            lon=20.55711,
            priority=0.85,
            provider="brightdata_dataset",
        ),
        _candidate(
            candidate_id="B",
            company="Acme Prime Land Mill",  # same facility, different provider listing
            address="Jalan Example Site-Example Town, Example Site",
            lat=1.80570,
            lon=20.5,  # ~5 m away
            priority=0.65,
            provider="google_places",
        ),
    ]
    result = cluster_and_keep_winners(cands)
    assert len(result.candidates) == 1
    assert result.duplicate_count == 1
    rep = result.candidates[0]
    assert rep["candidate_id"] == "A"  # higher priority_score wins
    assert rep["dedup_cluster_id"]
    assert rep["dedup_confidence"] >= 0.5


def test_far_apart_candidates_with_same_name_do_not_cluster() -> None:
    """Two facilities with the same brand at different locations must NOT be merged."""
    cands = [
        _candidate(
            candidate_id="A",
            company="Acme Prime Land Mill",
            address="Example Site branch",
            lat=10.16001,
            lon=20.55711,
        ),
        _candidate(
            candidate_id="B",
            company="Acme Prime Land Mill",
            address="Example Region branch",
            lat=3.80000,
            lon=103.30000,  # ~220 km away
        ),
    ]
    result = cluster_and_keep_winners(cands)
    assert len(result.candidates) == 2
    assert result.duplicate_count == 0


# ---------------------------------------------------------------------------
# Address-jaccard branch (≥ 0.7 + name jaccard ≥ 0.6)
# ---------------------------------------------------------------------------


def test_address_jaccard_branch_clusters() -> None:
    cands = [
        _candidate(
            candidate_id="A",
            company="Acme Prime Land Mill",
            address="Lot 42 Jalan Example Site Example Town Example Site 81000",
            lat=10.16001,
            lon=20.55711,
            priority=0.85,
        ),
        _candidate(
            candidate_id="B",
            company="Acme Prime Land Mill Ltd",
            # Identical address tokens, slightly different geocode
            address="Lot 42 Jalan Example Site Example Town Example Site 81000",
            lat=10.89468,  # would be too far for proximity branch
            lon=103.10000,
            priority=0.60,
        ),
    ]
    result = cluster_and_keep_winners(cands)
    assert len(result.candidates) == 1
    assert result.duplicate_count == 1


def test_address_jaccard_below_threshold_does_not_cluster() -> None:
    cands = [
        _candidate(
            candidate_id="A",
            company="Acme Prime Land Mill",
            address="Lot 42 Jalan Example Site",
            lat=1.0,
            lon=21.07366,
        ),
        _candidate(
            candidate_id="B",
            company="Acme Prime Land Mill",
            address="Plot 88 Jalan Example Town Example Town",
            lat=2.0,
            lon=104.0,
        ),
    ]
    result = cluster_and_keep_winners(cands)
    assert len(result.candidates) == 2


# ---------------------------------------------------------------------------
# Winner selection
# ---------------------------------------------------------------------------


def test_winner_is_highest_priority_score() -> None:
    cands = [
        _candidate(candidate_id="A", company="Acme Prime Land Mill", address="Lot 1", lat=1.0, lon=21.07366, priority=0.40),
        _candidate(candidate_id="B", company="Acme Prime Land Mill", address="Lot 1", lat=1.00001, lon=103.00001, priority=0.95),
        _candidate(candidate_id="C", company="Acme Prime Land Mill", address="Lot 1", lat=1.00002, lon=103.00002, priority=0.60),
    ]
    result = cluster_and_keep_winners(cands)
    assert len(result.candidates) == 1
    assert result.candidates[0]["candidate_id"] == "B"
    assert result.duplicate_count == 2


def test_evidence_merged_into_winner_provenance_bundle() -> None:
    cands = [
        _candidate(
            candidate_id="A",
            company="Acme Prime Land Mill",
            address="Lot 1",
            lat=1.0,
            lon=21.07366,
            priority=0.85,
            evidence=[
                {"source": "brightdata_dataset", "query": "prime land mill", "url": "https://brightdata/1"},
            ],
        ),
        _candidate(
            candidate_id="B",
            company="Acme Prime Land Mill",
            address="Lot 1",
            lat=1.00001,
            lon=103.00001,
            priority=0.65,
            evidence=[
                {"source": "google_places", "query": "prime land mill", "url": "https://maps/2"},
            ],
        ),
    ]
    result = cluster_and_keep_winners(cands)
    rep = result.candidates[0]
    sources = {ev["source"] for ev in rep["provenance_bundle"]["evidence_items"]}
    assert sources == {"brightdata_dataset", "google_places"}


def test_duplicate_evidence_not_double_counted_on_merge() -> None:
    shared_evidence = [{"source": "brave_search", "query": "x", "url": "https://shared"}]
    cands = [
        _candidate(candidate_id="A", company="Acme", address="Lot 1", lat=1.0, lon=21.07366, priority=0.9, evidence=shared_evidence),
        _candidate(candidate_id="B", company="Acme", address="Lot 1", lat=1.00001, lon=103.00001, priority=0.6, evidence=shared_evidence),
    ]
    result = cluster_and_keep_winners(cands)
    rep = result.candidates[0]
    assert len(rep["provenance_bundle"]["evidence_items"]) == 1


# ---------------------------------------------------------------------------
# Cluster surfaces (Decision Room affordance support)
# ---------------------------------------------------------------------------


def test_cluster_records_all_members_with_is_rep_flag() -> None:
    cands = [
        _candidate(candidate_id="A", company="Acme", address="Lot 1", lat=1.0, lon=21.07366, priority=0.6),
        _candidate(candidate_id="B", company="Acme", address="Lot 1", lat=1.00001, lon=103.00001, priority=0.9),
    ]
    result = cluster_and_keep_winners(cands)
    assert len(result.clusters) == 1
    cluster = result.clusters[0]
    assert cluster["rep_candidate_id"] == "B"
    member_ids = {m["candidate_id"] for m in cluster["members"]}
    assert member_ids == {"A", "B"}
    is_rep_flags = {m["candidate_id"]: m["is_rep"] for m in cluster["members"]}
    assert is_rep_flags == {"A": False, "B": True}


def test_cluster_id_is_stable_across_runs() -> None:
    """Same inputs → same UUID5 cluster id (deterministic by `member_ids`)."""
    cands_1 = [
        _candidate(candidate_id="A", company="Acme", address="Lot 1", lat=1.0, lon=21.07366, priority=0.9),
        _candidate(candidate_id="B", company="Acme", address="Lot 1", lat=1.00001, lon=103.00001, priority=0.6),
    ]
    cands_2 = [dict(c) for c in cands_1]
    r1 = cluster_and_keep_winners(cands_1)
    r2 = cluster_and_keep_winners(cands_2)
    assert r1.candidates[0]["dedup_cluster_id"] == r2.candidates[0]["dedup_cluster_id"]


# ---------------------------------------------------------------------------
# Precision / Recall against synthetic merge set (acceptance criterion 1)
# ---------------------------------------------------------------------------


def _build_synthetic_merge_set() -> tuple[list[dict[str, Any]], list[set[str]]]:
    """Construct a 30-candidate synthetic test set with hand-labeled clusters.

    Returns `(candidates, gold_clusters)` where `gold_clusters` is the
    expected partitioning by `candidate_id`.
    """
    candidates: list[dict[str, Any]] = []
    gold_clusters: list[set[str]] = []

    # Cluster 1 — same facility, three providers, near-identical coordinates.
    candidates.extend(
        [
            _candidate(candidate_id="C1-bd", company="Acme Prime Land Mill Ltd",
                       address="Lot 42 Jalan Example Site-Example Town 81000", lat=10.16001, lon=20.55711, priority=0.85),
            _candidate(candidate_id="C1-gp", company="Acme Prime Land Mill",
                       address="Jalan Example Site-Example Town, Example Site", lat=1.80570, lon=20.5, priority=0.65),
            _candidate(candidate_id="C1-bs", company="Acme Prime Land Mill",
                       address="Acme Prime Land Mill Lot 42", lat=1.80572, lon=20.5, priority=0.55),
        ]
    )
    gold_clusters.append({"C1-bd", "C1-gp", "C1-bs"})

    # Cluster 2 — same brand, two providers, identical address.
    candidates.extend(
        [
            _candidate(candidate_id="C2-bd", company="Beta Residential Farm Pte Ltd",
                       address="Plot 88 Jalan Example Town Example Town 81000", lat=1.40000, lon=103.50000, priority=0.75),
            _candidate(candidate_id="C2-gp", company="Beta Residential Farm",
                       address="Plot 88 Jalan Example Town Example Town 81000", lat=1.40010, lon=103.50010, priority=0.55),
        ]
    )
    gold_clusters.append({"C2-bd", "C2-gp"})

    # Cluster 3 — same chain, two locations (far apart, must NOT merge).
    candidates.append(
        _candidate(candidate_id="C3-1", company="Gamma Brewery Berhad",
                   address="Industrial Park 1 Region B", lat=3.10000, lon=101.50000, priority=0.70)
    )
    gold_clusters.append({"C3-1"})
    candidates.append(
        _candidate(candidate_id="C3-2", company="Gamma Brewery Berhad",
                   address="Industrial Park 2 RegionF", lat=5.30000, lon=100.30000, priority=0.65)
    )
    gold_clusters.append({"C3-2"})

    # Cluster 4 — unique facilities (singletons) — 22 of them.
    for i in range(22):
        cid = f"S{i}"
        candidates.append(
            _candidate(
                candidate_id=cid,
                company=f"Distinct Facility {i}",
                address=f"Address line {i}",
                lat=2.0 + i * 0.01,
                lon=104.0 + i * 0.01,
                priority=0.5 + (i % 5) * 0.05,
            )
        )
        gold_clusters.append({cid})

    return candidates, gold_clusters


def _predicted_clusters(candidates: list[dict[str, Any]]) -> list[set[str]]:
    """Run dedup and return predicted partitioning."""
    result = cluster_and_keep_winners(candidates)
    predicted: list[set[str]] = []
    for cluster in result.clusters:
        predicted.append({str(m["candidate_id"]) for m in cluster["members"]})
    return predicted


def _pair_set(clusters: list[set[str]]) -> set[frozenset[str]]:
    pairs: set[frozenset[str]] = set()
    for cluster in clusters:
        members = sorted(cluster)
        for i, a in enumerate(members):
            for b in members[i + 1 :]:
                pairs.add(frozenset({a, b}))
    return pairs


def test_synthetic_merge_set_meets_precision_and_recall_acceptance() -> None:
    """Acceptance criterion: ≥ 95% precision AND ≥ 80% recall."""
    candidates, gold = _build_synthetic_merge_set()
    predicted = _predicted_clusters(candidates)

    gold_pairs = _pair_set(gold)
    predicted_pairs = _pair_set(predicted)

    # Edge case: no gold-positive pairs would mean we can't measure precision.
    assert gold_pairs, "Synthetic test set must contain at least one merge pair"

    true_positives = gold_pairs & predicted_pairs
    false_positives = predicted_pairs - gold_pairs
    false_negatives = gold_pairs - predicted_pairs

    precision = (
        len(true_positives) / (len(true_positives) + len(false_positives))
        if (len(true_positives) + len(false_positives))
        else 1.0
    )
    recall = (
        len(true_positives) / (len(true_positives) + len(false_negatives))
        if (len(true_positives) + len(false_negatives))
        else 1.0
    )

    assert precision >= 0.95, f"precision={precision:.3f} < 0.95 threshold"
    assert recall >= 0.80, f"recall={recall:.3f} < 0.80 threshold"


def test_dedup_count_in_result_matches_synthetic_set() -> None:
    candidates, gold = _build_synthetic_merge_set()
    result = cluster_and_keep_winners(candidates)
    expected_kept = len(gold)  # one rep per gold cluster
    assert result.kept_count == expected_kept
    assert result.raw_count == len(candidates)
    assert result.duplicate_count == len(candidates) - expected_kept
