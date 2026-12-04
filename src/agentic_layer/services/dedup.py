"""DedupClusterer — Phase 3 (G-06) deterministic deduplication.

Clusters staged candidates likely referring to the same facility across
overlapping providers / anchors, keeps the highest-priority candidate as the
cluster representative, and tags the rest as `duplicate_of` references.

Algorithm (verbatim from reference plan §8 G-06):
  1. Normalize `company_name` (lowercase, strip legal suffixes).
  2. Cluster by coordinate proximity ≤ 150 m haversine.
  3. Cluster by address-line token Jaccard ≥ 0.7.
  4. Within a cluster, keep the highest `priority_score`; merge other rows'
     evidence into the kept row's provenance bundle.

Reference: docs-vault:docs/08-knowledge/wtb/improvement-plan/2026-05-09_sitescout-improvement-plan.md §8 G-06.
"""
from __future__ import annotations

import logging
import re
import uuid
from dataclasses import dataclass, field
from typing import Any

from src.agentic_layer.services.priority_score import haversine_km

logger = logging.getLogger(__name__)


_LEGAL_SUFFIXES = {
    "sdn",
    "bhd",
    "berhad",
    "pte",
    "ltd",
    "llp",
    "llc",
    "inc",
    "corp",
    "co",
    "company",
    "gmbh",
    "ag",
    "sa",
    "spa",
    "srl",
    "bv",
    "nv",
    "plc",
    "limited",
}

_WORD_RE = re.compile(r"[A-Za-z0-9]+", re.UNICODE)
_DEFAULT_PROXIMITY_M = 150.0
_DEFAULT_ADDRESS_JACCARD = 0.7
_DEFAULT_NAME_JACCARD = 0.6


def _normalize_company(value: str) -> str:
    if not value:
        return ""
    tokens = [tok.lower() for tok in _WORD_RE.findall(value)]
    tokens = [tok for tok in tokens if tok not in _LEGAL_SUFFIXES]
    return " ".join(tokens)


def _jaccard(left: str, right: str) -> float:
    left_tokens = set(_WORD_RE.findall((left or "").lower()))
    right_tokens = set(_WORD_RE.findall((right or "").lower()))
    if not left_tokens or not right_tokens:
        return 0.0
    return len(left_tokens & right_tokens) / len(left_tokens | right_tokens)


@dataclass
class _Node:
    index: int
    candidate: dict[str, Any]
    normalized_name: str
    address: str
    lat: float | None
    lon: float | None
    parent: int = -1  # union-find


def _find(nodes: list[_Node], i: int) -> int:
    """Path-compressing find."""
    while nodes[i].parent != -1:
        if nodes[nodes[i].parent].parent != -1:
            nodes[i].parent = nodes[nodes[i].parent].parent
        i = nodes[i].parent
    return i


def _union(nodes: list[_Node], i: int, j: int) -> None:
    root_i = _find(nodes, i)
    root_j = _find(nodes, j)
    if root_i == root_j:
        return
    nodes[root_j].parent = root_i


@dataclass
class DedupResult:
    """Outcome of a single dedup pass.

    `candidates` is the post-dedup list (cluster reps only). `clusters`
    enumerates every cluster including their members in input order so the
    Decision Room can render a "Show duplicates of this row" affordance.
    """

    candidates: list[dict[str, Any]] = field(default_factory=list)
    clusters: list[dict[str, Any]] = field(default_factory=list)
    raw_count: int = 0
    kept_count: int = 0
    duplicate_count: int = 0


def cluster_and_keep_winners(
    candidates: list[dict[str, Any]],
    *,
    proximity_meters: float = _DEFAULT_PROXIMITY_M,
    address_jaccard_threshold: float = _DEFAULT_ADDRESS_JACCARD,
    name_jaccard_threshold: float = _DEFAULT_NAME_JACCARD,
) -> DedupResult:
    """Run the full Phase-3 dedup pipeline against a list of staged candidate dicts.

    Mutates only the returned cluster representatives — input dicts are not
    modified. The kept representative carries:

      • `dedup_cluster_id` — UUID5 derived from member ids (stable across runs).
      • `dedup_confidence` — Jaccard score of the strongest in-cluster pair.
      • `provenance_bundle.evidence_items` — appended with the unique
        evidence_items / rag_passages / graphrag_triplets from cluster members.
      • `priority_components.dedup_penalty` recomputed (always 0 on the rep).

    Each duplicate row carries:

      • `dedup_cluster_id` — same UUID as the rep.
      • `duplicate_of` — the rep's `candidate_id`.
      • `is_duplicate: True`.
      • `priority_components.dedup_penalty: 1.0` (so its priority_score, when
        recomputed, falls below the rep's).

    The returned `candidates` list contains ONLY the cluster reps in priority
    order. Duplicates are still surfaced via `clusters[*].members`.
    """

    nodes: list[_Node] = []
    for index, candidate in enumerate(candidates):
        identity = candidate.get("location_identity") or {}
        nodes.append(
            _Node(
                index=index,
                candidate=candidate,
                normalized_name=_normalize_company(
                    str(candidate.get("company_name") or identity.get("company_name") or "")
                ),
                address=str(identity.get("address_line") or candidate.get("location_label") or ""),
                lat=_safe_float(candidate.get("lat")) or _safe_float(identity.get("latitude")),
                lon=_safe_float(candidate.get("lon")) or _safe_float(identity.get("longitude")),
            )
        )

    # Pairwise comparison — N is small (≤ a few hundred per sweep).
    cluster_confidences: dict[tuple[int, int], float] = {}
    for i, ni in enumerate(nodes):
        for j in range(i + 1, len(nodes)):
            nj = nodes[j]
            confidence = _pair_confidence(
                ni,
                nj,
                proximity_meters=proximity_meters,
                address_jaccard_threshold=address_jaccard_threshold,
                name_jaccard_threshold=name_jaccard_threshold,
            )
            if confidence > 0.0:
                _union(nodes, i, j)
                cluster_confidences[(i, j)] = confidence

    # Group nodes by union-find root.
    groups: dict[int, list[int]] = {}
    for i, _ in enumerate(nodes):
        root = _find(nodes, i)
        groups.setdefault(root, []).append(i)

    result = DedupResult(raw_count=len(candidates))
    for root, member_indices in sorted(groups.items()):
        members_sorted = sorted(
            member_indices,
            key=lambda idx: float(nodes[idx].candidate.get("priority_score") or 0.0),
            reverse=True,
        )
        rep_index = members_sorted[0]
        rep = dict(nodes[rep_index].candidate)
        member_ids = [
            str(nodes[m].candidate.get("candidate_id") or f"idx-{nodes[m].index}")
            for m in members_sorted
        ]
        cluster_id = str(uuid.uuid5(uuid.NAMESPACE_URL, "::".join(sorted(member_ids))))
        cluster_confidence = _max_pair_confidence(member_indices, cluster_confidences)
        rep["dedup_cluster_id"] = cluster_id
        rep["dedup_confidence"] = round(cluster_confidence, 4)
        rep["is_duplicate"] = False
        rep["duplicate_of"] = None

        if len(members_sorted) > 1:
            rep = _merge_evidence_into_rep(rep, [nodes[m].candidate for m in members_sorted[1:]])
        # Recompute the priority_components dedup_penalty on the rep.
        components = dict(rep.get("priority_components") or {})
        components["dedup_penalty"] = 0.0
        rep["priority_components"] = components

        result.candidates.append(rep)
        cluster_payload: dict[str, Any] = {
            "dedup_cluster_id": cluster_id,
            "dedup_confidence": rep["dedup_confidence"],
            "rep_candidate_id": rep.get("candidate_id"),
            "members": [
                {
                    "candidate_id": nodes[m].candidate.get("candidate_id"),
                    "company_name": nodes[m].candidate.get("company_name"),
                    "provider": nodes[m].candidate.get("provider"),
                    "is_rep": (m == rep_index),
                }
                for m in members_sorted
            ],
        }
        result.clusters.append(cluster_payload)

        if len(members_sorted) > 1:
            for member_index in members_sorted[1:]:
                duplicate = dict(nodes[member_index].candidate)
                duplicate["dedup_cluster_id"] = cluster_id
                duplicate["dedup_confidence"] = round(cluster_confidence, 4)
                duplicate["is_duplicate"] = True
                duplicate["duplicate_of"] = rep.get("candidate_id")
                dup_components = dict(duplicate.get("priority_components") or {})
                dup_components["dedup_penalty"] = 1.0
                duplicate["priority_components"] = dup_components
                # We DO NOT re-emit duplicates to `result.candidates` — the
                # registry stages only cluster reps. Duplicates remain visible
                # via `result.clusters[*].members`. The Decision Room renders
                # the "Show duplicates" drawer from there.
                result.duplicate_count += 1
        result.kept_count += 1

    # Sort cluster reps by priority_score descending so consumers can pop in order.
    result.candidates.sort(
        key=lambda c: float(c.get("priority_score") or 0.0), reverse=True
    )
    return result


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _safe_float(value: Any) -> float | None:
    if value in (None, ""):
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _pair_confidence(
    a: _Node,
    b: _Node,
    *,
    proximity_meters: float,
    address_jaccard_threshold: float,
    name_jaccard_threshold: float,
) -> float:
    """Return a confidence > 0 if (a, b) should cluster together; 0 otherwise.

    A pair joins iff:
      • they sit within `proximity_meters` of each other AND share at least
        one significant name token, OR
      • they share an address-line token Jaccard ≥ `address_jaccard_threshold`
        AND a normalized-name Jaccard ≥ `name_jaccard_threshold`.

    The scalar confidence is the geometric mean of the two component scores.
    """
    name_score = _jaccard(a.normalized_name, b.normalized_name)
    addr_score = _jaccard(a.address, b.address)
    proximity_score = 0.0
    if (
        a.lat is not None
        and a.lon is not None
        and b.lat is not None
        and b.lon is not None
    ):
        distance_km = haversine_km(anchor_lat=a.lat, anchor_lon=a.lon, lat=b.lat, lon=b.lon)
        if distance_km * 1000.0 <= proximity_meters:
            proximity_score = 1.0 - (distance_km * 1000.0 / max(proximity_meters, 1.0))

    # Coordinate-proximity branch.
    if proximity_score > 0.0 and name_score > 0.0:
        return round(min(1.0, (proximity_score + name_score) / 2.0), 4)

    # Address-and-name branch.
    if (
        addr_score >= address_jaccard_threshold
        and name_score >= name_jaccard_threshold
    ):
        return round(min(1.0, (addr_score + name_score) / 2.0), 4)

    return 0.0


def _max_pair_confidence(
    member_indices: list[int], cluster_confidences: dict[tuple[int, int], float]
) -> float:
    if len(member_indices) <= 1:
        return 1.0
    best = 0.0
    for i in member_indices:
        for j in member_indices:
            if i >= j:
                continue
            best = max(best, cluster_confidences.get((i, j), 0.0))
    return best


def _merge_evidence_into_rep(
    rep: dict[str, Any], duplicates: list[dict[str, Any]]
) -> dict[str, Any]:
    """Merge `provenance_bundle.evidence_items / rag_passages / graphrag_triplets`
    from `duplicates` into `rep`'s bundle, deduplicating by content key.
    """
    bundle = dict(rep.get("provenance_bundle") or {})
    evidence = list(bundle.get("evidence_items") or [])
    passages = list(bundle.get("rag_passages") or [])
    triplets = list(bundle.get("graphrag_triplets") or [])

    seen_evidence = {(_ev_key(e)) for e in evidence}
    seen_passages = {(_rag_key(p)) for p in passages}
    seen_triplets = {(_trip_key(t)) for t in triplets}

    for dup in duplicates:
        dup_bundle = dup.get("provenance_bundle") or {}
        for e in dup_bundle.get("evidence_items") or []:
            key = _ev_key(e)
            if key not in seen_evidence:
                evidence.append(e)
                seen_evidence.add(key)
        for p in dup_bundle.get("rag_passages") or []:
            key = _rag_key(p)
            if key not in seen_passages:
                passages.append(p)
                seen_passages.add(key)
        for t in dup_bundle.get("graphrag_triplets") or []:
            key = _trip_key(t)
            if key not in seen_triplets:
                triplets.append(t)
                seen_triplets.add(key)

    bundle["evidence_items"] = evidence
    bundle["rag_passages"] = passages
    bundle["graphrag_triplets"] = triplets
    rep["provenance_bundle"] = bundle
    return rep


def _ev_key(item: Any) -> tuple[str, str, str]:
    if isinstance(item, dict):
        return (
            str(item.get("source") or ""),
            str(item.get("query") or ""),
            str(item.get("url") or ""),
        )
    return (
        str(getattr(item, "source", "")),
        str(getattr(item, "query", "")),
        str(getattr(item, "url", None) or ""),
    )


def _rag_key(item: Any) -> tuple[str, str]:
    if isinstance(item, dict):
        return (str(item.get("doc_id") or ""), str(item.get("chunk_id") or ""))
    return (str(getattr(item, "doc_id", "")), str(getattr(item, "chunk_id", "")))


def _trip_key(item: Any) -> tuple[str, str, str]:
    if isinstance(item, dict):
        return (
            str(item.get("subject") or ""),
            str(item.get("predicate") or ""),
            str(item.get("object") or ""),
        )
    return (
        str(getattr(item, "subject", "")),
        str(getattr(item, "predicate", "")),
        str(getattr(item, "object", "")),
    )
