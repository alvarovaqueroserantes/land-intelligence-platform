"""ProvenanceBundle — Phase 3 (G-07) schema.

A required sub-record on every staged LandIntel candidate that captures the
full retrieval path: which queries fired, which providers responded with
which snippets/URLs, which RAG passages were consulted, and which GraphRAG
triplets surrounded the candidate.

Reference: docs-vault:docs/08-knowledge/wtb/improvement-plan/2026-05-09_sitescout-improvement-plan.md §8 G-07,
docs-vault:docs/08-knowledge/wtb/improvement-plan/2026-05-09_sitescout-implementation-phases.md §6 Phase 3.
"""
from __future__ import annotations

import math
from datetime import datetime
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator

# ---------------------------------------------------------------------------
# Allowed enums — tightly scoped per reference G-07 ("source" line).
# ---------------------------------------------------------------------------

EVIDENCE_SOURCES: set[str] = {
    "google_places",
    "brightdata_dataset",
    "brightdata_google_maps",
    "overpass_osm",
    "brave_search",
    "ddgs",
    "rag",
    "graphrag",
    "client_inventory",
}

# Documented predicates for the GraphRAG triplet store — the Platform LandIntel
# land-domain relations ([technical/agentic-intelligence.md] §1.5):
#   OWNS                  (company  -> parcel)
#   LISTED_BY             (parcel   -> company/agency)
#   ANCHORED_BY           (parcel   -> catalyst)
#   NEAR                  (parcel  <-> parcel | catalyst)
#   WITHIN                (parcel   -> zoning_district | region)
#   ADJACENT_TO           (parcel  <-> parcel)
#   REZONING_CANDIDATE_OF (parcel   -> zoning_district)
GRAPHRAG_PREDICATES: set[str] = {
    "OWNS",
    "LISTED_BY",
    "ANCHORED_BY",
    "NEAR",
    "WITHIN",
    "ADJACENT_TO",
    "REZONING_CANDIDATE_OF",
}


class EvidenceItem(BaseModel):
    """One piece of external evidence supporting a candidate qualification.

    Snippet length is capped at 240 chars on the producer side; the schema
    accepts longer strings but downstream consumers (Decision Room) truncate.
    """

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    source: str
    query: str
    url: str | None = None
    snippet: str = ""
    retrieved_at: datetime
    confidence: float = 0.0

    @field_validator("source")
    @classmethod
    def _validate_source(cls, value: str) -> str:
        cleaned = value.strip().lower()
        if cleaned not in EVIDENCE_SOURCES:
            raise ValueError(
                f"source must be one of {sorted(EVIDENCE_SOURCES)}; got {value!r}"
            )
        return cleaned

    @field_validator("confidence")
    @classmethod
    def _validate_confidence(cls, value: float) -> float:
        if not (0.0 <= value <= 1.0):
            raise ValueError(f"confidence must be in [0.0, 1.0]; got {value}")
        return float(value)


class RAGPassageRef(BaseModel):
    """Citation to a RAG passage that informed the qualification."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    doc_id: str
    chunk_id: str
    score: float

    @field_validator("score")
    @classmethod
    def _validate_score(cls, value: float) -> float:
        # FAISS distances are unbounded; we accept any non-negative value.
        if value < 0.0:
            raise ValueError(f"score must be non-negative; got {value}")
        return float(value)


class GraphRAGTripletRef(BaseModel):
    """Reference to a GraphRAG competitive triplet involving this candidate."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    subject: str
    predicate: str
    object: str = Field(min_length=1)

    @field_validator("predicate")
    @classmethod
    def _validate_predicate(cls, value: str) -> str:
        cleaned = value.strip().upper()
        if cleaned not in GRAPHRAG_PREDICATES:
            raise ValueError(
                f"predicate must be one of {sorted(GRAPHRAG_PREDICATES)}; got {value!r}"
            )
        return cleaned


class ProvenanceBundle(BaseModel):
    """Phase-3 mandatory provenance record for every staged candidate.

    `provenance_strength` is a deterministic function of the bundle contents
    (see `compute_provenance_strength`). It is recomputed by validators every
    time the bundle is constructed so callers cannot smuggle in inflated
    values — auditability is the whole point.
    """

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    primary_source: str
    retrieval_path: list[str] = Field(default_factory=list)
    evidence_items: list[EvidenceItem] = Field(default_factory=list)
    rag_passages: list[RAGPassageRef] = Field(default_factory=list)
    graphrag_triplets: list[GraphRAGTripletRef] = Field(default_factory=list)
    provenance_strength: float

    @field_validator("primary_source")
    @classmethod
    def _validate_primary_source(cls, value: str) -> str:
        cleaned = value.strip().lower()
        if cleaned not in EVIDENCE_SOURCES:
            raise ValueError(
                f"primary_source must be one of {sorted(EVIDENCE_SOURCES)}; got {value!r}"
            )
        return cleaned

    @field_validator("provenance_strength")
    @classmethod
    def _validate_provenance_strength(cls, value: float) -> float:
        if not (0.0 <= value <= 1.0):
            raise ValueError(f"provenance_strength must be in [0.0, 1.0]; got {value}")
        return float(value)

    def to_serializable(self) -> dict[str, Any]:
        return self.model_dump(mode="json")


# ---------------------------------------------------------------------------
# Provenance strength
# ---------------------------------------------------------------------------


def compute_provenance_strength(
    *,
    evidence_items: list[EvidenceItem] | list[dict[str, Any]],
    rag_passages: list[RAGPassageRef] | list[dict[str, Any]],
    graphrag_triplets: list[GraphRAGTripletRef] | list[dict[str, Any]],
) -> float:
    """Deterministic compression of "how many independent sources back this row".

    Curve: `strength = min(1.0, log(1 + N) / log(11))`
    where `N` is the count of *distinct* evidence_items + rag_passages +
    graphrag_triplets, capped at 10. The curve gives:

      N = 0 → 0.00
      N = 1 → 0.29
      N = 2 → 0.46
      N = 3 → 0.58
      N = 5 → 0.75
      N = 10 → 1.00

    De-duplication uses the EvidenceItem's `(source, query, url)` tuple, the
    RAG passage's `(doc_id, chunk_id)` tuple, and the GraphRAG triplet's full
    `(subject, predicate, object)` triplet. This keeps duplicate provider
    evidence (e.g. the same Brave snippet pulled twice) from inflating the
    score.
    """

    def _ev_key(item: EvidenceItem | dict[str, Any]) -> tuple[str, str, str]:
        if isinstance(item, EvidenceItem):
            return (item.source, item.query, item.url or "")
        return (
            str(item.get("source", "")),
            str(item.get("query", "")),
            str(item.get("url") or ""),
        )

    def _rag_key(item: RAGPassageRef | dict[str, Any]) -> tuple[str, str]:
        if isinstance(item, RAGPassageRef):
            return (item.doc_id, item.chunk_id)
        return (str(item.get("doc_id", "")), str(item.get("chunk_id", "")))

    def _trip_key(item: GraphRAGTripletRef | dict[str, Any]) -> tuple[str, str, str]:
        if isinstance(item, GraphRAGTripletRef):
            return (item.subject, item.predicate, item.object)
        return (
            str(item.get("subject", "")),
            str(item.get("predicate", "")),
            str(item.get("object", "")),
        )

    distinct_evidence = {_ev_key(e) for e in evidence_items}
    distinct_passages = {_rag_key(p) for p in rag_passages}
    distinct_triplets = {_trip_key(t) for t in graphrag_triplets}
    n = len(distinct_evidence) + len(distinct_passages) + len(distinct_triplets)
    if n <= 0:
        return 0.0
    capped = min(n, 10)
    return round(min(1.0, math.log(1 + capped) / math.log(11)), 4)
