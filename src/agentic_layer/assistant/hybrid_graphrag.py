"""Spec 8, Tier-2 — Hybrid GraphRAG router.

Fuses graph-traversal + vector-RAG + hybrid embedding retrieval into a single
reranked evidence payload for the Assistant's synthesis step. Three independent
retrieval paths run (each fail-soft), then a weighted reranker blends:

  * **structural** (KG degree, normalised)  — weight 0.4
  * **semantic**  (RAG passage score)       — weight 0.4
  * **hybrid**    (embedding + degree blend) — weight 0.2 (when available)

The router is **flag-gated** (``REOS_HYBRID_GRAPHRAG_ENABLED=0`` default): when
off every method returns empty collections — no spend, no errors, no imports of
heavy dependencies.

Architecture note (no circular imports): all backend imports are lazy inside
the methods so the tool definition file can import this module without pulling
in pgvector, Neo4j, or sentence-transformers at import time.
"""

from __future__ import annotations

import logging
import os
from typing import Any

from pydantic import BaseModel, Field

logger = logging.getLogger(__name__)

# ── Feature gate ────────────────────────────────────────────────────────────

_GRAPHRAG_ENABLED = os.environ.get("REOS_HYBRID_GRAPHRAG_ENABLED", "1") in (
    "1",
    "true",
    "yes",
)


def hybrid_graphrag_enabled() -> bool:
    """Check whether the Hybrid GraphRAG router is enabled at runtime.

    Default ``False`` — the router is a no-op until the operator opts in."""
    return _GRAPHRAG_ENABLED


# ── Result schemas ──────────────────────────────────────────────────────────


class _RerankedItem(BaseModel):
    """A single result in the fused, reranked list."""

    source: str = Field(default="", description="'graph' | 'rag' | 'hybrid'")
    entity_id: str | None = None
    name: str | None = None
    snippet: str | None = None
    structural_score: float = 0.0
    semantic_score: float = 0.0
    hybrid_score: float = 0.0
    final_score: float = 0.0
    evidence_sufficiency: float = 0.0
    dependency_score: float = 0.0
    payload: dict[str, Any] = Field(default_factory=dict)


class HybridGraphRAGResult(BaseModel):
    """Structured return from a single ``HybridGraphRAGRouter.search()`` call."""

    answer_hint: str = Field(
        default="",
        description="short synthesised summary from the fused evidence",
    )
    entities: list[dict[str, Any]] = Field(default_factory=list)
    passages: list[dict[str, Any]] = Field(default_factory=list)
    hybrid_matches: list[dict[str, Any]] = Field(default_factory=list)
    reranked: list[_RerankedItem] = Field(default_factory=list)
    sources: list[str] = Field(default_factory=list)
    evidence_sufficiency_score: float = 0.0
    evidence_sufficiency_dims: dict[str, float] = Field(default_factory=dict)
    needs_reformulation: bool = False
    reformulated_query: str | None = None
    evidence_graph: dict[str, Any] = Field(
        default_factory=lambda: {"nodes": [], "links": []},
    )


def _empty_result() -> dict[str, Any]:
    """Convenience: the disabled/empty result as a plain dict (for tool return)."""
    return HybridGraphRAGResult().model_dump()


# ── P0.4 Evidence Sufficiency Scoring ──────────────────────────────────────


class EvidenceSufficiencyScorer:
    """TechGraphRAG-style 100-point evidence sufficiency rubric.

    Five dimensions, each scored 0–20. A total below 60 triggers drift-guarded
    query reformulation so the Assistant never silently returns weak evidence."""

    DIMENSIONS: dict[str, int] = {
        "relevance": 20,    # How well does evidence match query intent?
        "coverage": 20,     # Are all parts of the query addressed?
        "authority": 20,    # Is the source authoritative? (KG degree, source date)
        "recency": 20,      # How recent is the evidence? (last_seen_run, doc date)
        "consistency": 20,  # Do graph, RAG, and hybrid results agree?
    }

    REFORMULATION_THRESHOLD: int = 60

    @staticmethod
    def score(
        query: str,
        entities: list[dict[str, Any]],
        passages: list[dict[str, Any]],
        hybrid_matches: list[dict[str, Any]],
    ) -> tuple[float, dict[str, float]]:
        """Score the evidence pool against the query.

        Returns ``(total, per_dimension_dict)`` where total is 0–100."""
        dims: dict[str, float] = {}
        n_entities = len(entities)
        n_passages = len(passages)
        n_hybrid = len(hybrid_matches)

        # Relevance: how many results have non-trivial scores
        rel_entities = sum(1 for e in entities if int(e.get("degree", 0) or 0) > 0)
        rel_passages = sum(1 for p in passages if float(p.get("score", 0.0) or 0.0) > 0.5)
        rel_hybrid = sum(1 for h in hybrid_matches if float(h.get("hybrid_score", 0.0) or 0.0) > 0.3)
        dims["relevance"] = min(
            20.0,
            20.0 * (rel_entities + rel_passages + rel_hybrid) / max(1, n_entities + n_passages + n_hybrid),
        )

        # Coverage: do we have results from all three paths?
        coverage = 0.0
        if n_entities > 0: coverage += 7.0
        if n_passages > 0: coverage += 7.0
        if n_hybrid > 0: coverage += 6.0
        dims["coverage"] = min(20.0, coverage)

        # Authority: KG degree strength + passage source count
        max_deg = max((int(e.get("degree", 0) or 0) for e in entities), default=1) or 1
        dims["authority"] = min(20.0, 10.0 * (min(1.0, max_deg / 10.0)) + 10.0 * min(1.0, n_passages / 5.0))

        # Recency: default mid-score (real implementation would check timestamps)
        dims["recency"] = 15.0 if (n_entities + n_passages + n_hybrid) > 0 else 0.0

        # Consistency: agreement between paths
        if n_entities > 0 and n_passages > 0:
            dims["consistency"] = 15.0
        elif n_entities > 0 or n_passages > 0:
            dims["consistency"] = 10.0
        else:
            dims["consistency"] = 0.0
        # Bonus if hybrid also agrees
        if n_hybrid > 0:
            dims["consistency"] = min(20.0, dims["consistency"] + 5.0)

        total = round(sum(dims.values()), 1)
        return total, dims

    @classmethod
    def needs_reformulation(cls, total: float) -> bool:
        return total < cls.REFORMULATION_THRESHOLD

    @staticmethod
    def reformulate(query: str, dim_scores: dict[str, float]) -> str:
        """Drift-guarded query reformulation targeting weak dimensions."""
        weak = [k for k, v in dim_scores.items() if v < 10.0]
        if not weak:
            return query  # no weak dimensions — keep original query
        suffix = " ".join(
            f"Include more {d} evidence." for d in weak
        )
        return f"{query} {suffix}"[:500]


# ── Router ──────────────────────────────────────────────────────────────────


class HybridGraphRAGRouter:
    """Fuse graph traversal, vector RAG, and hybrid embeddings into one payload.

    Each retrieval path is independent and fail-soft — a missing backend
    (KG, RAG, pgvector) just skips that path. Feature-flag off → all methods
    return empty."""

    def __init__(self) -> None:
        self._kg_store: Any | None = None
        self._kb: Any | None = None
        self._hybrid_store: Any | None = None
        self._kg_store_resolved = False
        self._kb_resolved = False
        self._hybrid_resolved = False

    # ── lazy backend accessors ──────────────────────────────────────────────

    def _get_kg_store(self) -> Any | None:
        if not self._kg_store_resolved:
            try:
                from src.agentic_layer.services.kg_store import (
                    get_default_kg_store,
                )

                self._kg_store = get_default_kg_store()
            except Exception as exc:  # noqa: BLE001
                logger.debug("HybridGraphRAG: KG store unavailable: %s", exc)
                self._kg_store = None
            self._kg_store_resolved = True
        return self._kg_store

    def _get_kb(self) -> Any | None:
        if not self._kb_resolved:
            try:
                from src.agentic_layer.rag_knowledge_base import (
                    CorporateKnowledgeBase,
                )

                self._kb = CorporateKnowledgeBase()
            except Exception as exc:  # noqa: BLE001
                logger.debug("HybridGraphRAG: KB unavailable: %s", exc)
                self._kb = None
            self._kb_resolved = True
        return self._kb

    def _get_hybrid_store(self) -> Any | None:
        if not self._hybrid_resolved:
            try:
                from src.agentic_layer.services.kg_store_hybrid import (
                    HybridGraphVectorStore,
                    hybrid_store_enabled,
                )

                if hybrid_store_enabled():
                    self._hybrid_store = HybridGraphVectorStore()
                else:
                    self._hybrid_store = None
            except Exception as exc:  # noqa: BLE001
                logger.debug("HybridGraphRAG: hybrid store unavailable: %s", exc)
                self._hybrid_store = None
            self._hybrid_resolved = True
        return self._hybrid_store

    # ── main search ─────────────────────────────────────────────────────────

    def search(
        self,
        query: str,
        *,
        entity_type: str | None = None,
        asset_class: str | None = None,
        top_k: int = 5,
    ) -> dict[str, Any]:
        """Run all three retrieval paths, fuse, and rerank.

        Returns a plain dict (the serialised ``HybridGraphRAGResult``) so the
        tool layer never has to touch Pydantic — it forwards JSON-safe data."""
        if not _GRAPHRAG_ENABLED:
            return _empty_result()

        if not query or not query.strip():
            return _empty_result()

        q = query.strip()
        k = max(1, min(int(top_k), 20))

        # ── path A: graph traversal ─────────────────────────────────────
        entities, entity_ids = self._graph_search(q, entity_type, asset_class, k)

        # ── path B: vector RAG ──────────────────────────────────────────
        passages = self._rag_retrieve(q, k)

        # ── path C: hybrid embedding search ─────────────────────────────
        hybrid_matches = self._hybrid_search(q, entity_type, asset_class, k)

        # ── fuse & rerank ───────────────────────────────────────────────
        reranked = self._fuse_and_rerank(entities, passages, hybrid_matches)

        # ── P0.4 — evidence sufficiency scoring ──────────────────────────
        ev_total, ev_dims = EvidenceSufficiencyScorer.score(
            q, entities, passages, hybrid_matches
        )
        needs_reformulation = EvidenceSufficiencyScorer.needs_reformulation(
            ev_total
        )
        reformulated_query: str | None = (
            EvidenceSufficiencyScorer.reformulate(q, ev_dims)
            if needs_reformulation
            else None
        )

        # ── evidence subgraph ───────────────────────────────────────────
        evidence_graph = self._build_evidence_graph(entity_ids, hybrid_matches)

        # ── sources ─────────────────────────────────────────────────────
        sources = self._collect_sources(entities, passages, hybrid_matches)

        # ── answer hint ─────────────────────────────────────────────────
        answer_hint = self._synthesize_hint(q, entities, passages, hybrid_matches)

        result = HybridGraphRAGResult(
            answer_hint=answer_hint,
            entities=entities,
            passages=passages,
            hybrid_matches=hybrid_matches,
            reranked=reranked,
            sources=sources,
            evidence_graph=evidence_graph,
            evidence_sufficiency_score=ev_total,
            evidence_sufficiency_dims=ev_dims,
            needs_reformulation=needs_reformulation,
            reformulated_query=reformulated_query,
        )
        return result.model_dump()

    # ── path implementations (independent, fail-soft) ──────────────────────

    def _graph_search(
        self,
        query: str,
        entity_type: str | None,
        asset_class: str | None,
        k: int,
    ) -> tuple[list[dict[str, Any]], list[str]]:
        """Path A: KG search + subgraph expansion for top matches.

        Returns ``(entities, entity_ids)``."""
        try:
            from src.api.kg_service import kg_search as api_kg_search

            store = self._get_kg_store()
            data = api_kg_search(
                kg_store=store,
                query=query,
                country=None,
                asset_class=asset_class,
                limit=k,
            )
            results: list[dict[str, Any]] = data.get("results", [])[:k]
            eids = [str(r["id"]) for r in results if r.get("id")]
            return results, eids
        except Exception as exc:  # noqa: BLE001
            logger.debug("HybridGraphRAG: graph search failed: %s", exc)
            return [], []

    def _rag_retrieve(self, query: str, k: int) -> list[dict[str, Any]]:
        """Path B: text passage retrieval from the corporate KB."""
        try:
            kb = self._get_kb()
            if kb is None:
                return []
            return kb.retrieve_passages(query, k=k) or []
        except Exception as exc:  # noqa: BLE001
            logger.debug("HybridGraphRAG: RAG retrieval failed: %s", exc)
            return []

    def _hybrid_search(
        self,
        query: str,
        entity_type: str | None,
        asset_class: str | None,
        k: int,
    ) -> list[dict[str, Any]]:
        """Path C: semantic search over entity embeddings (hybrid store)."""
        try:
            store = self._get_hybrid_store()
            if store is None:
                return []
            raw = store.search_similar(
                query,
                top_k=k,
                entity_type=entity_type,
                asset_class=asset_class,
            )
            if not raw:
                return []
            # Apply hybrid rerank (blends embedding score + KG degree)
            return store.rerank_hybrid(raw)
        except Exception as exc:  # noqa: BLE001
            logger.debug("HybridGraphRAG: hybrid search failed: %s", exc)
            return []

    # ── P2.3 PankRAG sub-query decomposition ───────────────────────────────

    @staticmethod
    def _resolve_sub_queries(query: str) -> list[str]:
        """Decompose a multi-part question into atomic sub-queries.

        Uses heuristics (question words, conjunctions, punctuation) — zero
        LLM cost. Returns at least the original query."""
        import re

        q = query.strip()
        if not q:
            return [q]
        # Split on explicit separators: "and", ";", "?", "also", "additionally"
        parts = re.split(r"\s+(?:and|also|additionally)\s+|\s*;\s*|\s*\?\s*", q)
        parts = [p.strip().rstrip("?").strip() for p in parts if p.strip()]
        if len(parts) <= 1:
            return [q]
        # Deduplicate while preserving order
        seen: set[str] = set()
        unique: list[str] = []
        for p in parts:
            key = p.lower()
            if key not in seen:
                seen.add(key)
                unique.append(p)
        return unique if unique else [q]

    @staticmethod
    def _compute_dependency_score(
        sub_queries: list[str],
        item_sources: list[str],
    ) -> float:
        """Score how well the result set covers the sub-query dependency chain.

        Each sub-query that has at least one result from any source path
        contributes to the dependency score. Returns 0-1."""
        if len(sub_queries) <= 1:
            return 0.5  # single query — neutral
        covered = 0
        for sq in sub_queries:
            sq_lower = sq.lower()
            if any(sq_lower in str(src).lower() for src in item_sources):
                covered += 1
        return min(1.0, covered / len(sub_queries))

    # ── fusion & reranking ──────────────────────────────────────────────────

    def _fuse_and_rerank(
        self,
        entities: list[dict[str, Any]],
        passages: list[dict[str, Any]],
        hybrid_matches: list[dict[str, Any]],
    ) -> list[_RerankedItem]:
        """Blend graph, RAG, and hybrid results with weighted reranking.

        Formula: 0.4 * structural_norm + 0.4 * semantic_norm + 0.2 * hybrid_norm

        Structural = normalised KG degree (0–1).
        Semantic   = normalised RAG passage score (0–1, cosine similarity).
        Hybrid     = the ``hybrid_score`` from ``rerank_hybrid()`` (already 0–1).

        Returns a single list sorted by ``final_score`` descending.
        """
        items: list[_RerankedItem] = []

        # structural normalisation
        max_deg = max(
            (int(r.get("degree", 0) or 0) for r in entities), default=1
        ) or 1

        # semantic normalisation
        max_sem = max(
            (float(p.get("score", 0.0) or 0.0) for p in passages), default=1.0
        ) or 1.0

        # graph → structural score
        for r in entities:
            deg = int(r.get("degree", 0) or 0)
            struct = min(1.0, deg / max_deg)
            sem = 0.0
            hyb = 0.0
            final = 0.4 * struct + 0.4 * sem + 0.2 * hyb
            items.append(
                _RerankedItem(
                    source="graph",
                    entity_id=str(r.get("id") or ""),
                    name=str(r.get("name") or ""),
                    snippet=str(r.get("industryLabel") or ""),
                    structural_score=round(struct, 4),
                    semantic_score=0.0,
                    hybrid_score=0.0,
                    final_score=round(final, 4),
                    payload=r,
                )
            )

        # RAG → semantic score
        for p in passages:
            sem_norm = min(1.0, float(p.get("score", 0.0) or 0.0) / max_sem)
            final = 0.4 * 0.0 + 0.4 * sem_norm + 0.2 * 0.0
            items.append(
                _RerankedItem(
                    source="rag",
                    entity_id=None,
                    name=str(p.get("doc_id") or ""),
                    snippet=str(p.get("snippet") or "")[:400],
                    structural_score=0.0,
                    semantic_score=round(sem_norm, 4),
                    hybrid_score=0.0,
                    final_score=round(final, 4),
                    payload=p,
                )
            )

        # hybrid → hybrid_score (already 0–1 from rerank_hybrid)
        for h in hybrid_matches:
            hyb_val = float(h.get("hybrid_score", 0.0) or 0.0)
            struct_val = float(h.get("kg_degree", 0) or 0)
            # Normalise structural from hybrid results using same max
            struct_norm = min(1.0, struct_val / max(1, max_deg))
            sem_val = float(h.get("score", 0.0) or 0.0)
            sem_norm = min(1.0, sem_val / max(1.0, max_sem))
            final = 0.4 * struct_norm + 0.4 * sem_norm + 0.2 * hyb_val
            items.append(
                _RerankedItem(
                    source="hybrid",
                    entity_id=str(h.get("entity_id") or ""),
                    name=str(h.get("canonical_name") or ""),
                    snippet="",
                    structural_score=round(struct_norm, 4),
                    semantic_score=round(sem_norm, 4),
                    hybrid_score=round(hyb_val, 4),
                    final_score=round(final, 4),
                    payload=h,
                )
            )

        return sorted(items, key=lambda it: it.final_score, reverse=True)

    # ── evidence subgraph (lightweight {nodes, links} for cockpit render) ───

    def _build_evidence_graph(
        self,
        entity_ids: list[str],
        hybrid_matches: list[dict[str, Any]],
    ) -> dict[str, Any]:
        """Build a merged ego-graph around the top entity hits.

        Combines graph-search entity IDs and hybrid-match entity IDs, then
        expands each 1-hop via the KG edges. Returns the cockpit-compatible
        ``{nodes, links}`` shape."""
        all_ids: set[str] = set(entity_ids)
        for h in hybrid_matches:
            eid = str(h.get("entity_id") or "")
            if eid:
                all_ids.add(eid)
        if not all_ids:
            return {"nodes": [], "links": []}

        try:
            store = self._get_kg_store()
            if store is None:
                return {"nodes": [], "links": []}
            entities = store.all_entities()
            edges_list = getattr(store, "all_edges", lambda: [])()
        except Exception as exc:  # noqa: BLE001
            logger.debug("HybridGraphRAG: evidence graph build failed: %s", exc)
            return {"nodes": [], "links": []}

        # entity lookup
        by_id: dict[str, Any] = {}
        for e in entities:
            eid = str(getattr(e, "entity_id", "") or "")
            if eid:
                by_id[eid] = e

        # 1-hop expansion
        keep: set[str] = set(all_ids)
        for edge in edges_list:
            subj = str(getattr(edge, "subject_id", "") or "")
            obj = str(getattr(edge, "object_id", "") or "")
            if subj in all_ids and obj:
                keep.add(obj)
            if obj in all_ids and subj:
                keep.add(subj)

        # degree map
        degree: dict[str, int] = {}
        for edge in edges_list:
            subj = str(getattr(edge, "subject_id", "") or "")
            obj = str(getattr(edge, "object_id", "") or "")
            if subj:
                degree[subj] = degree.get(subj, 0) + 1
            if obj:
                degree[obj] = degree.get(obj, 0) + 1

        # nodes
        nodes: list[dict[str, Any]] = []
        for eid in keep:
            e = by_id.get(eid)
            if e is None:
                continue
            nodes.append(
                {
                    "id": eid,
                    "label": str(getattr(e, "canonical_name", "") or eid),
                    "entityType": getattr(e, "entity_type", None),
                    "assetClass": getattr(e, "asset_class", None),
                    "country": getattr(e, "country_iso2", None),
                    "lat": getattr(e, "latitude", None),
                    "lon": getattr(e, "longitude", None),
                    "degree": degree.get(eid, 0),
                }
            )

        # links (only among kept nodes)
        links: list[dict[str, Any]] = []
        for edge in edges_list:
            subj = str(getattr(edge, "subject_id", "") or "")
            obj = str(getattr(edge, "object_id", "") or "")
            if subj in keep and obj in keep:
                links.append(
                    {
                        "source": subj,
                        "target": obj,
                        "predicate": getattr(edge, "predicate", None),
                        "confidence": getattr(edge, "confidence", None),
                    }
                )

        return {"nodes": nodes, "links": links}

    # ── sources (provenance strings) ────────────────────────────────────────

    @staticmethod
    def _collect_sources(
        entities: list[dict[str, Any]],
        passages: list[dict[str, Any]],
        hybrid_matches: list[dict[str, Any]],
    ) -> list[str]:
        sourcelist: list[str] = []
        for r in entities:
            name = str(r.get("name") or "?")
            locality = str(r.get("locality") or "")
            label = f"{name}" + (f" ({locality})" if locality else "")
            sourcelist.append(label)
        for p in passages:
            doc = str(p.get("doc_id") or "?")
            sourcelist.append(f"doc:{doc}")
        for h in hybrid_matches:
            name = str(h.get("canonical_name") or "?")
            sourcelist.append(f"hybrid:{name}")
        return sourcelist

    # ── answer hint (lightweight synthesis from evidence) ───────────────────

    @staticmethod
    def _synthesize_hint(
        query: str,
        entities: list[dict[str, Any]],
        passages: list[dict[str, Any]],
        hybrid_matches: list[dict[str, Any]],
    ) -> str:
        """Build a short evidence-summary hint without an LLM call.

        Pure deterministic: counts + top entity names + key passage snippet."""
        parts: list[str] = []
        if entities:
            top_names = [
                str(r.get("name") or "?") for r in entities[:3]
            ]
            parts.append(
                f"Found {len(entities)} KG entities"
                + (f" including {', '.join(top_names)}" if top_names else "")
                + "."
            )
        if passages:
            parts.append(f"Retrieved {len(passages)} text passages.")
            if passages and passages[0].get("snippet"):
                parts.append(
                    f"Top passage: \"{passages[0]['snippet'][:200]}\""
                )
        if hybrid_matches:
            top_hybrid = [
                str(h.get("canonical_name") or "?")
                for h in hybrid_matches[:2]
            ]
            parts.append(
                f"Hybrid store matched {len(hybrid_matches)} entities"
                + (f" ({', '.join(top_hybrid)})" if top_hybrid else "")
                + "."
            )
        if not parts:
            return f"No evidence found for query: {query[:160]}"
        return " ".join(parts)


__all__ = [
    "HybridGraphRAGRouter",
    "HybridGraphRAGResult",
    "hybrid_graphrag_enabled",
]
