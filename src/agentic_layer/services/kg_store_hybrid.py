"""Spec 3, Tier-2 — hybrid graph + vector store (pgvector embeddings on entities).

Co-locates entity embeddings with the knowledge graph so the Assistant's
GraphRAG (Spec 8) can do **semantic + structural retrieval** over the same
parcels — a graph-traversal result can be reranked by embedding similarity, and
a vector-RAG result can be expanded with KG neighbours.

The store is **flag-gated** (``REOS_HYBRID_VECTOR_STORE=0`` by default) and
**offline-safe**: when disabled or when ``pgvector`` is unavailable, every
write is a no-op and every read gracefully falls back to the FAISS text index
(the default RAG).

Storage model (co-located):
  * each ``KGEntity`` gets a 384-dim (all-MiniLM-L6-v2) embedding of its
    ``(canonical_name, entity_type, description, asset_class, locality)``
    concatenated text — stored in the PG ``kg_entity_embeddings`` table as
    ``vector(384)``.
  * a similarity search returns the Top-K entities + their KG degree / edge
    count for the structural boost signal.

Design note: the embedding model is the same local one used by the RAG's
FAISS index (``CorporateKnowledgeBase``) — no extra dependency, no new API key,
no spend. The hybrid store augments the graph with embeddings; it does not
replace the FAISS text index or the Neo4j/Postgres graph store.
"""
from __future__ import annotations

import logging
import os
from typing import Any

logger = logging.getLogger(__name__)

_HYBRID_ENABLED = os.environ.get("REOS_HYBRID_VECTOR_STORE", "0") in ("1", "true", "yes")


def hybrid_store_enabled() -> bool:
    return _HYBRID_ENABLED


class HybridGraphVectorStore:
    """Co-located embeddings for KG entities (flag-gated, grace fail)."""

    def __init__(self) -> None:
        self._embed_model = None
        self._embed_name: str | None = None

    # ── embedding model (lazy, cached) ─────────────────────────────────────

    def _get_embedder(self):
        if self._embed_model is not None:
            return self._embed_model
        try:
            from sentence_transformers import SentenceTransformer

            name = "all-MiniLM-L6-v2"
            self._embed_model = SentenceTransformer(name)
            self._embed_name = name
            logger.info("Hybrid vector store: loaded embedding model %s", name)
            return self._embed_model
        except Exception as exc:
            logger.debug("Hybrid vector store: embedding model unavailable (%s)", exc)
            return None

    # ── entity text for embedding ──────────────────────────────────────────

    @staticmethod
    def _entity_text(entity: dict[str, Any] | Any) -> str:
        """Build a dense sentence from the entity's key fields for embedding."""
        if isinstance(entity, dict):
            raw = entity
        elif hasattr(entity, "model_dump"):
            raw = entity.model_dump()
        else:
            raw = {}
        parts: list[str] = []
        for field in ("canonical_name", "name", "entity_type", "asset_class",
                       "description", "locality", "country_iso2", "entity_label"):
            val = raw.get(field, "")
            if isinstance(val, str) and val.strip():
                parts.append(val.strip())
        return " | ".join(parts)

    # ── write (upsert embedding on merge) ──────────────────────────────────

    def upsert_entity_embedding(self, entity: dict[str, Any] | Any) -> bool:
        """Compute + store the embedding for one entity. No-op when disabled or
        when pgvector is unavailable. Returns ``True`` on success."""
        if not _HYBRID_ENABLED:
            return False
        text = self._entity_text(entity)
        if not text.strip():
            return False
        embedder = self._get_embedder()
        if embedder is None:
            return False
        try:
            embedding = embedder.encode([text], show_progress_bar=False)[0].tolist()
        except Exception as exc:
            logger.debug("Hybrid vector store: embed failed for entity: %s", exc)
            return False

        entity_id = ""
        if isinstance(entity, dict):
            entity_id = str(entity.get("entity_id") or entity.get("id") or "")
        elif hasattr(entity, "entity_id"):
            entity_id = str(getattr(entity, "entity_id", ""))

        if not entity_id:
            return False

        try:
            from src.agentic_layer.services.kg_store_postgres import _pg_connection

            conn = _pg_connection()
            if conn is None:
                return False
            with conn.cursor() as cur:
                cur.execute(
                    """
                    INSERT INTO kg_entity_embeddings (entity_id, embedding, model_name)
                    VALUES (%s, %s, %s)
                    ON CONFLICT (entity_id) DO UPDATE SET
                        embedding = EXCLUDED.embedding,
                        model_name = EXCLUDED.model_name,
                        updated_at = NOW()
                    """,
                    (entity_id, embedding, self._embed_name or "all-MiniLM-L6-v2"),
                )
            conn.commit()
            return True
        except Exception as exc:
            logger.debug("Hybrid vector store: pg upsert failed: %s", exc)
            return False

    # ── read (semantic search → top-K entity IDs + scores) ──────────────────

    def search_similar(
        self,
        query: str,
        *,
        top_k: int = 10,
        min_score: float = 0.0,
        entity_type: str | None = None,
        asset_class: str | None = None,
    ) -> list[dict[str, Any]]:
        """Semantic search over entity embeddings. Returns list of
        ``{entity_id, score, entity_type, canonical_name, kg_degree}`` or
        ``[]`` when disabled / unavailable."""
        if not _HYBRID_ENABLED:
            return []
        embedder = self._get_embedder()
        if embedder is None:
            return []
        try:
            q_embed = embedder.encode([query], show_progress_bar=False)[0].tolist()
        except Exception as exc:
            logger.debug("Hybrid vector store: query embed failed: %s", exc)
            return []

        try:
            from src.agentic_layer.services.kg_store_postgres import _pg_connection

            conn = _pg_connection()
            if conn is None:
                return []
            type_filter = ""
            params: list[Any] = [q_embed, top_k]
            if entity_type:
                type_filter = "AND ke.entity_type = %s"
                params.insert(1, entity_type)
            if asset_class:
                type_filter += " AND ke.asset_class = %s" if type_filter else " AND ke.asset_class = %s"
                params.insert(-1, asset_class)

            with conn.cursor() as cur:
                cur.execute(
                    f"""
                    SELECT e.entity_id, e.canonical_name, e.entity_type,
                           e.asset_class, e.country_iso2,
                           1 - (e.embedding <=> %s::vector) AS score,
                           COALESCE(ed.degree, 0) AS kg_degree
                    FROM kg_entity_embeddings e
                    LEFT JOIN (
                        SELECT source_entity_id AS entity_id, COUNT(*) AS degree
                        FROM kg_edges
                        GROUP BY source_entity_id
                    ) ed ON ed.entity_id = e.entity_id
                    WHERE e.embedding IS NOT NULL
                      {type_filter}
                    ORDER BY e.embedding <=> %s::vector
                    LIMIT %s
                    """,
                    params,
                )
                rows = cur.fetchall()
            cols = ["entity_id", "canonical_name", "entity_type", "asset_class",
                     "country_iso2", "score", "kg_degree"]
            results: list[dict[str, Any]] = []
            for row in rows:
                d = dict(zip(cols, row))
                if float(d.get("score", 0.0) or 0.0) >= min_score:
                    results.append(d)
            return results
        except Exception as exc:
            logger.debug("Hybrid vector store: search failed: %s", exc)
            return []

    # ── structural boost (rerank search results by KG connectivity) ─────────

    @staticmethod
    def rerank_hybrid(
        vector_results: list[dict[str, Any]],
        *,
        vector_weight: float = 0.6,
        degree_weight: float = 0.4,
        kg_degree_max: int | None = None,
    ) -> list[dict[str, Any]]:
        """Rerank a list of search results blending vector similarity with KG
        degree (the structural signal). Returns the same list with a ``hybrid``
        score field added and sorted by it (high→low)."""
        if not vector_results:
            return []
        max_deg = kg_degree_max or max((r.get("kg_degree", 0) or 0) for r in vector_results) or 1
        for r in vector_results:
            vec = float(r.get("score", 0.0) or 0.0)
            deg_norm = min(1.0, float(r.get("kg_degree", 0) or 0) / max_deg)
            r["hybrid_score"] = round(vector_weight * vec + degree_weight * deg_norm, 4)
        return sorted(vector_results, key=lambda r: r.get("hybrid_score", 0.0), reverse=True)


__all__ = ["HybridGraphVectorStore", "hybrid_store_enabled"]
