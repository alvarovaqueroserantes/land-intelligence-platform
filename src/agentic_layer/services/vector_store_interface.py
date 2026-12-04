"""VectorStoreInterface — typed boundary between the RAG call sites and the
underlying vector store backend.

Two adapters ship today:
  - `FAISSStoreAdapter`  — wraps the legacy `CorporateKnowledgeBase` whose
                           FAISS-on-disk cache persists across runs locally.
  - `PGVectorStoreAdapter` — Postgres + pgvector backend that provides
                           multi-tenant cross-run accumulation. Used when
                           the operator sets `REOS_VECTOR_STORE=pgvector` and
                           supplies a DSN.

Backend selection is `REOS_VECTOR_STORE` (default `faiss`). When the pgvector
backend is requested but the DSN / extension is missing, the system falls
back to FAISS rather than failing — keeping the offline default path green.

Roadmap reference: docs-vault:docs/08-knowledge/wtb/improvement-plan/2026-05-18_research-roadmap.md §5.2
                   docs-vault:docs/08-knowledge/wtb/improvement-plan/2026-05-09_sitescout-improvement-plan.md §8 G-11
"""
from __future__ import annotations

import hashlib
import json
import os
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any, Callable, Protocol

from src.config.logger import get_logger

logger = get_logger("VectorStore")


VECTOR_STORE_BACKENDS: set[str] = {"faiss", "pgvector"}
DEFAULT_VECTOR_BACKEND = "faiss"

# ── Embedding dimension (must match the embedder used by the KB) ────────────
# Default is `sentence-transformers/all-MiniLM-L6-v2` → 384 dims. Operators
# overriding the embedder must also set REOS_EMBEDDING_DIM to match.
DEFAULT_EMBEDDING_DIM = 384


def resolve_vector_backend() -> str:
    raw = os.getenv("REOS_VECTOR_STORE", DEFAULT_VECTOR_BACKEND).strip().lower()
    return raw if raw in VECTOR_STORE_BACKENDS else DEFAULT_VECTOR_BACKEND


def resolve_pgvector_dsn() -> str | None:
    """Pull the pgvector DSN from `REOS_PGVECTOR_DSN`, falling back to the
    shared Postgres DSN (`REOS_POSTGRES_DSN` / `DATABASE_URL`)."""
    for key in ("REOS_PGVECTOR_DSN", "REOS_POSTGRES_DSN", "DATABASE_URL"):
        value = os.getenv(key)
        if value and value.strip():
            return value.strip()
    return None


def resolve_pgvector_tenant_id() -> str:
    return os.getenv("REOS_TENANT_ID", "default").strip() or "default"


def resolve_embedding_dim() -> int:
    raw = os.getenv("REOS_EMBEDDING_DIM")
    if not raw:
        return DEFAULT_EMBEDDING_DIM
    try:
        return max(1, int(raw))
    except (TypeError, ValueError):
        return DEFAULT_EMBEDDING_DIM


# ── Passage record ──────────────────────────────────────────────────────────


@dataclass(frozen=True)
class PassageInput:
    """Input record for `add_passages`. Mirrors the retrieval contract
    (doc_id + chunk_id + content + free-form metadata) used by callers."""
    doc_id: str
    chunk_id: str
    content: str
    metadata: dict[str, Any] | None = None


# ── Protocol ────────────────────────────────────────────────────────────────


class VectorStoreInterface(Protocol):
    """The minimal contract every vector-store backend must implement."""

    backend: str

    def is_ready(self) -> bool: ...

    def index_hash(self) -> str | None: ...

    def retrieve_passages(
        self, query: str, *, k: int = 5
    ) -> list[dict[str, Any]]: ...


# ── FAISS adapter (wraps the legacy CorporateKnowledgeBase) ─────────────────


class FAISSStoreAdapter:
    """Adapter that exposes `CorporateKnowledgeBase` through `VectorStoreInterface`.

    Pure wrapper — all behaviour delegates to the existing KB instance.
    """

    backend = "faiss"

    def __init__(self, *, kb: Any) -> None:
        self._kb = kb

    def is_ready(self) -> bool:
        return bool(getattr(self._kb, "enabled", False))

    def index_hash(self) -> str | None:
        try:
            status = self._kb.get_rag_status()
        except Exception:
            return None
        return status.get("index_hash") if isinstance(status, dict) else None

    def retrieve_passages(self, query: str, *, k: int = 5) -> list[dict[str, Any]]:
        if not self.is_ready():
            return []
        return self._kb.retrieve_passages(query, k=k)


# ── pgvector adapter ────────────────────────────────────────────────────────


class PGVectorStoreAdapter:
    """Postgres + pgvector backed vector store.

    Public surface (matches `VectorStoreInterface`):
      - `is_ready()`             — connection works AND the table exists.
      - `index_hash()`           — stable across runs when the tenant's row
                                   set is unchanged (sha256 over sorted
                                   `(doc_id, chunk_id)` tuples).
      - `retrieve_passages(q, k)`— embed `q` via `embed_query`, then run a
                                   cosine top-k query with HNSW.

    Additional surface (called by the KB during ingestion):
      - `add_passages([PassageInput, ...])` — bulk UPSERT.
      - `clear_tenant()`         — wipe the tenant's rows (tests / re-ingest).
      - `count_rows()`           — tenant-scoped row count.

    Construction
    ------------
    The adapter is "lazy": it does not import `psycopg` until a method that
    needs a connection is called. This keeps tests + offline runs free of
    the dependency. Tests inject `connection_factory=lambda: stub` to drive
    the cursor protocol without a real Postgres.

    `embed_query` is a callable that maps `str -> list[float]`. The KB hands
    in `embeddings.embed_query` so we share a single HuggingFace model. When
    absent, retrieval is a no-op.
    """

    backend = "pgvector"

    SCHEMA_DDL = (
        "create extension if not exists vector;",
        "create table if not exists rag_passages ("
        " id bigserial primary key,"
        " tenant_id text not null default 'default',"
        " doc_id text not null,"
        " chunk_id text not null,"
        " content text not null,"
        " embedding vector({dim}) not null,"
        " metadata jsonb not null default '{{}}'::jsonb,"
        " created_at timestamptz not null default now(),"
        " unique (tenant_id, doc_id, chunk_id)"
        ");",
        "create index if not exists rag_passages_tenant_idx on rag_passages (tenant_id);",
        "create index if not exists rag_passages_embedding_hnsw"
        " on rag_passages using hnsw (embedding vector_cosine_ops)"
        " with (m = 16, ef_construction = 64);",
    )

    def __init__(
        self,
        *,
        dsn: str | None = None,
        connection_factory: Callable[[], Any] | None = None,
        embed_query: Callable[[str], list[float]] | None = None,
        tenant_id: str | None = None,
        embedding_dim: int | None = None,
        ensure_schema: bool = True,
    ) -> None:
        self._dsn = dsn or resolve_pgvector_dsn()
        self._connection_factory = connection_factory
        self._embed_query = embed_query
        self._tenant_id = (tenant_id or resolve_pgvector_tenant_id()).strip() or "default"
        self._embedding_dim = int(embedding_dim or resolve_embedding_dim())
        self._schema_ready = False
        if self._dsn is None and connection_factory is None:
            logger.info(
                "PGVectorStoreAdapter constructed without a DSN; calls will fail-soft."
            )
        if ensure_schema:
            self._initialize_schema()

    # ── Connection management ─────────────────────────────────────────

    def _connect(self):
        if self._connection_factory is not None:
            return self._connection_factory()
        if not self._dsn:
            raise RuntimeError(
                "PGVectorStoreAdapter requires REOS_PGVECTOR_DSN, REOS_POSTGRES_DSN, "
                "or DATABASE_URL when no connection_factory is injected."
            )
        try:
            import psycopg  # type: ignore
        except ImportError as exc:  # pragma: no cover — optional dep
            raise RuntimeError("psycopg[binary] is required for PGVectorStoreAdapter") from exc
        return psycopg.connect(self._dsn)

    def _initialize_schema(self) -> None:
        try:
            with self._connect() as conn:
                with conn.cursor() as cur:
                    for stmt in self.SCHEMA_DDL:
                        cur.execute(stmt.format(dim=self._embedding_dim))
                conn.commit()
            self._schema_ready = True
            logger.info(
                "PGVectorStoreAdapter schema ensured (tenant=%s, dim=%d).",
                self._tenant_id, self._embedding_dim,
            )
        except Exception as exc:
            logger.warning(
                "PGVectorStoreAdapter schema init failed: %s. Adapter will report not-ready.",
                exc,
            )
            self._schema_ready = False

    # ── Interface methods ─────────────────────────────────────────────

    def is_ready(self) -> bool:
        return bool(self._schema_ready) and (self._dsn is not None or self._connection_factory is not None)

    def index_hash(self) -> str | None:
        """Stable sha256 over the tenant's `(doc_id, chunk_id)` tuples.

        Returns None when the adapter is not ready. Two consecutive calls
        with no writes in between MUST return the same value (verified by
        `index_hash_is_stable_for_identical_inputs`).
        """
        if not self.is_ready():
            return None
        try:
            with self._connect() as conn:
                with conn.cursor() as cur:
                    cur.execute(
                        "select doc_id, chunk_id from rag_passages"
                        " where tenant_id = %s order by doc_id, chunk_id",
                        (self._tenant_id,),
                    )
                    rows = cur.fetchall()
        except Exception as exc:
            logger.warning("PGVectorStoreAdapter index_hash query failed: %s", exc)
            return None
        if not rows:
            return "sha256:empty"
        serialised = json.dumps(
            [(str(d), str(c)) for d, c in rows],
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
        return "sha256:" + hashlib.sha256(serialised).hexdigest()

    def retrieve_passages(self, query: str, *, k: int = 5) -> list[dict[str, Any]]:
        """Embed `query`, return up to `k` rows ranked by cosine distance.

        Returns an empty list when:
          - the adapter is not ready,
          - no `embed_query` callable was injected,
          - the query embeds to an empty / wrong-dim vector,
          - or the SELECT fails.
        """
        if not self.is_ready():
            return []
        if self._embed_query is None:
            logger.debug(
                "PGVectorStoreAdapter.retrieve_passages called without an embed_query "
                "callable; returning [] (KB likely forgot to hand in embeddings)."
            )
            return []
        try:
            vector = list(self._embed_query(str(query or "")))
        except Exception as exc:
            logger.warning("PGVectorStoreAdapter embed_query failed: %s", exc)
            return []
        if not vector or len(vector) != self._embedding_dim:
            logger.warning(
                "PGVectorStoreAdapter query vector dim mismatch (got %d, expected %d).",
                len(vector), self._embedding_dim,
            )
            return []
        try:
            with self._connect() as conn:
                with conn.cursor() as cur:
                    cur.execute(
                        "select doc_id, chunk_id, content, metadata,"
                        " (embedding <=> %s::vector) as cosine_distance"
                        " from rag_passages"
                        " where tenant_id = %s"
                        " order by embedding <=> %s::vector"
                        " limit %s",
                        (_pgvector_literal(vector), self._tenant_id, _pgvector_literal(vector), int(max(1, k))),
                    )
                    rows = cur.fetchall()
        except Exception as exc:
            logger.warning("PGVectorStoreAdapter retrieve_passages failed: %s", exc)
            return []

        passages: list[dict[str, Any]] = []
        for doc_id, chunk_id, content, metadata, distance in rows:
            # Convert pgvector cosine distance ([0, 2]) into a similarity-ish
            # "score" (lower distance = higher relevance). Mirror FAISS where
            # `similarity_search_with_score` returns a distance the caller can
            # rank-low-is-better. Keep the raw distance under the same key
            # name for callers to sort consistently.
            try:
                score = float(distance)
            except (TypeError, ValueError):
                score = 0.0
            snippet = (str(content or "")).strip().replace("\n", " ")[:240]
            md = metadata if isinstance(metadata, dict) else {}
            passages.append(
                {
                    "doc_id": str(doc_id),
                    "chunk_id": str(chunk_id),
                    "score": score,
                    "snippet": snippet,
                    "metadata": md,
                }
            )
        return passages

    # ── Ingestion ─────────────────────────────────────────────────────

    def add_passages(self, passages: Iterable[PassageInput]) -> int:
        """Bulk-upsert passages. Returns the number of rows written.

        Embedding is computed per-passage via `embed_query` — for now this
        is a per-row Python call. When the KB hands in a HuggingFace
        embedder, the cost is amortised against the model boot only. Batch
        embedding is a future optimisation (the inserts then become COPY
        bulk).
        """
        if not self.is_ready():
            return 0
        if self._embed_query is None:
            logger.warning(
                "PGVectorStoreAdapter.add_passages called without embed_query — skipped."
            )
            return 0

        rows: list[tuple[str, str, str, str, str, str]] = []
        for passage in passages:
            if not isinstance(passage, PassageInput):
                continue
            content = str(passage.content or "").strip()
            if not content:
                continue
            try:
                vector = list(self._embed_query(content))
            except Exception as exc:
                logger.warning("PGVectorStoreAdapter embed_query failed during add: %s", exc)
                continue
            if not vector or len(vector) != self._embedding_dim:
                logger.warning(
                    "PGVectorStoreAdapter add: dim mismatch (got %d, expected %d) — skipping doc=%s chunk=%s",
                    len(vector), self._embedding_dim,
                    passage.doc_id, passage.chunk_id,
                )
                continue
            metadata_json = json.dumps(passage.metadata or {}, sort_keys=True, default=str)
            rows.append((
                self._tenant_id,
                str(passage.doc_id),
                str(passage.chunk_id),
                content,
                _pgvector_literal(vector),
                metadata_json,
            ))

        if not rows:
            return 0

        try:
            with self._connect() as conn:
                with conn.cursor() as cur:
                    cur.executemany(
                        "insert into rag_passages"
                        " (tenant_id, doc_id, chunk_id, content, embedding, metadata)"
                        " values (%s, %s, %s, %s, %s::vector, %s::jsonb)"
                        " on conflict (tenant_id, doc_id, chunk_id) do update set"
                        "   content = excluded.content,"
                        "   embedding = excluded.embedding,"
                        "   metadata = excluded.metadata",
                        rows,
                    )
                conn.commit()
        except Exception as exc:
            logger.warning("PGVectorStoreAdapter add_passages failed: %s", exc)
            return 0
        return len(rows)

    def clear_tenant(self) -> int:
        if not self.is_ready():
            return 0
        try:
            with self._connect() as conn:
                with conn.cursor() as cur:
                    cur.execute(
                        "delete from rag_passages where tenant_id = %s",
                        (self._tenant_id,),
                    )
                    deleted = cur.rowcount or 0
                conn.commit()
            return int(deleted)
        except Exception as exc:
            logger.warning("PGVectorStoreAdapter clear_tenant failed: %s", exc)
            return 0

    def count_rows(self) -> int:
        if not self.is_ready():
            return 0
        try:
            with self._connect() as conn:
                with conn.cursor() as cur:
                    cur.execute(
                        "select count(*) from rag_passages where tenant_id = %s",
                        (self._tenant_id,),
                    )
                    row = cur.fetchone()
                    return int(row[0]) if row else 0
        except Exception as exc:
            logger.warning("PGVectorStoreAdapter count_rows failed: %s", exc)
            return 0


def _pgvector_literal(vector: list[float]) -> str:
    """Serialise a Python list of floats into pgvector's wire format.

    pgvector accepts both `'[1,2,3]'::vector` text and a Python list when
    using psycopg with the pgvector type adapter. We use the text form for
    portability — psycopg parameter substitution wraps it in $1::vector via
    the explicit ``%s::vector`` cast in our SQL.
    """
    return "[" + ",".join(f"{float(v):.7g}" for v in vector) + "]"


# ── Test helper (exposed so the agent's wiring test can call it) ────────────


def index_hash_is_stable_for_identical_inputs(
    *, store: VectorStoreInterface
) -> bool:
    a = store.index_hash()
    b = store.index_hash()
    return a == b
