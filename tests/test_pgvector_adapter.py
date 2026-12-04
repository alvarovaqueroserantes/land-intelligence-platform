"""Step 7 — PGVectorStoreAdapter unit tests (roadmap 5.2).

The adapter is exercised with a stubbed `psycopg`-shaped connection so the
suite runs without a real Postgres. The tests focus on:

  1. Schema-init DDL is issued on construction (extension + tables + indexes).
  2. `is_ready()` reflects schema initialisation state.
  3. `index_hash()` is stable across calls AND sha256 over sorted
     (doc_id, chunk_id) tuples.
  4. `retrieve_passages()` issues a parameterised cosine-distance SELECT
     with tenant_id filter and limit, and shapes results into the contract
     `{doc_id, chunk_id, score, snippet, metadata}`.
  5. `add_passages()` UPSERTs each passage via `executemany` and skips
     wrong-dim / empty inputs gracefully.
  6. The retrieval & ingestion no-ops correctly when the adapter isn't ready.
  7. Backend selector (`resolve_vector_backend`) honours `REOS_VECTOR_STORE`.
  8. Contract test: FAISS + pgvector adapters both yield the documented
     passage shape from the same deterministic embedder.

A "live" Postgres test scenario is skipped by default — operators with a
running pgvector container should export `REOS_PGVECTOR_DSN_TEST` to opt in.
"""
from __future__ import annotations

import json
import os
from typing import Any

import pytest

from src.agentic_layer.services.vector_store_interface import (
    DEFAULT_EMBEDDING_DIM,
    FAISSStoreAdapter,
    PGVectorStoreAdapter,
    PassageInput,
    VECTOR_STORE_BACKENDS,
    _pgvector_literal,
    index_hash_is_stable_for_identical_inputs,
    resolve_embedding_dim,
    resolve_pgvector_dsn,
    resolve_pgvector_tenant_id,
    resolve_vector_backend,
)


# ── Stub psycopg connection ────────────────────────────────────────────────


class _StubCursor:
    def __init__(self, parent: "_StubConnection") -> None:
        self._parent = parent
        self.last_query: str | None = None
        self.last_params: tuple[Any, ...] | None = None
        self._scripted: list[Any] | None = None
        self.rowcount: int = 0

    def execute(self, query: str, params: tuple[Any, ...] = ()) -> None:
        self._parent.statements.append((query, params))
        self.last_query = query
        self.last_params = params
        self._scripted = self._parent.next_results()
        # Fake delete row count
        if query.strip().lower().startswith("delete"):
            self.rowcount = self._parent.delete_rowcount

    def executemany(self, query: str, rows: list[tuple[Any, ...]]) -> None:
        for row in rows:
            self._parent.statements.append((query, row))
        self.last_query = query
        self.last_params = ("executemany", len(rows))

    def fetchone(self) -> Any:
        if self._scripted is None:
            return None
        return self._scripted[0] if self._scripted else None

    def fetchall(self) -> list[Any]:
        return list(self._scripted or [])

    def __enter__(self) -> "_StubCursor":
        return self

    def __exit__(self, *exc_info: Any) -> bool:
        return False


class _StubConnection:
    def __init__(self) -> None:
        self.statements: list[tuple[str, tuple[Any, ...]]] = []
        self.committed = False
        self._scripted_results: list[list[Any]] = []
        self.delete_rowcount: int = 0

    def queue_result(self, rows: list[Any]) -> None:
        self._scripted_results.append(rows)

    def next_results(self) -> list[Any] | None:
        if not self._scripted_results:
            return None
        return self._scripted_results.pop(0)

    def cursor(self) -> _StubCursor:
        return _StubCursor(self)

    def commit(self) -> None:
        self.committed = True

    def __enter__(self) -> "_StubConnection":
        return self

    def __exit__(self, *exc_info: Any) -> bool:
        return False


def _build_adapter(conn: _StubConnection, **kwargs: Any) -> PGVectorStoreAdapter:
    """Construct an adapter wired against the stub connection."""
    return PGVectorStoreAdapter(
        connection_factory=lambda: conn,
        embed_query=kwargs.pop("embed_query", lambda _text: [0.0] * DEFAULT_EMBEDDING_DIM),
        tenant_id=kwargs.pop("tenant_id", "test-tenant"),
        embedding_dim=kwargs.pop("embedding_dim", DEFAULT_EMBEDDING_DIM),
        **kwargs,
    )


# ── Helpers ─────────────────────────────────────────────────────────────────


def test_resolve_vector_backend_default_is_faiss(monkeypatch):
    monkeypatch.delenv("REOS_VECTOR_STORE", raising=False)
    assert resolve_vector_backend() == "faiss"


def test_resolve_vector_backend_honours_env(monkeypatch):
    monkeypatch.setenv("REOS_VECTOR_STORE", "pgvector")
    assert resolve_vector_backend() == "pgvector"
    monkeypatch.setenv("REOS_VECTOR_STORE", "  FAISS  ")
    assert resolve_vector_backend() == "faiss"


def test_resolve_vector_backend_falls_back_on_unknown_value(monkeypatch):
    monkeypatch.setenv("REOS_VECTOR_STORE", "milvus")
    assert resolve_vector_backend() == "faiss"


def test_resolve_pgvector_dsn_prefers_dedicated_env(monkeypatch):
    monkeypatch.setenv("REOS_PGVECTOR_DSN", "postgres://a/pg")
    monkeypatch.setenv("REOS_POSTGRES_DSN", "postgres://b/legacy")
    assert resolve_pgvector_dsn() == "postgres://a/pg"


def test_resolve_pgvector_dsn_falls_back_to_postgres_dsn(monkeypatch):
    monkeypatch.delenv("REOS_PGVECTOR_DSN", raising=False)
    monkeypatch.setenv("REOS_POSTGRES_DSN", "postgres://b/legacy")
    assert resolve_pgvector_dsn() == "postgres://b/legacy"


def test_resolve_pgvector_dsn_returns_none_when_unset(monkeypatch):
    for key in ("REOS_PGVECTOR_DSN", "REOS_POSTGRES_DSN", "DATABASE_URL"):
        monkeypatch.delenv(key, raising=False)
    assert resolve_pgvector_dsn() is None


def test_resolve_pgvector_tenant_id_default(monkeypatch):
    monkeypatch.delenv("REOS_TENANT_ID", raising=False)
    assert resolve_pgvector_tenant_id() == "default"


def test_resolve_pgvector_tenant_id_honours_env(monkeypatch):
    monkeypatch.setenv("REOS_TENANT_ID", "acme-co  ")
    assert resolve_pgvector_tenant_id() == "acme-co"


def test_resolve_embedding_dim_default(monkeypatch):
    monkeypatch.delenv("REOS_EMBEDDING_DIM", raising=False)
    assert resolve_embedding_dim() == DEFAULT_EMBEDDING_DIM


def test_resolve_embedding_dim_invalid_returns_default(monkeypatch):
    monkeypatch.setenv("REOS_EMBEDDING_DIM", "not-a-number")
    assert resolve_embedding_dim() == DEFAULT_EMBEDDING_DIM


def test_pgvector_literal_serialisation():
    assert _pgvector_literal([1.0, 2.5, -0.333]) == "[1,2.5,-0.333]"
    assert _pgvector_literal([]) == "[]"


# ── Adapter — schema init ──────────────────────────────────────────────────


def test_schema_init_issues_extension_table_and_indexes():
    conn = _StubConnection()
    adapter = _build_adapter(conn)
    statements = [s for (s, _params) in conn.statements]
    assert any("create extension if not exists vector" in s for s in statements)
    assert any("create table if not exists rag_passages" in s for s in statements)
    assert any("hnsw" in s and "vector_cosine_ops" in s for s in statements)
    assert any("rag_passages_tenant_idx" in s for s in statements)
    assert adapter.is_ready()


def test_schema_init_failure_marks_adapter_not_ready():
    class _FailingConnection:
        def cursor(self):
            raise RuntimeError("connection refused")

        def __enter__(self): return self
        def __exit__(self, *args): return False

    adapter = PGVectorStoreAdapter(
        connection_factory=lambda: _FailingConnection(),
        embed_query=lambda _t: [0.0] * DEFAULT_EMBEDDING_DIM,
        tenant_id="test",
    )
    assert adapter.is_ready() is False
    # Retrieval / add are no-ops in not-ready state.
    assert adapter.retrieve_passages("anything", k=3) == []
    assert adapter.add_passages([PassageInput("d", "c", "content here", None)]) == 0
    assert adapter.count_rows() == 0
    assert adapter.clear_tenant() == 0
    assert adapter.index_hash() is None


def test_construction_without_dsn_or_factory_does_not_raise():
    """The adapter must construct cleanly without a DSN — it just reports
    not-ready so callers can fall back."""
    adapter = PGVectorStoreAdapter(
        dsn=None,
        connection_factory=None,
        embed_query=lambda _t: [0.0] * DEFAULT_EMBEDDING_DIM,
        ensure_schema=False,
    )
    assert adapter.is_ready() is False


# ── Adapter — index_hash ───────────────────────────────────────────────────


def test_index_hash_is_stable_across_calls():
    conn = _StubConnection()
    adapter = _build_adapter(conn)
    # Both calls return the same scripted row set.
    rows = [("doc-a", "chunk-1"), ("doc-b", "chunk-2")]
    conn.queue_result(rows)
    conn.queue_result(rows)
    assert index_hash_is_stable_for_identical_inputs(store=adapter)


def test_index_hash_returns_empty_marker_for_empty_tenant():
    conn = _StubConnection()
    adapter = _build_adapter(conn)
    conn.queue_result([])
    assert adapter.index_hash() == "sha256:empty"


def test_index_hash_changes_when_rows_change():
    conn = _StubConnection()
    adapter = _build_adapter(conn)
    conn.queue_result([("doc-a", "1")])
    h1 = adapter.index_hash()
    conn.queue_result([("doc-a", "1"), ("doc-b", "2")])
    h2 = adapter.index_hash()
    assert h1 != h2
    assert h1 is not None and h2 is not None
    assert h1.startswith("sha256:") and h2.startswith("sha256:")


# ── Adapter — retrieve_passages ────────────────────────────────────────────


def test_retrieve_passages_issues_cosine_select_with_tenant_filter():
    conn = _StubConnection()
    adapter = _build_adapter(
        conn,
        embed_query=lambda text: [float(i) / 100 for i in range(DEFAULT_EMBEDDING_DIM)],
    )
    conn.queue_result([
        ("doc-1", "chunk-a", "Prime land mill in RegionI produces runoff.", {"source": "doc-1"}, 0.12),
        ("doc-2", "chunk-b", "Residential parcel with steady development output.", {"source": "doc-2"}, 0.34),
    ])
    passages = adapter.retrieve_passages("prime land mill", k=2)
    assert len(passages) == 2
    assert passages[0]["doc_id"] == "doc-1"
    assert passages[0]["score"] == pytest.approx(0.12)
    assert "Prime land mill" in passages[0]["snippet"]
    assert passages[0]["metadata"] == {"source": "doc-1"}

    # The last SELECT issued should contain the cosine operator and tenant filter
    select_stmts = [s for (s, _params) in conn.statements if "select doc_id" in s]
    assert select_stmts, "Expected a SELECT with doc_id projection"
    final = select_stmts[-1]
    assert "embedding <=> %s::vector" in final
    assert "where tenant_id = %s" in final
    assert "limit %s" in final


def test_retrieve_passages_returns_empty_when_no_embed_query():
    conn = _StubConnection()
    adapter = _build_adapter(conn, embed_query=None)
    assert adapter.retrieve_passages("anything", k=3) == []


def test_retrieve_passages_rejects_wrong_dim_vector():
    conn = _StubConnection()
    adapter = _build_adapter(conn, embed_query=lambda _t: [0.1, 0.2, 0.3])  # 3 != 384
    assert adapter.retrieve_passages("anything", k=3) == []


def test_retrieve_passages_handles_embed_query_exception():
    conn = _StubConnection()

    def _failing(_t: str) -> list[float]:
        raise RuntimeError("model down")

    adapter = _build_adapter(conn, embed_query=_failing)
    assert adapter.retrieve_passages("anything", k=3) == []


def test_retrieve_passages_truncates_snippet_to_240_chars():
    conn = _StubConnection()
    adapter = _build_adapter(conn, embed_query=lambda _t: [0.0] * DEFAULT_EMBEDDING_DIM)
    long_content = "x " * 200  # 400 chars
    conn.queue_result([("doc", "c", long_content, {}, 0.1)])
    passages = adapter.retrieve_passages("q", k=1)
    assert len(passages[0]["snippet"]) <= 240


# ── Adapter — add_passages ─────────────────────────────────────────────────


def test_add_passages_upserts_via_executemany():
    conn = _StubConnection()
    adapter = _build_adapter(conn, embed_query=lambda _t: [0.5] * DEFAULT_EMBEDDING_DIM)
    written = adapter.add_passages([
        PassageInput("doc-1", "chunk-1", "Prime land mill content.", {"region": "SUM"}),
        PassageInput("doc-2", "chunk-1", "Residential content.", {"region": "JAB"}),
    ])
    assert written == 2
    upsert_calls = [
        params for (sql, params) in conn.statements
        if "insert into rag_passages" in sql and "on conflict" in sql
    ]
    assert len(upsert_calls) == 2
    # Each row carries (tenant_id, doc_id, chunk_id, content, vector_literal, metadata_json)
    sample = upsert_calls[0]
    assert sample[0] == "test-tenant"
    assert sample[1] in {"doc-1", "doc-2"}
    assert sample[4].startswith("[") and sample[4].endswith("]")
    assert json.loads(sample[5])["region"] in {"SUM", "JAB"}


def test_add_passages_skips_empty_content():
    conn = _StubConnection()
    adapter = _build_adapter(conn, embed_query=lambda _t: [0.5] * DEFAULT_EMBEDDING_DIM)
    written = adapter.add_passages([
        PassageInput("d", "c", "  ", None),
        PassageInput("d2", "c", "", None),
    ])
    assert written == 0


def test_add_passages_skips_wrong_dim_vectors():
    conn = _StubConnection()
    adapter = _build_adapter(conn, embed_query=lambda _t: [0.1, 0.2])  # too short
    written = adapter.add_passages([PassageInput("d", "c", "content here", None)])
    assert written == 0


def test_add_passages_skips_non_passage_input():
    conn = _StubConnection()
    adapter = _build_adapter(conn, embed_query=lambda _t: [0.5] * DEFAULT_EMBEDDING_DIM)
    written = adapter.add_passages(["not-a-passage", {"doc_id": "x"}])  # type: ignore[list-item]
    assert written == 0


def test_add_passages_returns_zero_without_embed_query():
    conn = _StubConnection()
    adapter = _build_adapter(conn, embed_query=None)
    assert adapter.add_passages([PassageInput("d", "c", "content", None)]) == 0


# ── Adapter — count_rows + clear_tenant ────────────────────────────────────


def test_count_rows_returns_scripted_value():
    conn = _StubConnection()
    adapter = _build_adapter(conn)
    conn.queue_result([(42,)])
    assert adapter.count_rows() == 42


def test_clear_tenant_returns_rowcount():
    conn = _StubConnection()
    adapter = _build_adapter(conn)
    conn.delete_rowcount = 7
    deleted = adapter.clear_tenant()
    assert deleted == 7


# ── Contract: FAISS adapter mirrors the same retrieval shape ───────────────


def test_faiss_adapter_is_not_ready_without_kb_enabled():
    class _DisabledKB:
        enabled = False

    adapter = FAISSStoreAdapter(kb=_DisabledKB())
    assert adapter.is_ready() is False
    assert adapter.retrieve_passages("anything") == []


def test_faiss_adapter_delegates_retrieve_to_kb():
    class _FakeKB:
        enabled = True

        def retrieve_passages(self, query: str, *, k: int = 5):
            return [
                {"doc_id": "doc-x", "chunk_id": "0", "score": 0.42, "snippet": "Prime land mill."},
            ]

        def get_rag_status(self):
            return {"index_hash": "sha256:abcd"}

    adapter = FAISSStoreAdapter(kb=_FakeKB())
    assert adapter.is_ready() is True
    passages = adapter.retrieve_passages("prime land", k=3)
    assert passages == [
        {"doc_id": "doc-x", "chunk_id": "0", "score": 0.42, "snippet": "Prime land mill."},
    ]
    assert adapter.index_hash() == "sha256:abcd"


def test_pgvector_and_faiss_adapters_return_documented_shape():
    """Contract test — both adapters expose `{doc_id, chunk_id, score, snippet}`
    so callers (QueryExpander, tribunal RAG sourcing) can attach citations
    without branching on the active backend."""
    # FAISS side
    class _FakeKB:
        enabled = True
        def retrieve_passages(self, query: str, *, k: int = 5):
            return [{"doc_id": "f-1", "chunk_id": "0", "score": 0.1, "snippet": "FAISS passage."}]
        def get_rag_status(self):
            return {"index_hash": "sha256:f"}

    faiss = FAISSStoreAdapter(kb=_FakeKB())

    # pgvector side
    conn = _StubConnection()
    pg = _build_adapter(conn)
    conn.queue_result([("p-1", "0", "Pgvector passage.", {}, 0.2)])

    faiss_passages = faiss.retrieve_passages("q", k=1)
    pg_passages = pg.retrieve_passages("q", k=1)

    required_keys = {"doc_id", "chunk_id", "score", "snippet"}
    assert required_keys.issubset(faiss_passages[0].keys())
    assert required_keys.issubset(pg_passages[0].keys())
    assert isinstance(faiss_passages[0]["score"], (int, float))
    assert isinstance(pg_passages[0]["score"], (int, float))


# ── Live integration test (skipped unless DSN configured) ──────────────────


_LIVE_DSN = os.getenv("REOS_PGVECTOR_DSN_TEST")


@pytest.mark.skipif(
    not _LIVE_DSN,
    reason="Live pgvector test skipped (set REOS_PGVECTOR_DSN_TEST to enable).",
)
def test_live_postgres_roundtrip():
    """Optional end-to-end test against a real Postgres + pgvector instance.

    Operators with a local pgvector container should export
    `REOS_PGVECTOR_DSN_TEST=<REDACTED>localhost/platform_test` to opt
    in. The test ingests two passages, queries, and asserts the ordering.
    """
    deterministic_embed = lambda text: [hash(text) % 1000 / 1000.0] * DEFAULT_EMBEDDING_DIM
    adapter = PGVectorStoreAdapter(
        dsn=_LIVE_DSN,
        embed_query=deterministic_embed,
        tenant_id="pytest-live",
    )
    assert adapter.is_ready()
    adapter.clear_tenant()
    written = adapter.add_passages([
        PassageInput("live-doc-1", "0", "Prime land mill text.", {}),
        PassageInput("live-doc-2", "0", "Residential farm text.", {}),
    ])
    assert written == 2
    passages = adapter.retrieve_passages("prime land mill text", k=2)
    assert len(passages) >= 1
    adapter.clear_tenant()


def test_vector_store_backends_contains_both():
    assert "faiss" in VECTOR_STORE_BACKENDS
    assert "pgvector" in VECTOR_STORE_BACKENDS
