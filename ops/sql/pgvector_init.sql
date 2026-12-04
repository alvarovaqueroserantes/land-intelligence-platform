-- pgvector_init.sql
-- Platform LandIntel — Roadmap 5.2 (Persistent Vector DB).
--
-- One-time schema bootstrap for the `rag_passages` table that backs
-- `PGVectorStoreAdapter`. Run against a Postgres 15+ instance with the
-- `pgvector` extension available:
--
--     psql "$REOS_PGVECTOR_DSN" -f ops/sql/pgvector_init.sql
--
-- The adapter also calls a subset of these statements idempotently from
-- `_initialize_schema()` so a CI run with a fresh container can bootstrap
-- itself. This file is the authoritative reference and the path operators
-- should run during multi-tenant production setup.
--
-- Embedding dimension:
--   The default embedding model is `sentence-transformers/all-MiniLM-L6-v2`
--   which emits 384-d L2-normalised vectors. Override with REOS_EMBEDDING_DIM
--   if you swap models — the adapter validates the dim before INSERT.

create extension if not exists vector;

create table if not exists rag_passages (
    id          bigserial primary key,
    tenant_id   text        not null default 'default',
    doc_id      text        not null,
    chunk_id    text        not null,
    content     text        not null,
    embedding   vector(384) not null,
    metadata    jsonb       not null default '{}'::jsonb,
    created_at  timestamptz not null default now(),
    unique (tenant_id, doc_id, chunk_id)
);

-- HNSW index for cosine-similarity ANN. Cosine matches our normalised
-- embeddings (build_local_embeddings sets normalize_embeddings=True).
-- m=16, ef_construction=64 is the pgvector default — good general-purpose
-- speed/recall tradeoff. Tune ef_search at query time when needed:
--     set hnsw.ef_search = 80;
create index if not exists rag_passages_embedding_hnsw
    on rag_passages
    using hnsw (embedding vector_cosine_ops)
    with (m = 16, ef_construction = 64);

-- Tenant-scope queries filter on tenant_id BEFORE the vector predicate,
-- so a btree index on tenant_id is meaningful even though the table is
-- typically small per tenant.
create index if not exists rag_passages_tenant_idx
    on rag_passages (tenant_id);

-- Convenience view for ops: row count per tenant.
create or replace view rag_passages_by_tenant as
    select tenant_id, count(*) as rows, max(created_at) as last_write
      from rag_passages
     group by tenant_id;
