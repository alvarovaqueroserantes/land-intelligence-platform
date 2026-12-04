# Persistence Layer (Postgres / pgvector / SQLite)

**Last Updated:** 2026-07-06
**Roadmap:** Steps 7–8 / Roadmap 5.2, 4.2 — signed off in phase-08-active-learning.md (KG cross-run), phase-09-schema-2.1.2.md (KG persistence).
**Source files:** [src/agentic_layer/services/kg_store.py](../../src/agentic_layer/services/kg_store.py), [src/agentic_layer/services/kg_store_postgres.py](../../src/agentic_layer/services/kg_store_postgres.py), [src/agentic_layer/services/vector_store_interface.py](../../src/agentic_layer/services/vector_store_interface.py), [src/agentic_layer/graph/memory.py](../../src/agentic_layer/graph/memory.py), [src/agentic_layer/graph/memory_postgres.py](../../src/agentic_layer/graph/memory_postgres.py), [ops/sql/](../../ops/sql/).

## Overview

The platform is **PoC-default-local**, **production-ready-Postgres**. All three persistence layers can be flipped from local-file backends to Postgres backends via environment variables, without code changes elsewhere:

| Subsystem | Local default | Postgres backend | Env switch |
|---|---|---|---|
| Vector store (RAG embeddings) | FAISS in-process | `PGVectorStoreAdapter` | `REOS_VECTOR_STORE=pgvector` |
| Knowledge Graph (cross-run entities + edges) | `cache/kg_store/v1.json` | `PostgresKGStore` | `REOS_KG_STORE=postgres` |
| Agentic memory (LangGraph checkpoints) | SQLite (`langgraph-checkpoint-sqlite`) | `PostgresAgenticMemory` | `REOS_MEMORY_BACKEND=postgres` |

Each backend is a drop-in protocol implementation. JSON / SQLite users do not pay the `psycopg` import cost.

## 1. Vector Store

### Adapter contract

`VectorStoreAdapter` ([vector_store_interface.py](../../src/agentic_layer/services/vector_store_interface.py)) is a `Protocol`:

- `upsert_passages(passages: list[Passage]) -> None`
- `query_similar(embedding: np.ndarray, top_k: int, filters: dict) -> list[ScoredPassage]`
- `_initialize_schema()` — idempotent DDL execution (Postgres only)

### Backends

- **FAISS** (default) — in-process, persisted to `cache/faiss_index/`. Loaded on first call to `CorporateKnowledgeBase.query()`.
- **pgvector** — `PGVectorStoreAdapter` opt-in via `REOS_VECTOR_STORE=pgvector`.

### pgvector schema

DDL: [ops/sql/pgvector_init.sql](../../ops/sql/pgvector_init.sql). Bootstrap is idempotent: `_initialize_schema()` runs the same statements at adapter init.

```sql
CREATE TABLE rag_passages (
  id BIGSERIAL PRIMARY KEY,
  tenant_id TEXT NOT NULL DEFAULT 'default',
  doc_id TEXT NOT NULL,
  chunk_id TEXT NOT NULL,
  content TEXT NOT NULL,
  embedding vector(384) NOT NULL,
  metadata JSONB NOT NULL DEFAULT '{}',
  created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
  UNIQUE (tenant_id, doc_id, chunk_id)
);

CREATE INDEX rag_passages_embedding_hnsw
  ON rag_passages USING hnsw (embedding vector_cosine_ops)
  WITH (m = 16, ef_construction = 64);
```

- 384-dim is the output of `sentence-transformers/all-MiniLM-L6-v2`.
- HNSW with cosine ops; tune `ef_search` at query time.
- B-tree on `tenant_id` for tenant-scoped scans.
- View `rag_passages_by_tenant` aggregates row counts + last-write timestamps per tenant.

### Multi-tenant scope

Tenancy is composed from three env vars (defaults are `"default"`):

```text
REOS_TENANT_ID     = corporate_acme
REOS_WORKSPACE_ID  = ams_team_2026
REOS_PROJECT_ID    = country_a_q3
```

The adapter persists `tenant_id` on every row; `query_similar` filters automatically.

### Postgres connection

Connections are constructed from the first non-empty of `REOS_PGVECTOR_DSN`, `REOS_POSTGRES_DSN`, `DATABASE_URL`. Lazy `psycopg` import is enforced — adapters that are not used do not require the driver.

## 2. Knowledge Graph (Cross-Run)

### Why persistent?

LandIntel discovers companies and facilities run-by-run. Without persistence, every run re-discovers the same supply chain from scratch and the operator never sees "we've seen this company before, here's its history". The cross-run KG closes that loop.

### Entity model

`KGEntity` ([knowledge_graph.py](../../src/agentic_layer/schemas/knowledge_graph.py)):

```text
entity_id          UUID5(country_iso2 + normalized_canonical_name)
canonical_name     "Peer C Plantation Berhad"
entity_type        company | facility | region | asset_class | technology
country_iso2       "MY"
asset_class        "industrial_land"
aliases            ["Peer C Plantation", "SDB"]
industry_code      Phase 17.13-B
industry_label     Phase 17.13-B
lat, lon, address  Phase 17.13-B
estimated_size_sqm Phase 17.13-B
source_ids         Phase 17.13-B
first_seen_run_ref, last_seen_run_ref
```

`derive_entity_id(country_iso2, canonical_name)` is **deterministic** — the same `(country, normalised_name)` produces the same UUID5 across runs, with no central registry.

### Entity resolution levels

When LandIntel encounters a candidate, it walks five resolution levels:

0. **Operator override** — manual entity mapping via `POST /api/v1/land-intel/entity-override`. Highest priority.
1. **Deterministic** — UUID5 match on `(country_iso2, normalize_canonical_name(name))`.
2. **Embedding cosine** — sentence-transformer similarity ≥ 0.85 within the same `(country, asset_class)` block.
3. **LLM disambiguation** — Haiku-class LLM resolves ambiguous matches.
4. **Fresh** — new entity created.

See [technical/knowledge-graph.md](knowledge-graph.md) for the full algorithm.

### Backends

- **JSON store** (default) — single file at `cache/kg_store/v1.json`. Loaded on first `kg.upsert(...)`. Suitable for PoC / single-analyst.
- **PostgresKGStore** — multi-tenant. Opt-in via `REOS_KG_STORE=postgres`.

### Postgres schema

DDL: [ops/sql/kg_init.sql](../../ops/sql/kg_init.sql).

```sql
CREATE TABLE kg_entities (
  tenant_id TEXT NOT NULL,
  entity_id TEXT NOT NULL,
  canonical_name TEXT NOT NULL,
  entity_type TEXT DEFAULT 'company',
  country_iso2 TEXT,
  asset_class TEXT,
  industry_code TEXT,
  industry_label TEXT,
  latitude DOUBLE PRECISION,
  longitude DOUBLE PRECISION,
  address_line TEXT,
  locality TEXT,
  region TEXT,
  estimated_size_sqm DOUBLE PRECISION,
  aliases JSONB DEFAULT '[]',
  source_ids JSONB DEFAULT '[]',
  first_seen_run_ref TEXT,
  last_seen_run_ref TEXT,
  created_at TIMESTAMPTZ DEFAULT NOW(),
  updated_at TIMESTAMPTZ DEFAULT NOW(),
  PRIMARY KEY (tenant_id, entity_id)
);

CREATE TABLE kg_edges (
  tenant_id TEXT NOT NULL,
  edge_id TEXT NOT NULL,
  subject_id TEXT NOT NULL,
  predicate TEXT NOT NULL,
  object_id TEXT NOT NULL,
  confidence DOUBLE PRECISION DEFAULT 0.6,
  evidence_run_refs JSONB DEFAULT '[]',
  first_observed_at TIMESTAMPTZ DEFAULT NOW(),
  last_observed_at TIMESTAMPTZ DEFAULT NOW(),
  PRIMARY KEY (tenant_id, edge_id)
);
```

Indexes:

- Composite `(tenant_id, country_iso2, asset_class)` for fast blocking during entity resolution Level 1.
- Composite `(tenant_id, lower(canonical_name))` for first-two-token prefix prefilter before cosine match.
- Composite `(tenant_id, subject_id, predicate)` and `(tenant_id, object_id, predicate)` on edges.

Views `kg_entities_by_tenant`, `kg_edges_by_tenant` expose row counts and last-write timestamps per tenant.

### Provenance

Every entity carries `first_seen_run_ref` and `last_seen_run_ref`. Edges accumulate `evidence_run_refs` — each new run that re-observes an edge appends to the array. This makes the KG itself an audit trail.

## 3. Agentic Memory (LangGraph Checkpoints)

The LangGraph workflow can persist agent episodes for cross-conversation recall.

### Backends

- **JSON** — single file, dev-only.
- **SQLite** (default) — via `langgraph-checkpoint-sqlite`. Local file at `cache/agentic_memory.sqlite`.
- **Postgres** — `PostgresAgenticMemory` adapter.

### Postgres schema

Table `agentic_episodes` (auto-created at adapter init):

```sql
CREATE TABLE agentic_episodes (
  id BIGSERIAL PRIMARY KEY,
  tenant_id TEXT NOT NULL DEFAULT 'default',
  workspace_id TEXT NOT NULL DEFAULT 'default',
  user_prompt TEXT,
  city TEXT,
  investment_verdict JSONB,
  memo TEXT,
  created_at TIMESTAMPTZ DEFAULT NOW()
);
```

API:

- `store_episode(state, verdict, memo)` — persist a completed workflow turn.
- `recall_similar(city, keyword, top_k)` — retrieve relevant past episodes for supervisor context.

Same tenancy keys as the rest of the persistence layer.

## Configuration Cheat Sheet

| Variable | Purpose |
|---|---|
| `REOS_VECTOR_STORE=pgvector` | Switch RAG from FAISS to pgvector |
| `REOS_KG_STORE=postgres` | Switch KG from JSON file to Postgres |
| `REOS_MEMORY_BACKEND=postgres` | Switch agentic memory from SQLite to Postgres |
| `REOS_PGVECTOR_DSN` | Connection string for pgvector (highest priority) |
| `REOS_POSTGRES_DSN` | Generic Postgres connection string (used for KG + memory) |
| `DATABASE_URL` | Last-resort connection string |
| `REOS_TENANT_ID` | Tenant scope (default `"default"`) |
| `REOS_WORKSPACE_ID` | Workspace scope |
| `REOS_PROJECT_ID` | Project scope |

## Migration Pattern

For an existing JSON / SQLite deployment moving to Postgres:

1. Provision Postgres ≥ 15 with the `pgvector` extension.
2. Run the appropriate DDL (`ops/sql/pgvector_init.sql`, `ops/sql/kg_init.sql`). The adapters also self-bootstrap, so this is optional.
3. Set env vars; restart FastAPI + the Academy worker.
4. (Optional) Backfill from the JSON file — a one-off script reads `cache/kg_store/v1.json` and upserts into Postgres with `tenant_id = your_tenant`.

## Tests

- [tests/test_pgvector_adapter.py](../../tests/test_pgvector_adapter.py) — adapter contract, schema init, upsert + query.
- [tests/test_kg_store.py](../../tests/test_kg_store.py) — JSON store CRUD.
- [tests/test_kg_cross_run.py](../../tests/test_kg_cross_run.py) — cross-run accumulation, deterministic UUID5.
- [tests/test_memory_postgres.py](../../tests/test_memory_postgres.py) — checkpoint persistence.

## See Also

- [Knowledge Graph](knowledge-graph.md) — entity-resolution algorithm + visualisation
- Pipeline Stages Deep Dive (docs-vault record, 2026-07-06)
- Phase 8 Active Learning Sign-Off
- Phase 9 Schema 2.1.2 Sign-Off
- Research Roadmap — Items 4.2, 5.2 (docs-vault record of the WTB original, 2026-05-18)
