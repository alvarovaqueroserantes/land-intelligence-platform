# Postgres-Everywhere — Setup & Migration

**Last Updated:** 2026-07-06
**Audience:** DevOps / operators provisioning the persistence layer.
**Source files:** `docker-compose.yml`, `alembic.ini`, `migrations/`, `src/runtime/db.py`, `scripts/migrate_state_to_postgres.py`, `ops/postgres/init/`.

> **TL;DR** — Make **one Postgres (+ pgvector) instance the single source of truth** for the knowledge graph, capacity/memory/posterior stores, the vector store, entity overrides, and run-state — in dev, CI, and production. This replaces the scattered JSON-on-disk + SQLite files (resolves D-031 / D-035 / D-037 / D-038 / D-039). Both stores fall back to JSON/FAISS automatically when the DSN is missing, so an un-provisioned dev box still runs. Opt in with `make db-up && make db-migrate && make db-import` then set `REOS_KG_STORE=postgres` / `REOS_VECTOR_STORE=pgvector`.

Goal: make **one Postgres (+ pgvector) instance the single source of truth** for
the knowledge graph, capacity/memory/posterior stores, the vector store, entity
overrides and run-state — in dev, CI and production. This replaces the scattered
JSON-on-disk + SQLite files. Resolves D-031/D-035/D-037/D-038/D-039 (I-007).

> Why: the KG and friends currently live in `cache/kg_store/*.json` and several
> `*.sqlite` files that drift per-branch and aren't multi-process safe. One
> Postgres fixes the lost-update/concurrency bugs and makes "ready for prod" a
> config flip, not a rewrite.

## 1. Prerequisites
- Docker + Docker Compose, **or** a managed Postgres 16 with the `vector`
  extension available.
- `pip install -r requirements-dev.txt` (pulls `alembic`, `pgvector`, `psycopg-pool`).

## 2. Bring up Postgres
```bash
make db-up        # docker compose up -d db  (pgvector/pgvector:pg16)
```
This starts Postgres on `localhost:5432` (db/user/pass = `arx`/`arx`/`arx`) and
the init script enables `vector`, `cube`, `earthdistance`. Override the port via
`REOS_PG_PORT`.

## 3. Point the app at it
Add to your `.env` (these are the recommended Postgres-everywhere settings):
```dotenv
REOS_POSTGRES_DSN="<REDACTED>localhost:5432/arx"
DATABASE_URL="<REDACTED>localhost:5432/arx"
REOS_KG_STORE="postgres"
REOS_VECTOR_STORE="pgvector"
```
Both stores fall back to JSON/FAISS automatically if the DSN is missing, so a
typo degrades gracefully rather than crashing.

## 4. Apply migrations
```bash
make db-migrate   # alembic upgrade head
```
Baseline `0001` enables the extensions idempotently (covers managed Postgres and
existing volumes). Per-store tables are created idempotently by each adapter on
first use; **future schema changes are new Alembic revisions** — never ad-hoc
`CREATE TABLE` in application code.

## 5. Migrate existing on-disk state (one-time)
```bash
python scripts/migrate_state_to_postgres.py            # dry-run: discover + count
python scripts/migrate_state_to_postgres.py --apply    # write KG into Postgres
# or: make db-import
```
- **Dry-run** (default, offline-safe) reports how many KG entities/edges, which
  SQLite DBs, and how many run dirs would be migrated.
- **`--apply`** upserts the KG (idempotent — safe to re-run). The SQLite stores
  (`entity_capacity`, `memory`, `posteriors`) and run-artifacts are discovered
  now and migrated in the next increment once the KG path is validated on your
  Postgres.

## 6. Verify
```bash
python -c "from src.runtime import db; print(db.healthcheck())"
# {'available': True}
python -m pytest tests/test_db.py -q
```

## Operational notes
- **Connection pooling** is via `psycopg_pool` (used automatically when
  installed; tune `REOS_PG_POOL_MAX`, default 10).
- **PostGIS** is optional. With it installed you can enable it in
  `migrations/versions/0001_baseline_extensions.py` and the KG geo-index uses
  GiST; without it, geo-proximity uses `earthdistance`/bucket math.
- **Backups**: `pg_dump arx > <backup-file>.sql` on a cron; production should use
  managed PITR.
- **Default flip**: once you've validated the live cutover, set
  `REOS_KG_STORE`/`REOS_VECTOR_STORE` in every environment (they're env-driven, no
  code change). The in-code defaults stay JSON/FAISS so an un-provisioned dev
  box still runs.

## Neo4j vs Postgres for the KG

Postgres-everywhere (this guide) is the relational single-source-of-truth path. The **Autonomous Land Scouting Swarm** uses a third KG backend — **Neo4j** (`REOS_KG_STORE=neo4j`) — because cross-run graph traversal over hundreds of thousands of accumulated entities is the swarm's native query shape. The two are not mutually exclusive: the KG store is a factory keyed on `REOS_KG_STORE` (`json` | `postgres` | `neo4j`), and all three honour the same deterministic UUID5 merge semantics. See [Knowledge Graph](../technical/knowledge-graph.md) for the backend comparison and [Swarm Runbook](swarm-runbook.md) for the Neo4j migration (`make kg-neo4j-import`).

## See Also

- [Knowledge Graph](../technical/knowledge-graph.md) — entity model + three storage backends (JSON / Postgres / Neo4j).
- [Persistence Layer](../technical/persistence-layer.md) — pgvector + Postgres KG + agentic memory.
- [LLM Cassettes](llm-cassettes.md) — the sibling deferred-live-step guide.
- Remediation Handoff (docs-vault record of the WTB original, 2026-06-16) — where the Postgres cutover sits in the remediation roadmap.
