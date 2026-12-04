-- P4 — KG geo-index migration (optional / opt-in).
--
-- Adds a GIST index on (latitude, longitude) for kg_entities so the
-- discovery-plan service's proximity lookups (`get_hints_for_geography_near`)
-- can be backed by an indexed earth_box(...) query instead of a sequential
-- scan. Idempotent: re-running is a no-op.
--
-- Requires the Postgres `earthdistance` and `cube` extensions. The DDL
-- below uses `CREATE EXTENSION IF NOT EXISTS` so it succeeds on a freshly
-- provisioned database; on databases where the extensions cannot be
-- installed (managed Postgres without superuser, etc.) the
-- PostgresKGStore catches the resulting error and falls back to the
-- non-indexed path with a single WARN log line. **No data is lost** by
-- skipping this migration — performance is the only thing that changes.

CREATE EXTENSION IF NOT EXISTS cube;
CREATE EXTENSION IF NOT EXISTS earthdistance;

CREATE INDEX IF NOT EXISTS kg_entities_geo_gix
    ON kg_entities
    USING gist (ll_to_earth(latitude, longitude))
    WHERE latitude IS NOT NULL AND longitude IS NOT NULL;
