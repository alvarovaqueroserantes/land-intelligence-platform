-- Phase 1A — enable the extensions every WTB store may need. Runs once on a
-- fresh data volume (docker-entrypoint-initdb.d). Alembic migration 0001 also
-- applies these idempotently for existing volumes / managed Postgres.
CREATE EXTENSION IF NOT EXISTS vector;
CREATE EXTENSION IF NOT EXISTS cube;
CREATE EXTENSION IF NOT EXISTS earthdistance;
-- PostGIS is optional; uncomment if your image/cluster provides it.
-- CREATE EXTENSION IF NOT EXISTS postgis;
