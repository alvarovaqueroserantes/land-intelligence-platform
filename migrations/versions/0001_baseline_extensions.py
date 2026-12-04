"""baseline: enable Postgres extensions (Phase 1A)

Establishes the migration baseline. Per-store table DDL is currently created
idempotently by each adapter (PostgresKGStore, PGVectorStoreAdapter, ...);
future schema changes are added as new Alembic revisions on top of this one.

Revision ID: 0001_baseline_extensions
Revises:
Create Date: 2026-05-31
"""
from __future__ import annotations

from alembic import op

revision = "0001_baseline_extensions"
down_revision = None
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute("CREATE EXTENSION IF NOT EXISTS vector")
    op.execute("CREATE EXTENSION IF NOT EXISTS cube")
    op.execute("CREATE EXTENSION IF NOT EXISTS earthdistance")
    # PostGIS is optional; uncomment if your cluster provides it and you want
    # the KG geo-index migration to use GiST instead of earthdistance.
    # op.execute("CREATE EXTENSION IF NOT EXISTS postgis")


def downgrade() -> None:
    op.execute("DROP EXTENSION IF EXISTS earthdistance")
    op.execute("DROP EXTENSION IF EXISTS cube")
    op.execute("DROP EXTENSION IF EXISTS vector")
