"""Alembic environment (Phase 1A). DSN comes from src.runtime.db.get_dsn()."""
from __future__ import annotations

import pathlib
import sys
from logging.config import fileConfig

from alembic import context
from sqlalchemy import engine_from_config, pool

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from src.runtime.db import get_dsn  # noqa: E402

config = context.config
if config.config_file_name is not None:
    fileConfig(config.config_file_name)

# Migrations are explicit (op.execute / op.create_table); no autogenerate model.
target_metadata = None


def _dsn() -> str:
    dsn = get_dsn()
    if not dsn:
        raise RuntimeError(
            "No Postgres DSN configured (REOS_POSTGRES_DSN / DATABASE_URL). "
            "See docs/operations/postgres-everywhere.md."
        )
    return dsn


def run_migrations_offline() -> None:
    context.configure(
        url=_dsn(),
        target_metadata=target_metadata,
        literal_binds=True,
        dialect_opts={"paramstyle": "named"},
    )
    with context.begin_transaction():
        context.run_migrations()


def run_migrations_online() -> None:
    section = config.get_section(config.config_ini_section) or {}
    section["sqlalchemy.url"] = _dsn()
    connectable = engine_from_config(section, prefix="sqlalchemy.", poolclass=pool.NullPool)
    with connectable.connect() as connection:
        context.configure(connection=connection, target_metadata=target_metadata)
        with context.begin_transaction():
            context.run_migrations()


if context.is_offline_mode():
    run_migrations_offline()
else:
    run_migrations_online()
