"""S2 — Idempotent SQLite schema migrator.

Tracks applied migrations in a `_kg_schema_version` table inside the
same SQLite file. Each migration is a `Migration` dataclass with an
`apply(conn)` callable; the migrator runs them in registered order,
skipping any already-applied versions.

Safety guarantees:
  1. **Pre-migration snapshot** — before applying any new migration,
     copies the current SQLite file to
     `<db_path>.pre-v<N>.sqlite3` (where N is the target version).
     If migration fails, the operator restores from the snapshot.
  2. **Idempotent application** — running `apply_all()` twice is a
     no-op on the second call.
  3. **Transactional** — each migration runs inside its own
     `BEGIN ... COMMIT`. Partial migrations roll back cleanly.

Used by `services/entity_capacity_kg.EntityCapacityKG.__init__`.
"""
from __future__ import annotations

import shutil
import sqlite3
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

from src.config.logger import get_logger

logger = get_logger("SchemaMigrations")


@dataclass(frozen=True)
class Migration:
    """One schema migration step."""
    version: int
    name: str
    description: str
    apply: Callable[[sqlite3.Connection], None]


_VERSION_TABLE_SQL = """
CREATE TABLE IF NOT EXISTS _kg_schema_version (
    version       INTEGER PRIMARY KEY,
    name          TEXT NOT NULL,
    description   TEXT NOT NULL,
    applied_at    TEXT NOT NULL
)
"""


def _ensure_version_table(conn: sqlite3.Connection) -> None:
    conn.execute(_VERSION_TABLE_SQL)


def applied_versions(conn: sqlite3.Connection) -> set[int]:
    """Return the set of migration versions already applied to this DB."""
    _ensure_version_table(conn)
    rows = conn.execute("SELECT version FROM _kg_schema_version").fetchall()
    return {int(r[0]) for r in rows}


def _snapshot_before(db_path: Path, target_version: int) -> Path | None:
    """Copy the DB file to `<db_path>.pre-v<N>.sqlite3` before migration."""
    if not db_path.exists():
        return None
    snapshot = db_path.with_suffix(f".pre-v{target_version}.sqlite3")
    try:
        shutil.copy2(db_path, snapshot)
        return snapshot
    except OSError as exc:
        logger.warning(
            "Could not create pre-migration snapshot at %s: %s",
            snapshot, exc,
        )
        return None


def apply_all(
    conn: sqlite3.Connection,
    *,
    db_path: Path,
    migrations: tuple[Migration, ...],
) -> tuple[int, ...]:
    """Apply every migration whose version is missing from the
    `_kg_schema_version` table. Returns the versions actually applied
    (empty tuple on no-op).
    """
    _ensure_version_table(conn)
    seen = applied_versions(conn)
    pending = [m for m in migrations if m.version not in seen]
    if not pending:
        return ()

    pending.sort(key=lambda m: m.version)
    applied: list[int] = []
    for migration in pending:
        snapshot = _snapshot_before(db_path, migration.version)
        logger.info(
            "Applying schema migration v%d (%s) — pre-snapshot at %s",
            migration.version, migration.name,
            snapshot.name if snapshot else "<none>",
        )
        try:
            with conn:  # transactional
                migration.apply(conn)
                conn.execute(
                    "INSERT INTO _kg_schema_version (version, name, description, applied_at) "
                    "VALUES (?, ?, ?, ?)",
                    (
                        migration.version,
                        migration.name,
                        migration.description,
                        datetime.now(timezone.utc).isoformat(),
                    ),
                )
            applied.append(migration.version)
        except Exception as exc:  # noqa: BLE001
            logger.error(
                "Migration v%d (%s) failed; DB restored to pre-state by "
                "transaction rollback. Snapshot still at %s. Error: %s",
                migration.version, migration.name,
                snapshot.name if snapshot else "<none>",
                exc,
            )
            raise

    return tuple(applied)


def current_version(conn: sqlite3.Connection) -> int:
    """Return the highest applied migration version, or 0 if none."""
    versions = applied_versions(conn)
    return max(versions) if versions else 0
