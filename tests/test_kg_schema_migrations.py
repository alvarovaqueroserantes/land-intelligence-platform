"""S2 — Idempotent SQLite migration tests."""
from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest

from src.agentic_layer.services.schema_migrations import (
    Migration,
    apply_all,
    applied_versions,
    current_version,
)


def _v1_schema(conn: sqlite3.Connection) -> None:
    conn.execute("CREATE TABLE IF NOT EXISTS sample (id INTEGER PRIMARY KEY, val TEXT)")


def _v2_migration(conn: sqlite3.Connection) -> None:
    try:
        conn.execute("ALTER TABLE sample ADD COLUMN extra TEXT")
    except sqlite3.OperationalError as exc:
        if "duplicate column" not in str(exc).lower():
            raise


def _v3_migration(conn: sqlite3.Connection) -> None:
    try:
        conn.execute("ALTER TABLE sample ADD COLUMN more TEXT")
    except sqlite3.OperationalError as exc:
        if "duplicate column" not in str(exc).lower():
            raise


def _connect(tmp_path: Path) -> sqlite3.Connection:
    db_path = tmp_path / "kg.sqlite3"
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    return conn


@pytest.fixture
def tmp_db(tmp_path):
    conn = _connect(tmp_path)
    _v1_schema(conn)
    yield conn, tmp_path / "kg.sqlite3"
    conn.close()


# ── Forward application ────────────────────────────────────────────────────


def test_apply_single_migration(tmp_db):
    conn, db_path = tmp_db
    migs = (Migration(2, "add_extra", "adds extra column", _v2_migration),)
    applied = apply_all(conn, db_path=db_path, migrations=migs)
    assert applied == (2,)
    assert current_version(conn) == 2


def test_apply_multiple_migrations_in_order(tmp_db):
    conn, db_path = tmp_db
    migs = (
        Migration(3, "add_more", "third", _v3_migration),
        Migration(2, "add_extra", "second", _v2_migration),
    )
    applied = apply_all(conn, db_path=db_path, migrations=migs)
    assert applied == (2, 3)  # sorted by version


def test_no_op_when_already_applied(tmp_db):
    conn, db_path = tmp_db
    migs = (Migration(2, "add_extra", "second", _v2_migration),)
    apply_all(conn, db_path=db_path, migrations=migs)
    re_applied = apply_all(conn, db_path=db_path, migrations=migs)
    assert re_applied == ()


def test_partial_application_skips_already_done(tmp_db):
    conn, db_path = tmp_db
    apply_all(
        conn, db_path=db_path,
        migrations=(Migration(2, "add_extra", "x", _v2_migration),),
    )
    # Now apply v2 + v3 → only v3 is new.
    applied = apply_all(
        conn, db_path=db_path,
        migrations=(
            Migration(2, "add_extra", "x", _v2_migration),
            Migration(3, "add_more",  "y", _v3_migration),
        ),
    )
    assert applied == (3,)


# ── Idempotent ALTER ──────────────────────────────────────────────────────


def test_migration_is_idempotent_at_column_level(tmp_db):
    """Reapplying a migration that already added a column should be a no-op."""
    conn, db_path = tmp_db
    migs = (Migration(2, "add_extra", "x", _v2_migration),)
    apply_all(conn, db_path=db_path, migrations=migs)
    # Manually re-run the migration body — should not raise.
    _v2_migration(conn)


# ── Pre-migration snapshot ─────────────────────────────────────────────────


def test_pre_migration_snapshot_created(tmp_db):
    conn, db_path = tmp_db
    # The base DB already exists — apply_all should snapshot before v2.
    migs = (Migration(2, "add_extra", "x", _v2_migration),)
    apply_all(conn, db_path=db_path, migrations=migs)
    snapshot = db_path.with_suffix(".pre-v2.sqlite3")
    assert snapshot.exists()


# ── Version table ──────────────────────────────────────────────────────────


def test_version_table_records_metadata(tmp_db):
    conn, db_path = tmp_db
    migs = (Migration(2, "add_extra", "adds extra col", _v2_migration),)
    apply_all(conn, db_path=db_path, migrations=migs)
    row = conn.execute(
        "SELECT version, name, description FROM _kg_schema_version WHERE version=2"
    ).fetchone()
    assert row["name"] == "add_extra"
    assert row["description"] == "adds extra col"


def test_applied_versions_returns_set(tmp_db):
    conn, db_path = tmp_db
    migs = (
        Migration(2, "v2", "", _v2_migration),
        Migration(3, "v3", "", _v3_migration),
    )
    apply_all(conn, db_path=db_path, migrations=migs)
    assert applied_versions(conn) == {2, 3}


def test_current_version_returns_zero_when_no_migrations(tmp_db):
    conn, _ = tmp_db
    assert current_version(conn) == 0
