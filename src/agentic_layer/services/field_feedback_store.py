"""FieldFeedbackStore — Phase 8 (G-18 / TD-002) typed adapter layer.

Phase-8 publishes a typed Protocol over the documented `field_feedback`
table. Two concrete adapters:

  • `SQLiteFieldFeedbackStore` — wraps the existing `AgenticMemoryManager`
    (`cache/agentic_memory.db`). Phase-8 ships this as the live default.
  • `PostgresFieldFeedbackStore` — typed stub. Real implementation lands when
    `src/runtime/persistence/postgres.py` adds the `field_feedback` table.

Reference: docs-vault:docs/08-knowledge/wtb/improvement-plan/2026-05-09_sitescout-improvement-plan.md §8 G-18.
"""
from __future__ import annotations

import sqlite3
import threading
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Protocol

from src.agentic_layer.schemas.feedback import FieldFeedbackRecord


# ---------------------------------------------------------------------------
# Protocol
# ---------------------------------------------------------------------------


class FieldFeedbackStore(Protocol):
    """The typed contract Phase-8 G-18 acceptance criterion 1 binds to.

    Both backends (SQLite, future Postgres) must:
      • round-trip identical numbers through `compute_landintel_accuracy()`,
      • return the same `FieldFeedbackRecord` shape from `get_feedback_for_run`,
      • return the same negative-reward subset from `load_real_feedback_episodes`.
    """

    backend: str

    def store(self, record: FieldFeedbackRecord) -> int | None: ...

    def get_for_run(self, run_ref: str) -> list[FieldFeedbackRecord]: ...

    def all_records(self, *, limit: int | None = None) -> list[FieldFeedbackRecord]: ...

    def compute_accuracy(self, *, geography: str | None = None) -> float: ...

    def negative_reward_records(self, *, limit: int | None = None) -> list[FieldFeedbackRecord]: ...


# ---------------------------------------------------------------------------
# SQLite adapter — wraps the live `AgenticMemoryManager` schema
# ---------------------------------------------------------------------------


class SQLiteFieldFeedbackStore:
    """SQLite-backed adapter compatible with the existing
    `cache/agentic_memory.db.field_feedback` table.

    Behaviour parity with `AgenticMemoryManager.store_field_feedback`,
    `get_feedback_for_run`, and `compute_landintel_accuracy` is the Phase-8
    G-18 acceptance criterion. The Protocol methods delegate to the same
    SQL the memory manager uses, so the two paths are byte-equivalent.
    """

    backend = "sqlite"
    _SCHEMA = """
    CREATE TABLE IF NOT EXISTS field_feedback (
        id                 INTEGER PRIMARY KEY AUTOINCREMENT,
        timestamp          TEXT NOT NULL,
        run_ref            TEXT NOT NULL,
        task_index         INTEGER NOT NULL,
        target             TEXT,
        coordinates        TEXT,
        verified           INTEGER NOT NULL,
        -- `actual_gdv_local` is the `field_feedback` SQL column carrying the
        -- field-verified GDV/valuation signal in the land domain. Existing
        -- databases need a column migration from the former name.
        actual_gdv_local REAL,
        notes              TEXT,
        reward_signal      REAL NOT NULL,
        submitted_by       TEXT
    )
    """

    def __init__(self, *, db_path: Path | str) -> None:
        self._db_path = Path(db_path)
        self._lock = threading.RLock()
        self._db_path.parent.mkdir(parents=True, exist_ok=True)
        with sqlite3.connect(str(self._db_path)) as conn:
            conn.execute(self._SCHEMA)
            conn.commit()

    # ------------------------------------------------------------------
    # Protocol surface
    # ------------------------------------------------------------------

    def store(self, record: FieldFeedbackRecord) -> int | None:
        with self._lock, sqlite3.connect(str(self._db_path)) as conn:
            cursor = conn.execute(
                """
                INSERT INTO field_feedback
                (timestamp, run_ref, task_index, target, coordinates,
                 verified, actual_gdv_local, notes, reward_signal, submitted_by)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    (record.timestamp or datetime.now(UTC)).isoformat(),
                    record.run_ref,
                    int(record.task_index),
                    record.target,
                    record.coordinates,
                    int(bool(record.verified)),
                    record.actual_gdv_local,
                    record.notes,
                    float(record.reward_signal),
                    record.submitted_by,
                ),
            )
            conn.commit()
            return cursor.lastrowid

    def get_for_run(self, run_ref: str) -> list[FieldFeedbackRecord]:
        with self._lock, sqlite3.connect(str(self._db_path)) as conn:
            conn.row_factory = sqlite3.Row
            rows = conn.execute(
                """
                SELECT id, timestamp, run_ref, task_index, target, coordinates,
                       verified, actual_gdv_local, notes, reward_signal, submitted_by
                FROM field_feedback
                WHERE run_ref = ?
                ORDER BY task_index ASC
                """,
                (run_ref,),
            ).fetchall()
        return [self._row_to_record(row) for row in rows]

    def all_records(self, *, limit: int | None = None) -> list[FieldFeedbackRecord]:
        with self._lock, sqlite3.connect(str(self._db_path)) as conn:
            conn.row_factory = sqlite3.Row
            sql = "SELECT id, timestamp, run_ref, task_index, target, coordinates, verified, actual_gdv_local, notes, reward_signal, submitted_by FROM field_feedback ORDER BY id ASC"
            params: tuple[Any, ...] = ()
            if limit is not None and limit >= 0:
                sql += " LIMIT ?"
                params = (int(limit),)
            rows = conn.execute(sql, params).fetchall()
        return [self._row_to_record(row) for row in rows]

    def compute_accuracy(self, *, geography: str | None = None) -> float:
        with self._lock, sqlite3.connect(str(self._db_path)) as conn:
            if geography:
                row = conn.execute(
                    """
                    SELECT COUNT(*) as total, SUM(verified) as confirmed
                    FROM field_feedback
                    WHERE target LIKE ? OR coordinates LIKE ?
                    """,
                    (f"%{geography}%", f"%{geography}%"),
                ).fetchone()
            else:
                row = conn.execute(
                    "SELECT COUNT(*) as total, SUM(verified) as confirmed FROM field_feedback"
                ).fetchone()
        total = row[0] or 0
        confirmed = row[1] or 0
        return round(confirmed / max(total, 1), 4)

    def negative_reward_records(self, *, limit: int | None = None) -> list[FieldFeedbackRecord]:
        """Phase-8 surface for `load_real_feedback_episodes()` (feedback injection).

        Returns the documented subset where `reward_signal < 0` (rejected or
        valuation-overestimated tasks). The field-feedback training loop calls a
        function with this name on the memory manager; Phase 8 publishes the
        Protocol so future adapters keep the contract.
        """
        with self._lock, sqlite3.connect(str(self._db_path)) as conn:
            conn.row_factory = sqlite3.Row
            sql = "SELECT id, timestamp, run_ref, task_index, target, coordinates, verified, actual_gdv_local, notes, reward_signal, submitted_by FROM field_feedback WHERE reward_signal < 0 ORDER BY id ASC"
            params: tuple[Any, ...] = ()
            if limit is not None and limit >= 0:
                sql += " LIMIT ?"
                params = (int(limit),)
            rows = conn.execute(sql, params).fetchall()
        return [self._row_to_record(row) for row in rows]

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _row_to_record(row: sqlite3.Row) -> FieldFeedbackRecord:
        return FieldFeedbackRecord(
            feedback_id=int(row["id"]),
            timestamp=datetime.fromisoformat(row["timestamp"]) if row["timestamp"] else None,
            run_ref=str(row["run_ref"]),
            task_index=int(row["task_index"]),
            target=str(row["target"] or ""),
            coordinates=str(row["coordinates"] or ""),
            verified=bool(row["verified"]),
            actual_gdv_local=row["actual_gdv_local"],
            notes=str(row["notes"] or ""),
            reward_signal=float(row["reward_signal"] or 0.0),
            submitted_by=str(row["submitted_by"] or "analyst"),
        )

    @property
    def db_path(self) -> Path:
        return self._db_path


# ---------------------------------------------------------------------------
# Postgres stub — Phase-N+ swap when runtime/persistence is operational
# ---------------------------------------------------------------------------


class PostgresFieldFeedbackStore:
    """Phase-8 typed stub. The real implementation requires the documented
    `src/runtime/persistence/postgres.py` adapter to add a `field_feedback`
    table mirroring the SQLite schema (TD-002).

    Existence of the class is the contract: Phase-N+ swap is a one-line
    change in the agent constructor.
    """

    backend = "postgres"

    def __init__(self, *, dsn: str | None = None) -> None:
        self._dsn = dsn

    def store(self, record: FieldFeedbackRecord) -> int | None:  # pragma: no cover — stub
        raise NotImplementedError("PostgresFieldFeedbackStore is a Phase-N+ stub.")

    def get_for_run(self, run_ref: str) -> list[FieldFeedbackRecord]:  # pragma: no cover
        raise NotImplementedError("PostgresFieldFeedbackStore is a Phase-N+ stub.")

    def all_records(self, *, limit: int | None = None) -> list[FieldFeedbackRecord]:  # pragma: no cover
        raise NotImplementedError("PostgresFieldFeedbackStore is a Phase-N+ stub.")

    def compute_accuracy(self, *, geography: str | None = None) -> float:  # pragma: no cover
        raise NotImplementedError("PostgresFieldFeedbackStore is a Phase-N+ stub.")

    def negative_reward_records(self, *, limit: int | None = None) -> list[FieldFeedbackRecord]:  # pragma: no cover
        raise NotImplementedError("PostgresFieldFeedbackStore is a Phase-N+ stub.")
