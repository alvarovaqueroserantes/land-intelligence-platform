"""S4 — Active-learning queue.

Captures candidates that need human review:

  - **Disagreements** from the H2.A multi-registry fan-out (registries
    agree on the entity but their valuation estimates differ by > 15 %).
  - **Weak Tier-1 claims** from the H2.C IsSup demotion (LLM emitted
    a citation but self-graded the support as 'weak' or 'uncited').
  - **First-run candidates** for newly-bootstrapped countries — the
    operator should sanity-check the first batch before the system
    accepts pack-driven verdicts at scale.

Storage: a sibling table inside `entity_capacity_kg.sqlite3` so the
queue shares the existing connection + write-lock. Adding sibling
tables avoids the operational complexity of a second database file
while keeping the schema cleanly separated.

The Reflexion writeback service (S4.3) reads from this queue when an
operator submits a correction via the CLI; correction events propagate
back to `_overrides/<ISO2>.yaml` + the KG record + a `lessons_learned.jsonl`
file the discovery agent reads on its next run.
"""
from __future__ import annotations

import json
import sqlite3
import threading
from dataclasses import dataclass
from datetime import datetime, timezone
from enum import Enum
from typing import Any

from src.agentic_layer.services.entity_capacity_kg import (
    EntityCapacityKG,
    get_entity_capacity_kg,
)
from src.agentic_layer.services.schema_migrations import Migration, apply_all
from src.config.logger import get_logger

logger = get_logger("ActiveLearningQueue")


# ── Reason codes ───────────────────────────────────────────────────────────


class QueueReason(str, Enum):
    """Why a candidate landed in the queue.

    TODO(land): the reason VALUES `weak_gdv_support` / `uncited_gdv`
    are the kept persisted queue-reason contract (rows live in
    `entity_capacity_kg.sqlite3`; see `test_*`). They flag weak/uncited
    *valuation* support in the land domain; deep-rename only with a schema
    migration. Internal codes — never shown to operators verbatim.
    """
    REGISTRY_DISAGREEMENT  = "registry_disagreement"   # H2.A divergence
    WEAK_GDV_SUPPORT   = "weak_gdv_support"    # H2.C demotion (weak valuation support)
    UNCITED_GDV        = "uncited_gdv"         # H2.C demotion (uncited valuation)
    FIRST_RUN_BOOTSTRAP    = "first_run_bootstrap"     # S4 new country
    OPERATOR_FLAG          = "operator_flag"           # manual ops flag
    UNKNOWN                = "unknown"


class QueueStatus(str, Enum):
    PENDING   = "pending"
    RESOLVED  = "resolved"
    DISMISSED = "dismissed"


# ── Records ───────────────────────────────────────────────────────────────


@dataclass(frozen=True)
class QueueEntry:
    """One row in the active-learning queue."""
    queue_id: int
    canonical_name: str
    h3_r10_cell: str
    category: str
    country_iso2: str | None
    reason: str
    payload: dict[str, Any]
    status: str
    created_at_utc: str
    resolved_at_utc: str | None
    resolver: str | None
    resolution_note: str | None


# ── v3 migration — queue + lessons-learned index tables ────────────────────


def _migration_v3_active_learning_queue(conn: sqlite3.Connection) -> None:
    """Add `active_learning_queue` + `lessons_learned_index` sibling tables.

    Idempotent via `CREATE TABLE IF NOT EXISTS`.
    """
    conn.executescript(
        """
        CREATE TABLE IF NOT EXISTS active_learning_queue (
            queue_id        INTEGER PRIMARY KEY AUTOINCREMENT,
            canonical_name  TEXT NOT NULL,
            h3_r10_cell     TEXT NOT NULL,
            category        TEXT NOT NULL,
            country_iso2    TEXT,
            reason          TEXT NOT NULL,
            payload_json    TEXT NOT NULL DEFAULT '{}',
            status          TEXT NOT NULL DEFAULT 'pending',
            created_at_utc  TEXT NOT NULL,
            resolved_at_utc TEXT,
            resolver        TEXT,
            resolution_note TEXT
        );
        CREATE INDEX IF NOT EXISTS idx_alq_status
            ON active_learning_queue(status);
        CREATE INDEX IF NOT EXISTS idx_alq_country
            ON active_learning_queue(country_iso2);
        CREATE INDEX IF NOT EXISTS idx_alq_kg_pk
            ON active_learning_queue(canonical_name, h3_r10_cell, category);

        CREATE TABLE IF NOT EXISTS lessons_learned_index (
            lesson_id        INTEGER PRIMARY KEY AUTOINCREMENT,
            country_iso2     TEXT,
            category         TEXT,
            kind             TEXT NOT NULL,
            queue_id         INTEGER,
            run_ref          TEXT,
            applied_at_utc   TEXT NOT NULL,
            note             TEXT,
            FOREIGN KEY (queue_id) REFERENCES active_learning_queue(queue_id)
        );
        """
    )


def _build_migrations():
    return (
        Migration(
            version=3,
            name="active_learning_queue",
            description=(
                "Add active_learning_queue + lessons_learned_index sibling tables."
            ),
            apply=_migration_v3_active_learning_queue,
        ),
    )


_S4_MIGRATIONS = _build_migrations()


# ── Queue API ──────────────────────────────────────────────────────────────


class ActiveLearningQueue:
    """SQLite-backed sibling-table queue. Shares the entity-capacity-KG
    connection + write-lock, so a single SQLite file holds both layers.

    Construction triggers an idempotent migration pass that creates the
    queue + lessons-learned tables if they're absent.
    """

    def __init__(self, kg: EntityCapacityKG | None = None) -> None:
        self._kg = kg or get_entity_capacity_kg()
        self._apply_migrations()

    # ── Internals ──────────────────────────────────────────────────────────

    def _apply_migrations(self) -> None:
        with self._kg._write_lock, self._kg._connect() as conn:  # noqa: SLF001
            apply_all(conn, db_path=self._kg.db_path, migrations=_S4_MIGRATIONS)

    def _connect(self) -> sqlite3.Connection:
        return self._kg._connect()  # noqa: SLF001

    # ── Intake ────────────────────────────────────────────────────────────

    def enqueue(
        self,
        *,
        canonical_name: str,
        h3_r10_cell: str,
        category: str,
        reason: QueueReason | str,
        payload: dict[str, Any] | None = None,
        country_iso2: str | None = None,
    ) -> int:
        """Insert a new queue entry. Returns the auto-generated queue_id.

        Idempotency note: a candidate can land in the queue multiple times
        for the same reason in different runs — that's intentional. The
        UI surfaces the count of pending rows per (canonical_name,
        category) so an operator can see "this candidate has been flagged
        3 times in a row" and prioritise.
        """
        reason_str = reason.value if isinstance(reason, QueueReason) else str(reason)
        now_utc = datetime.now(timezone.utc).isoformat()
        payload_json = json.dumps(payload or {}, default=str)
        with self._kg._write_lock, self._connect() as conn:  # noqa: SLF001
            cursor = conn.execute(
                "INSERT INTO active_learning_queue "
                "(canonical_name, h3_r10_cell, category, country_iso2, "
                " reason, payload_json, status, created_at_utc) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                (canonical_name, h3_r10_cell, category, country_iso2,
                 reason_str, payload_json, QueueStatus.PENDING.value, now_utc),
            )
            return int(cursor.lastrowid)

    def enqueue_from_fanout_verdict(
        self,
        *,
        candidate: dict[str, Any],
        verdict: Any,                # registry_fanout.FanOutVerdict (avoid circular import)
        category: str,
        country_iso2: str | None = None,
    ) -> int | None:
        """Inspect a FanOutVerdict; enqueue when it carries a disagreement
        flag. Returns the queue_id or None if the verdict was clean."""
        if not getattr(verdict, "disagreement", False):
            return None
        from src.agentic_layer.services.entity_capacity_kg import (
            _canonical_name,
            _candidate_h3_cell,
        )
        canonical = _canonical_name(candidate)
        if not canonical:
            return None
        cell = _candidate_h3_cell(candidate) or "no_h3"
        sources = list(getattr(verdict, "sources", ()) or ())
        return self.enqueue(
            canonical_name=canonical,
            h3_r10_cell=cell,
            category=category,
            country_iso2=country_iso2,
            reason=QueueReason.REGISTRY_DISAGREEMENT,
            payload={
                "median_gdv": getattr(verdict, "median_gdv", None),
                "agreement_count": getattr(verdict, "agreement_count", 0),
                "sources": sources,
                "warnings": list(getattr(verdict, "warnings", ()) or ()),
                "unified_ids": dict(getattr(verdict, "unified_ids", {}) or {}),
                "hits_count": len(getattr(verdict, "hits", ()) or ()),
            },
        )

    def enqueue_weak_support(
        self,
        *,
        canonical_name: str,
        h3_r10_cell: str,
        category: str,
        gdv_support: str,             # 'weak' or 'uncited'
        country_iso2: str | None = None,
        original_citation: str | None = None,
        original_gdv: float | None = None,
    ) -> int:
        reason = (
            QueueReason.WEAK_GDV_SUPPORT
            if gdv_support == "weak"
            else QueueReason.UNCITED_GDV
        )
        return self.enqueue(
            canonical_name=canonical_name,
            h3_r10_cell=h3_r10_cell,
            category=category,
            country_iso2=country_iso2,
            reason=reason,
            payload={
                "gdv_support": gdv_support,
                "original_citation": original_citation,
                "original_gdv": original_gdv,
            },
        )

    # ── Resolution ────────────────────────────────────────────────────────

    def resolve(
        self,
        *,
        queue_id: int,
        resolver: str,
        resolution_note: str | None = None,
        status: QueueStatus = QueueStatus.RESOLVED,
    ) -> bool:
        """Mark a queue entry resolved (or dismissed)."""
        now_utc = datetime.now(timezone.utc).isoformat()
        with self._kg._write_lock, self._connect() as conn:  # noqa: SLF001
            cursor = conn.execute(
                "UPDATE active_learning_queue SET status=?, resolver=?, "
                "resolution_note=?, resolved_at_utc=? WHERE queue_id=?",
                (status.value, resolver, resolution_note, now_utc, queue_id),
            )
            return cursor.rowcount > 0

    # ── Queries ────────────────────────────────────────────────────────────

    def pending(self, *, limit: int = 100, country_iso2: str | None = None) -> list[QueueEntry]:
        sql = (
            "SELECT * FROM active_learning_queue WHERE status='pending' "
        )
        params: list[Any] = []
        if country_iso2:
            sql += "AND country_iso2 = ? "
            params.append(country_iso2)
        sql += "ORDER BY created_at_utc DESC LIMIT ?"
        params.append(int(limit))
        with self._connect() as conn:
            rows = conn.execute(sql, params).fetchall()
        return [self._row_to_entry(r) for r in rows]

    def pending_count(self) -> int:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT COUNT(*) FROM active_learning_queue WHERE status='pending'"
            ).fetchone()
        return int(row[0])

    def get(self, queue_id: int) -> QueueEntry | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM active_learning_queue WHERE queue_id=?",
                (queue_id,),
            ).fetchone()
        return self._row_to_entry(row) if row else None

    # ── Lessons-learned writeback (S4.3 reads this) ──────────────────────

    def record_lesson(
        self,
        *,
        country_iso2: str | None,
        category: str | None,
        kind: str,
        queue_id: int | None = None,
        run_ref: str | None = None,
        note: str | None = None,
    ) -> int:
        """Append a lesson row. `kind` is a short tag (e.g.
        'factor_corrected', 'registry_added', 'override_applied') that
        the discovery agent reads on subsequent runs."""
        now_utc = datetime.now(timezone.utc).isoformat()
        with self._kg._write_lock, self._connect() as conn:  # noqa: SLF001
            cursor = conn.execute(
                "INSERT INTO lessons_learned_index "
                "(country_iso2, category, kind, queue_id, run_ref, applied_at_utc, note) "
                "VALUES (?, ?, ?, ?, ?, ?, ?)",
                (country_iso2, category, kind, queue_id, run_ref, now_utc, note),
            )
            return int(cursor.lastrowid)

    def lessons_for_country(
        self, country_iso2: str, *, limit: int = 100,
    ) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM lessons_learned_index WHERE country_iso2=? "
                "ORDER BY applied_at_utc DESC LIMIT ?",
                (country_iso2, int(limit)),
            ).fetchall()
        return [dict(r) for r in rows]

    # ── Helpers ────────────────────────────────────────────────────────────

    def _row_to_entry(self, row: sqlite3.Row) -> QueueEntry:
        try:
            payload = json.loads(row["payload_json"])
        except (TypeError, ValueError, json.JSONDecodeError):
            payload = {}
        return QueueEntry(
            queue_id=int(row["queue_id"]),
            canonical_name=row["canonical_name"],
            h3_r10_cell=row["h3_r10_cell"],
            category=row["category"],
            country_iso2=row["country_iso2"],
            reason=row["reason"],
            payload=payload,
            status=row["status"],
            created_at_utc=row["created_at_utc"],
            resolved_at_utc=row["resolved_at_utc"],
            resolver=row["resolver"],
            resolution_note=row["resolution_note"],
        )

    def reset(self) -> None:
        """Test helper — drop both tables + re-apply migrations.

        Also clears the v3 row from `_kg_schema_version` so the
        migrator actually re-runs the create scripts (it would
        otherwise skip a "already applied" v3).
        """
        with self._kg._write_lock, self._connect() as conn:  # noqa: SLF001
            conn.execute("DROP TABLE IF EXISTS active_learning_queue")
            conn.execute("DROP TABLE IF EXISTS lessons_learned_index")
            conn.execute("DELETE FROM _kg_schema_version WHERE version=3")
        self._apply_migrations()


# ── Singleton ──────────────────────────────────────────────────────────────


_singleton: ActiveLearningQueue | None = None
_singleton_lock = threading.Lock()


def get_active_learning_queue() -> ActiveLearningQueue:
    global _singleton
    if _singleton is None:
        with _singleton_lock:
            if _singleton is None:
                _singleton = ActiveLearningQueue()
    return _singleton


def reset_active_learning_queue_singleton() -> None:
    global _singleton
    with _singleton_lock:
        _singleton = None
