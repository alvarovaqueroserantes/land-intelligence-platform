"""Snapshot service — scoped undo points for applied change-sets.

A snapshot is a JSON(B) bundle of ONLY the entities/rows a change-set touched,
captured *before* the apply. It is the operator undo point:
:meth:`SnapshotService.restore` rebuilds the pre-apply state.

**Restore is operator-only.** It is NOT registered as an agent tool (see
``changeset.tools``) — an LLM can stage/apply changes but can never roll the
platform back on its own.

Storage: a Postgres ``agent_snapshots`` table when a DSN is configured, else
``data/runtime/agent_snapshots/<id>.json`` (the offline default + tested path).
"""
from __future__ import annotations

import json
import logging
import os
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from src.config.settings import config

logger = logging.getLogger(__name__)


def _snapshot_dir() -> Path:
    override = os.getenv("REOS_AGENT_SNAPSHOT_DIR", "").strip()
    if override:
        return Path(override)
    return config.Paths.BASE_DIR / "data" / "runtime" / "agent_snapshots"


def _postgres_dsn() -> str | None:
    for var in ("REOS_POSTGRES_DSN", "REOS_PGVECTOR_DSN", "DATABASE_URL"):
        value = (os.getenv(var) or "").strip()
        if value:
            return value
    return None


class SnapshotService:
    """Create / get / restore scoped undo bundles."""

    def __init__(self, *, kg_store: Any | None = None) -> None:
        self._kg_store = kg_store  # test-injectable KG store for restore

    # ── create ──────────────────────────────────────────────────────────────
    def create(
        self,
        changeset: Any,
        bundle: dict[str, Any],
        *,
        backend: str,
        user: str | None,
        conversation_id: str | None,
    ) -> str:
        snapshot_id = str(uuid.uuid4())
        record = {
            "snapshotId": snapshot_id,
            "createdAt": datetime.now(UTC).isoformat(),
            "backend": backend,
            "user": user,
            "conversationId": conversation_id,
            "changeSet": changeset.to_dict() if hasattr(changeset, "to_dict") else changeset,
            "bundle": bundle,
            "undone": False,
        }
        dsn = _postgres_dsn()
        if dsn is not None and self._pg_write(dsn, record):
            return snapshot_id
        self._file_write(snapshot_id, record)
        return snapshot_id

    def get(self, snapshot_id: str) -> dict[str, Any] | None:
        path = _snapshot_dir() / f"{snapshot_id}.json"
        if path.exists():
            try:
                return json.loads(path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                return None
        dsn = _postgres_dsn()
        if dsn is not None:
            return self._pg_read(dsn, snapshot_id)
        return None

    def discard(self, snapshot_id: str) -> None:
        """Drop a snapshot (used when an apply fails, so no undo point leaks)."""
        (_snapshot_dir() / f"{snapshot_id}.json").unlink(missing_ok=True)
        dsn = _postgres_dsn()
        if dsn is not None:
            self._pg_delete(dsn, snapshot_id)

    # ── restore (operator-only undo) ─────────────────────────────────────────
    def restore(
        self,
        snapshot_id: str,
        *,
        kg_store: Any | None = None,
        registry_path: str | Path | None = None,
    ) -> dict[str, Any]:
        snap = self.get(snapshot_id)
        if snap is None:
            return {"ok": False, "error": f"snapshot {snapshot_id!r} not found"}
        bundle = snap.get("bundle") or {}
        kind = str(bundle.get("kind") or "")
        try:
            if kind == "kg_json":
                from src.agentic_layer.changeset.backends.kg_json import KGJsonMutationBackend

                store = kg_store or self._kg_store
                if store is None:
                    from src.agentic_layer.services.kg_store import get_default_kg_store

                    store = get_default_kg_store()
                backend = KGJsonMutationBackend(store)
                backend.rollback(bundle)
                backend.commit()
            elif kind == "registry_json":
                from src.agentic_layer.changeset.backends.registry_json import (
                    RegistryJsonMutationBackend,
                )

                backend = RegistryJsonMutationBackend(bundle.get("path") or registry_path)
                backend.rollback(bundle)
            else:
                return {"ok": False, "error": f"undo not supported for backend {kind!r} in v1"}
        except Exception as exc:  # noqa: BLE001
            return {"ok": False, "error": f"restore failed: {exc}"}
        self._mark_undone(snapshot_id, snap)
        return {"ok": True, "snapshotId": snapshot_id, "backend": kind}

    def _mark_undone(self, snapshot_id: str, snap: dict[str, Any]) -> None:
        snap["undone"] = True
        path = _snapshot_dir() / f"{snapshot_id}.json"
        if path.exists():
            try:
                path.write_text(json.dumps(snap, indent=2, default=str), encoding="utf-8")
            except OSError:
                pass

    # ── file backend ─────────────────────────────────────────────────────────
    def _file_write(self, snapshot_id: str, record: dict[str, Any]) -> None:
        directory = _snapshot_dir()
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / f"{snapshot_id}.json"
        tmp = path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(record, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
        os.replace(tmp, path)

    # ── postgres backend (opt-in; only when a DSN is present) ─────────────────
    def _pg_conn(self, dsn: str) -> Any:
        import psycopg  # type: ignore

        return psycopg.connect(dsn)

    def _pg_write(self, dsn: str, record: dict[str, Any]) -> bool:
        try:
            with self._pg_conn(dsn) as conn:
                with conn.cursor() as cur:
                    cur.execute(
                        """create table if not exists agent_snapshots (
                            snapshot_id text primary key,
                            created_at timestamptz not null default now(),
                            backend text,
                            "user" text,
                            conversation_id text,
                            record jsonb not null
                        )"""
                    )
                    cur.execute(
                        'insert into agent_snapshots '
                        '(snapshot_id, backend, "user", conversation_id, record) '
                        "values (%s, %s, %s, %s, %s::jsonb) on conflict (snapshot_id) do nothing",
                        (
                            record["snapshotId"], record["backend"], record.get("user"),
                            record.get("conversationId"), json.dumps(record, default=str),
                        ),
                    )
                conn.commit()
            return True
        except Exception as exc:  # noqa: BLE001 — fall back to the file store
            logger.warning("agent_snapshots write failed (%s); using file store.", exc)
            return False

    def _pg_read(self, dsn: str, snapshot_id: str) -> dict[str, Any] | None:
        try:
            with self._pg_conn(dsn) as conn:
                with conn.cursor() as cur:
                    cur.execute(
                        "select record from agent_snapshots where snapshot_id=%s", (snapshot_id,)
                    )
                    row = cur.fetchone()
            if row and row[0]:
                return dict(row[0]) if not isinstance(row[0], str) else json.loads(row[0])
        except Exception as exc:  # noqa: BLE001
            logger.warning("agent_snapshots read failed (%s).", exc)
        return None

    def _pg_delete(self, dsn: str, snapshot_id: str) -> None:
        try:
            with self._pg_conn(dsn) as conn:
                with conn.cursor() as cur:
                    cur.execute("delete from agent_snapshots where snapshot_id=%s", (snapshot_id,))
                conn.commit()
        except Exception as exc:  # noqa: BLE001
            logger.debug("agent_snapshots delete skipped (%s).", exc)


__all__ = ["SnapshotService"]
