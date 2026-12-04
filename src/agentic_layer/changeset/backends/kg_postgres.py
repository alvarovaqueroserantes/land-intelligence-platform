"""Postgres KG mutation backend (native transaction, ``native_tx=True``).

Opens ONE connection with autocommit off in ``capture``; every op — plus the
``agent_actions`` audit row and the ``agent_snapshots`` undo bundle — writes into
that single transaction. ``commit`` / ``rollback`` are the connection's own, so a
row exists ⇔ the tx committed. Opt-in only: reached solely when
``resolve_kg_backend()`` returns ``postgres`` (a DSN is configured). Never
exercised on the offline default. Persists the core ``kg_entities`` columns
(mirroring ``PostgresKGStore``; extended land columns live in JSON/Neo4j).
"""
from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

from src.agentic_layer.changeset.backends._kg_ops import (
    build_created_entity,
    build_updated_entity,
    resolve_entity_id,
)
from src.agentic_layer.changeset.backends.base import BackendError, OpApplyError, build_diff_rows
from src.agentic_layer.changeset.ops import ChangeOp, DiffRow

_AUDIT_DDL = """create table if not exists agent_actions (
    audit_id text primary key,
    phase text not null,
    backend text,
    op_count int,
    snapshot_id text,
    "user" text,
    conversation_id text,
    payload jsonb,
    created_at timestamptz not null default now()
)"""

_UPSERT = """insert into kg_entities
    (tenant_id, entity_id, canonical_name, entity_type, country_iso2,
     asset_class, industry_code, industry_label, latitude, longitude,
     address_line, locality, region, volume_gdv_known, aliases, source_ids,
     first_seen_run_ref, last_seen_run_ref, created_at, updated_at)
  values (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s,
          %s::jsonb, %s::jsonb, %s, %s, now(), now())
  on conflict (tenant_id, entity_id) do update set
    canonical_name    = excluded.canonical_name,
    entity_type       = excluded.entity_type,
    country_iso2      = excluded.country_iso2,
    asset_class       = excluded.asset_class,
    industry_code     = excluded.industry_code,
    industry_label    = excluded.industry_label,
    latitude          = excluded.latitude,
    longitude         = excluded.longitude,
    address_line      = excluded.address_line,
    locality          = excluded.locality,
    region            = excluded.region,
    volume_gdv_known  = excluded.volume_gdv_known,
    last_seen_run_ref = excluded.last_seen_run_ref,
    updated_at        = now()"""


class KGPostgresMutationBackend:
    kind = "kg_postgres"
    native_tx = True

    def __init__(self, store: Any) -> None:
        self._store = store
        self._tenant = getattr(store, "_tenant_id", "default")
        self._conn: Any = None
        self._targets: dict[int, str] = {}
        self._before: dict[int, dict[str, Any] | None] = {}

    def _ensure_conn(self) -> Any:
        if self._conn is not None:
            return self._conn
        if not getattr(self._store, "is_ready", lambda: False)():
            raise BackendError("PostgresKGStore is not ready; cannot open a transaction.")
        conn = self._store._connect()  # noqa: SLF001
        conn.autocommit = False
        self._conn = conn
        return conn

    def _read(self, cur: Any, entity_id: str) -> dict[str, Any] | None:
        cur.execute(
            "select to_jsonb(t) from kg_entities t where tenant_id=%s and entity_id=%s",
            (self._tenant, entity_id),
        )
        row = cur.fetchone()
        return dict(row[0]) if row and row[0] else None

    def capture(self, ops: list[ChangeOp]) -> dict[str, Any]:
        conn = self._ensure_conn()
        self._targets = {i: resolve_entity_id(op) for i, op in enumerate(ops)}
        self._before = {}
        with conn.cursor() as cur:
            for i, entity_id in self._targets.items():
                self._before[i] = self._read(cur, entity_id)
        return {"kind": self.kind, "before": self._before}

    def stage_and_apply(self, ops: list[ChangeOp], *, run_ref: str | None) -> int:
        conn = self._ensure_conn()
        applied = 0
        with conn.cursor() as cur:
            for i, op in enumerate(ops):
                try:
                    self._apply_one(cur, op, run_ref=run_ref)
                except OpApplyError as exc:
                    raise OpApplyError(i, exc.message) from exc
                except Exception as exc:  # noqa: BLE001
                    raise OpApplyError(i, str(exc)) from exc
                applied += 1
        return applied

    def _apply_one(self, cur: Any, op: ChangeOp, *, run_ref: str | None) -> None:
        if op.entity != "kg_entity":
            raise OpApplyError(-1, f"kg_postgres backend cannot apply entity {op.entity!r}")
        if op.verb == "delete":
            entity_id = op.target_id or resolve_entity_id(op)
            cur.execute(
                "delete from kg_edges where tenant_id=%s and (subject_id=%s or object_id=%s)",
                (self._tenant, entity_id, entity_id),
            )
            cur.execute(
                "delete from kg_entities where tenant_id=%s and entity_id=%s",
                (self._tenant, entity_id),
            )
            return
        if op.verb == "create":
            ent = build_created_entity(op.args, run_ref=run_ref)
        else:
            entity_id = op.target_id or resolve_entity_id(op)
            existing = self._store.get_entity(entity_id)
            if existing is None:
                raise OpApplyError(-1, f"kg_entity {entity_id!r} not found for update")
            ent = build_updated_entity(existing, op.args, run_ref=run_ref)
        import json as _json

        cur.execute(
            _UPSERT,
            (
                self._tenant, ent.entity_id, ent.canonical_name, ent.entity_type,
                ent.country_iso2, ent.asset_class, ent.industry_code, ent.industry_label,
                ent.latitude, ent.longitude, ent.address_line, ent.locality, ent.region,
                ent.volume_gdv_known,
                _json.dumps(list(ent.aliases or [])),
                _json.dumps(list(ent.source_ids or [])),
                ent.first_seen_run_ref, ent.last_seen_run_ref,
            ),
        )

    def diff(self, ops: list[ChangeOp]) -> list[DiffRow]:
        conn = self._ensure_conn()
        after: dict[int, dict[str, Any] | None] = {}
        with conn.cursor() as cur:
            for i, entity_id in self._targets.items():
                after[i] = self._read(cur, entity_id)
        return build_diff_rows(ops, self._before, after)

    def stage_audit(self, record: dict[str, Any]) -> None:
        import json as _json

        conn = self._ensure_conn()
        with conn.cursor() as cur:
            cur.execute(_AUDIT_DDL)
            cur.execute(
                'insert into agent_actions '
                '(audit_id, phase, backend, op_count, snapshot_id, "user", '
                'conversation_id, payload, created_at) '
                "values (%s, %s, %s, %s, %s, %s, %s, %s::jsonb, %s)",
                (
                    str(record.get("auditId") or record.get("audit_id") or ""),
                    str(record.get("phase") or "applied"),
                    self.kind,
                    int(record.get("opCount") or 0),
                    str(record.get("snapshotId") or ""),
                    str(record.get("user") or ""),
                    str(record.get("conversationId") or ""),
                    _json.dumps(record, default=str),
                    datetime.now(UTC).isoformat(),
                ),
            )

    def commit(self) -> None:
        if self._conn is not None:
            self._conn.commit()
        self._close()

    def rollback(self, snapshot: dict[str, Any]) -> None:
        if self._conn is not None:
            try:
                self._conn.rollback()
            except Exception:  # noqa: BLE001
                pass
        self._close()

    def _close(self) -> None:
        if self._conn is not None:
            try:
                self._conn.close()
            except Exception:  # noqa: BLE001
                pass
        self._conn = None


__all__ = ["KGPostgresMutationBackend"]
