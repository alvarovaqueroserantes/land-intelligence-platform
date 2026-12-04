"""JSON KG mutation backend (snapshot-rollback, ``native_tx=False``).

Deep-copies only the touched entities/edges under ``KGStore._lock``, mutates them
in memory, and flushes ONCE at commit. Rollback restores the captured snapshot;
a dry-run always rolls back so the on-disk file is byte-identical afterwards.
"""
from __future__ import annotations

from typing import Any

from src.agentic_layer.changeset.backends._kg_ops import (
    build_created_edge,
    build_created_entity,
    build_updated_entity,
    resolve_entity_id,
)
from src.agentic_layer.changeset.backends.base import OpApplyError, build_diff_rows
from src.agentic_layer.changeset.ops import ChangeOp, DiffRow
from src.agentic_layer.changeset.services.kg_entity_service import ABSENT, KgEntityWriteService
from src.agentic_layer.schemas.knowledge_graph import derive_edge_id
from src.agentic_layer.services.kg_store import KGStore


class KGJsonMutationBackend:
    kind = "kg_json"
    native_tx = False

    def __init__(self, store: KGStore) -> None:
        self._store = store
        self._svc = KgEntityWriteService(store)
        # op_index → ("entity" | "edge", id) resolved during capture.
        self._targets: dict[int, tuple[str, str]] = {}
        self._before: dict[int, dict[str, Any] | None] = {}

    # ── target resolution ──────────────────────────────────────────────────
    def _target_of(self, op: ChangeOp) -> tuple[str, str]:
        if op.entity == "kg_edge":
            if op.target_id:
                return ("edge", op.target_id)
            args = op.args or {}
            edge_id = str(args.get("edge_id") or "").strip() or derive_edge_id(
                subject_id=str(args.get("subject_id") or ""),
                predicate=str(args.get("predicate") or ""),
                object_id=str(args.get("object_id") or ""),
            )
            return ("edge", edge_id)
        return ("entity", resolve_entity_id(op))

    # ── MutationBackend surface ─────────────────────────────────────────────
    def capture(self, ops: list[ChangeOp]) -> dict[str, Any]:
        self._targets = {i: self._target_of(op) for i, op in enumerate(ops)}
        entity_ids = sorted({tid for kind, tid in self._targets.values() if kind == "entity"})
        edge_ids = sorted({tid for kind, tid in self._targets.values() if kind == "edge"})
        entities = self._svc.snapshot_entities(entity_ids)
        edges = self._svc.snapshot_edges(edge_ids)
        # Per-op before image (for the diff).
        self._before = {}
        for i, (kind, tid) in self._targets.items():
            snap = entities if kind == "entity" else edges
            payload = snap.get(tid)
            self._before[i] = None if (payload is None or payload == ABSENT) else payload
        return {"kind": self.kind, "entities": entities, "edges": edges}

    def stage_and_apply(self, ops: list[ChangeOp], *, run_ref: str | None) -> int:
        applied = 0
        for i, op in enumerate(ops):
            try:
                self._apply_one(op, run_ref=run_ref)
            except OpApplyError as exc:
                raise OpApplyError(i, exc.message) from exc
            except Exception as exc:  # noqa: BLE001
                raise OpApplyError(i, str(exc)) from exc
            applied += 1
        return applied

    def _apply_one(self, op: ChangeOp, *, run_ref: str | None) -> None:
        if op.entity == "kg_entity":
            if op.verb == "delete":
                self._svc.delete_entity(op.target_id or resolve_entity_id(op))
            elif op.verb == "create":
                self._svc.put_entity(build_created_entity(op.args, run_ref=run_ref))
            else:  # update
                entity_id = op.target_id or resolve_entity_id(op)
                existing = self._svc.get_entity(entity_id)
                if existing is None:
                    raise OpApplyError(-1, f"kg_entity {entity_id!r} not found for update")
                self._svc.put_entity(build_updated_entity(existing, op.args, run_ref=run_ref))
        elif op.entity == "kg_edge":
            if op.verb == "delete":
                self._svc.delete_edge(op.target_id or "")
            else:  # create / update
                self._svc.upsert_edge(build_created_edge(op.args, run_ref=run_ref), run_ref=run_ref)
        else:  # pragma: no cover — resolver keeps non-KG ops out of this backend
            raise OpApplyError(-1, f"kg_json backend cannot apply entity {op.entity!r}")

    def diff(self, ops: list[ChangeOp]) -> list[DiffRow]:
        after: dict[int, dict[str, Any] | None] = {}
        for i, (kind, tid) in self._targets.items():
            if kind == "entity":
                ent = self._svc.get_entity(tid)
                after[i] = ent.to_serializable() if ent is not None else None
            else:
                edge = self._svc.get_edge(tid)
                after[i] = edge.to_serializable() if edge is not None else None
        return build_diff_rows(ops, self._before, after)

    def rollback(self, snapshot: dict[str, Any]) -> None:
        self._svc.restore_entities(snapshot.get("entities") or {})
        self._svc.restore_edges(snapshot.get("edges") or {})

    def commit(self) -> None:
        self._svc.flush()

    def stage_audit(self, record: dict[str, Any]) -> None:  # non-tx: audit is JSONL-only
        return None


__all__ = ["KGJsonMutationBackend"]
