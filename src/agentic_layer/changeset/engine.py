"""ChangeSetEngine — the generic, safe-mutation core.

Two entry points:

- :meth:`dry_run` — side-effect-free preview. Resolve the (single) backend →
  ``capture`` → ``stage_and_apply`` (catching the first failing op) → ``diff``
  (with server-computed valuation deltas) → **always rollback**. The underlying
  store is byte-identical afterwards.
- :meth:`apply` — the committed unit of work. Re-runs the dry-run (aborting if it
  is not clean) → creates the snapshot undo point → ``stage_and_apply`` →
  commits the ops + audit as one unit. On any failure nothing persists and no
  snapshot/audit leaks.

The engine is pure (no feature-flag checks): the API layer gates it behind
``REOS_AGENT_ACTIONS_ENABLED`` + ``REOS_CHANGESET_ENGINE`` (both default OFF).
"""
from __future__ import annotations

import dataclasses
from pathlib import Path
from typing import Any

from src.agentic_layer.changeset.audit import build_audit_record, persist_audit_jsonl
from src.agentic_layer.changeset.backends.base import (
    BackendError,
    MultiBackendError,
    OpApplyError,
)
from src.agentic_layer.changeset.backends.resolver import resolve_backend_for_changeset
from src.agentic_layer.changeset.ops import (
    ApplyResult,
    ChangeSet,
    DiffResult,
    DryRunResult,
)
from src.agentic_layer.changeset.snapshot import SnapshotService
from src.agentic_layer.changeset.valuation import compute_valuation_delta


class ChangeSetEngine:
    def __init__(
        self,
        *,
        kg_store: Any | None = None,
        registry_path: str | Path | None = None,
        snapshots: SnapshotService | None = None,
    ) -> None:
        self._kg_store = kg_store
        self._registry_path = registry_path
        self._snapshots = snapshots or SnapshotService(kg_store=kg_store)

    def _resolve(self, cs: ChangeSet) -> Any:
        return resolve_backend_for_changeset(
            cs, kg_store=self._kg_store, registry_path=self._registry_path
        )

    # ── dry-run ──────────────────────────────────────────────────────────────
    def dry_run(self, cs: ChangeSet) -> DryRunResult:
        if not cs.ops:
            return DryRunResult(ok=False, failed_index=None, error="change-set is empty", diff=None)
        try:
            backend = self._resolve(cs)
        except MultiBackendError as exc:
            return DryRunResult(ok=False, failed_index=None, error=str(exc), diff=None)
        except BackendError as exc:
            return DryRunResult(ok=False, failed_index=None, error=str(exc), diff=None)

        failed_index: int | None = None
        error: str | None = None
        ops = list(cs.ops)
        # capture() snapshots the touched rows (non-tx) or opens the tx (native-tx).
        snapshot = backend.capture(ops)
        try:
            backend.stage_and_apply(ops, run_ref=cs.run_ref)
        except OpApplyError as exc:
            failed_index = exc.index
            error = exc.message
        except Exception as exc:  # noqa: BLE001
            error = str(exc)

        diff: DiffResult | None = None
        try:
            rows = backend.diff(ops)
            diff = DiffResult(rows=tuple(self._with_valuation(row) for row in rows))
        except Exception as exc:  # noqa: BLE001 — diff never blocks the rollback
            error = error or f"diff failed: {exc}"
        # ALWAYS roll back — a dry-run must leave the store byte-identical.
        try:
            backend.rollback(snapshot)
        except Exception:  # noqa: BLE001
            pass
        return DryRunResult(
            ok=(failed_index is None and error is None),
            failed_index=failed_index,
            error=error,
            diff=diff,
        )

    def _with_valuation(self, row: Any) -> Any:
        valuation = compute_valuation_delta(row.entity, row.before, row.after)
        if valuation is None:
            return row
        return dataclasses.replace(row, valuation=valuation)

    # ── apply ────────────────────────────────────────────────────────────────
    def apply(self, cs: ChangeSet, *, user: str | None, conversation_id: str | None) -> ApplyResult:
        dr = self.dry_run(cs)
        if not dr.ok:
            return ApplyResult(ok=False, applied_count=0, error=dr.error or "dry-run failed")

        try:
            backend = self._resolve(cs)
        except BackendError as exc:
            return ApplyResult(ok=False, applied_count=0, error=str(exc))

        ops = list(cs.ops)
        pre = backend.capture(ops)
        snapshot_id = self._snapshots.create(
            cs, pre, backend=backend.kind, user=user, conversation_id=conversation_id
        )

        try:
            applied = backend.stage_and_apply(ops, run_ref=cs.run_ref)
        except OpApplyError as exc:
            backend.rollback(pre)
            self._snapshots.discard(snapshot_id)
            return ApplyResult(ok=False, applied_count=0, error=exc.message)
        except Exception as exc:  # noqa: BLE001
            backend.rollback(pre)
            self._snapshots.discard(snapshot_id)
            return ApplyResult(ok=False, applied_count=0, error=str(exc))

        audit = build_audit_record(
            cs, snapshot_id=snapshot_id, backend=backend.kind,
            user=user, conversation_id=conversation_id, applied_count=applied,
        )

        if backend.native_tx:
            try:
                backend.stage_audit(audit)  # audit row in the SAME tx as the ops
                backend.commit()            # row exists ⇔ committed
            except Exception as exc:  # noqa: BLE001
                backend.rollback(pre)
                self._snapshots.discard(snapshot_id)
                return ApplyResult(ok=False, applied_count=0, error=f"commit failed: {exc}")
            persist_audit_jsonl(audit)      # cross-backend JSONL mirror
        else:
            try:
                backend.commit()            # single atomic flush
            except Exception as exc:  # noqa: BLE001
                backend.rollback(pre)
                self._snapshots.discard(snapshot_id)
                return ApplyResult(ok=False, applied_count=0, error=f"commit failed: {exc}")
            audit_id = persist_audit_jsonl(audit)  # audit only AFTER the atomic flush
            if audit_id is None:
                # A failed audit-write must not leave a committed-but-unaudited
                # change: restore the snapshot and re-flush.
                backend.rollback(pre)
                backend.commit()
                self._snapshots.discard(snapshot_id)
                return ApplyResult(ok=False, applied_count=0, error="audit write failed; changes rolled back")

        return ApplyResult(
            ok=True, applied_count=applied, snapshot_id=snapshot_id, audit_id=audit["auditId"]
        )

    # ── undo (operator-only) ─────────────────────────────────────────────────
    def undo(self, snapshot_id: str, *, user: str | None = None) -> dict[str, Any]:
        result = self._snapshots.restore(
            snapshot_id, kg_store=self._kg_store, registry_path=self._registry_path
        )
        if result.get("ok"):
            audit = {
                "auditId": result.get("snapshotId"),
                "phase": "undone",
                "action": "undo_change_set",
                "snapshotId": snapshot_id,
                "backend": result.get("backend"),
                "user": user,
            }
            persist_audit_jsonl(audit)
        return result


__all__ = ["ChangeSetEngine"]
