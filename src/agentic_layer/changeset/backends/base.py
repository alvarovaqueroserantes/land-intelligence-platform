"""Mutation-backend contract + shared helpers.

A :class:`MutationBackend` is the per-store adapter the :class:`ChangeSetEngine`
drives. Two flavours:

- **native-transactional** (``native_tx=True``) — Neo4j / Postgres. ``capture``
  opens a real DB transaction; ``stage_and_apply`` writes inside it; ``commit`` /
  ``rollback`` are the DB's own. A row exists ⇔ the tx committed.
- **snapshot-rollback** (``native_tx=False``) — JSON KG store / candidate
  registry. ``capture`` deep-copies (or byte-snapshots) only the touched rows;
  ``stage_and_apply`` mutates in-memory; ``commit`` is a single atomic flush;
  ``rollback`` restores the captured snapshot.

The engine's contract is identical for both: capture → stage_and_apply → diff →
(commit | rollback). The snapshot returned by ``capture`` is a plain, JSON-able
object so the :class:`SnapshotService` can persist it as an undo point.
"""
from __future__ import annotations

from typing import Any, Protocol, runtime_checkable

from src.agentic_layer.changeset.ops import ChangeOp, DiffRow


class BackendError(RuntimeError):
    """A backend-level failure (resolution, connection, commit)."""


class MultiBackendError(BackendError):
    """A change-set targets more than one backend (rejected in v1)."""


class OpApplyError(BackendError):
    """One op could not be staged. Carries the 0-based op index."""

    def __init__(self, index: int, message: str) -> None:
        super().__init__(message)
        self.index = index
        self.message = message


@runtime_checkable
class MutationBackend(Protocol):
    """The typed contract every store adapter implements."""

    kind: str
    native_tx: bool

    def capture(self, ops: list[ChangeOp]) -> dict[str, Any]:
        """Snapshot only the rows the ops touch (the rollback/undo bundle).

        For a native-tx backend this also opens the transaction the subsequent
        ``stage_and_apply`` writes into."""
        ...

    def stage_and_apply(self, ops: list[ChangeOp], *, run_ref: str | None) -> int:
        """Apply every op (in-memory / in-tx, never committed here). Returns the
        applied count. Raises :class:`OpApplyError` on the first failing op."""
        ...

    def diff(self, ops: list[ChangeOp]) -> list[DiffRow]:
        """Per-op before/after field maps (before from the capture, after from the
        just-applied state). Valuation deltas are attached by the engine."""
        ...

    def rollback(self, snapshot: dict[str, Any]) -> None:
        """Undo — restore the captured snapshot (in-memory) or roll back the tx."""
        ...

    def commit(self) -> None:
        """Persist — a single atomic flush (non-tx) or a DB commit (native-tx)."""
        ...


# ---------------------------------------------------------------------------
# Shared diff-row construction
# ---------------------------------------------------------------------------


def changed_fields(before: dict[str, Any] | None, after: dict[str, Any] | None) -> tuple[str, ...]:
    """Field keys whose value differs between before and after images."""
    if before is None:
        return tuple(sorted((after or {}).keys()))
    if after is None:
        return tuple(sorted(before.keys()))
    keys = set(before) | set(after)
    return tuple(sorted(k for k in keys if before.get(k) != after.get(k)))


def build_diff_rows(
    ops: list[ChangeOp],
    before_by_index: dict[int, dict[str, Any] | None],
    after_by_index: dict[int, dict[str, Any] | None],
) -> list[DiffRow]:
    """Assemble :class:`DiffRow` objects (no valuation — the engine attaches it)."""
    rows: list[DiffRow] = []
    for i, op in enumerate(ops):
        before = before_by_index.get(i)
        after = after_by_index.get(i)
        rows.append(
            DiffRow(
                index=i,
                verb=op.verb,
                entity=op.entity,
                target_id=op.target_id,
                summary=op.summary,
                before=before,
                after=after,
                changed_fields=changed_fields(before, after),
            )
        )
    return rows


__all__ = [
    "BackendError",
    "MultiBackendError",
    "OpApplyError",
    "MutationBackend",
    "changed_fields",
    "build_diff_rows",
]
