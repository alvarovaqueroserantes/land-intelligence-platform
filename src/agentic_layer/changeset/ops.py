"""Change-set value objects — the neutral, backend-agnostic mutation contract.

A :class:`ChangeSet` is an ordered list of :class:`ChangeOp` (create / update /
delete of one KG entity, KG edge, candidate, or portfolio artifact). The
:class:`ChangeSetEngine` turns a change-set into a **dry-run** (preview + diff,
zero side-effects) or an atomic **apply** (single unit of work + snapshot undo
point + audit record).

Everything here is a frozen dataclass so a change-set is a hashable, immutable
description of intended mutations that can be logged, diffed, and replayed. No
side-effects live in this module.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

# The verbs and entity kinds a change-op may target. These are a closed set so a
# backend can be resolved deterministically from a change-set (v1 rejects a
# change-set that spans more than one backend — see ``backends.resolver``).
ChangeVerb = Literal["create", "update", "delete"]
ChangeEntity = Literal["kg_entity", "kg_edge", "candidate", "portfolio_artifact"]

_VALID_VERBS: frozenset[str] = frozenset({"create", "update", "delete"})
_VALID_ENTITIES: frozenset[str] = frozenset(
    {"kg_entity", "kg_edge", "candidate", "portfolio_artifact"}
)


@dataclass(frozen=True)
class ChangeOp:
    """One intended mutation.

    - ``verb``      — create / update / delete.
    - ``entity``    — the kind of thing being changed.
    - ``args``      — the field payload (a new entity's fields, or the patch for
      an update). Ignored for a bare delete beyond ``target_id``.
    - ``target_id`` — the stable id of the thing being changed (``entity_id`` for
      a KG entity/edge, ``candidate_id`` for a candidate). ``None`` for a create
      whose id is derived from ``args``.
    - ``summary``   — a one-line human description rendered in the diff card.
    """

    verb: ChangeVerb
    entity: ChangeEntity
    args: dict[str, Any] = field(default_factory=dict)
    target_id: str | None = None
    summary: str = ""

    def __post_init__(self) -> None:
        if self.verb not in _VALID_VERBS:
            raise ValueError(f"ChangeOp.verb must be one of {sorted(_VALID_VERBS)}; got {self.verb!r}")
        if self.entity not in _VALID_ENTITIES:
            raise ValueError(
                f"ChangeOp.entity must be one of {sorted(_VALID_ENTITIES)}; got {self.entity!r}"
            )
        if self.verb in {"update", "delete"} and not self.target_id:
            raise ValueError(f"ChangeOp {self.verb} on {self.entity} requires a target_id.")

    def to_dict(self) -> dict[str, Any]:
        return {
            "verb": self.verb,
            "entity": self.entity,
            "args": dict(self.args),
            "target_id": self.target_id,
            "summary": self.summary,
        }

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> ChangeOp:
        return cls(
            verb=str(raw.get("verb", "")),  # type: ignore[arg-type]
            entity=str(raw.get("entity", "")),  # type: ignore[arg-type]
            args=dict(raw.get("args") or {}),
            target_id=(str(raw["target_id"]) if raw.get("target_id") else None),
            summary=str(raw.get("summary") or ""),
        )


@dataclass(frozen=True)
class ChangeSet:
    """An ordered, immutable batch of change-ops applied as a single unit."""

    ops: tuple[ChangeOp, ...]
    run_ref: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.ops, tuple):
            object.__setattr__(self, "ops", tuple(self.ops))

    def __len__(self) -> int:
        return len(self.ops)

    def to_dict(self) -> dict[str, Any]:
        return {"ops": [op.to_dict() for op in self.ops], "run_ref": self.run_ref}

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> ChangeSet:
        ops = tuple(ChangeOp.from_dict(o) for o in (raw.get("ops") or []) if isinstance(o, dict))
        run_ref = str(raw["run_ref"]) if raw.get("run_ref") else None
        return cls(ops=ops, run_ref=run_ref)


@dataclass(frozen=True)
class DiffRow:
    """Per-op before/after preview.

    ``before`` / ``after`` are field maps (the serialized entity/candidate) — one
    is ``None`` for a create (no before) or a delete (no after). ``valuation`` is
    the **server-computed** deterministic valuation delta (never LLM-derived):
    ``{gdvBefore, gdvAfter, investmentScoreBefore, investmentScoreAfter}``.
    """

    index: int
    verb: ChangeVerb
    entity: ChangeEntity
    target_id: str | None
    summary: str
    before: dict[str, Any] | None
    after: dict[str, Any] | None
    changed_fields: tuple[str, ...] = ()
    valuation: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "index": self.index,
            "verb": self.verb,
            "entity": self.entity,
            "targetId": self.target_id,
            "summary": self.summary,
            "before": self.before,
            "after": self.after,
            "changedFields": list(self.changed_fields),
            "valuation": self.valuation,
        }


@dataclass(frozen=True)
class DiffResult:
    """The full before/after preview for a change-set (one :class:`DiffRow` per op)."""

    rows: tuple[DiffRow, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {"rows": [row.to_dict() for row in self.rows]}


@dataclass(frozen=True)
class DryRunResult:
    """Outcome of :meth:`ChangeSetEngine.dry_run` — a preview with zero side-effects.

    ``failed_index`` is the 0-based index of the first op that could not be
    staged (``None`` when the whole set staged cleanly). The underlying store is
    always rolled back, so a dry-run never persists anything.
    """

    ok: bool
    failed_index: int | None = None
    error: str | None = None
    diff: DiffResult | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "failedIndex": self.failed_index,
            "error": self.error,
            "diff": self.diff.to_dict() if self.diff is not None else None,
        }


@dataclass(frozen=True)
class ApplyResult:
    """Outcome of :meth:`ChangeSetEngine.apply` — the committed unit of work.

    On success ``snapshot_id`` names the undo point and ``audit_id`` the audit
    record. On failure nothing is persisted (``applied_count == 0``) and no
    snapshot/audit rows leak.
    """

    ok: bool
    applied_count: int = 0
    snapshot_id: str | None = None
    audit_id: str | None = None
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "appliedCount": self.applied_count,
            "snapshotId": self.snapshot_id,
            "auditId": self.audit_id,
            "error": self.error,
        }


__all__ = [
    "ChangeVerb",
    "ChangeEntity",
    "ChangeOp",
    "ChangeSet",
    "DiffRow",
    "DiffResult",
    "DryRunResult",
    "ApplyResult",
]
