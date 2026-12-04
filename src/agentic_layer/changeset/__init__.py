"""Generic change-set safe-mutation engine (Phase 3 — dark launch).

A neutral propose → dry-run → apply pipeline for mutating platform state (KG
entities/edges, discovered candidates, portfolio artifacts) as an **atomic,
audited, undoable** unit of work. Ships behind BOTH ``REOS_AGENT_ACTIONS_ENABLED``
and ``REOS_CHANGESET_ENGINE`` (default OFF) — inert until an operator enables it.

Public surface::

    from src.agentic_layer.changeset import (
        ChangeOp, ChangeSet, ChangeSetEngine,
        DryRunResult, ApplyResult, DiffResult,
    )

Invariant preserved: **no AI calculates money** — the per-row valuation delta in
a diff is produced by the deterministic ``LandValuationSpecialist``, never an LLM.
"""
from __future__ import annotations

from src.agentic_layer.changeset.engine import ChangeSetEngine
from src.agentic_layer.changeset.flags import changeset_engine_enabled, max_changes
from src.agentic_layer.changeset.ops import (
    ApplyResult,
    ChangeEntity,
    ChangeOp,
    ChangeSet,
    ChangeVerb,
    DiffResult,
    DiffRow,
    DryRunResult,
)
from src.agentic_layer.changeset.snapshot import SnapshotService

__all__ = [
    "ChangeSetEngine",
    "ChangeOp",
    "ChangeSet",
    "ChangeVerb",
    "ChangeEntity",
    "DiffRow",
    "DiffResult",
    "DryRunResult",
    "ApplyResult",
    "SnapshotService",
    "changeset_engine_enabled",
    "max_changes",
]
