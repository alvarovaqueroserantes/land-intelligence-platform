"""Audit records for applied / undone change-sets.

There is ONE audit stream: the append-only JSONL that
``assistant.actions.guardrails`` already owns (``data/runtime/agent_audit.jsonl``).
A change-set apply writes a **superset** record onto it —
``{phase, action, opCount, snapshotId, backend, ops:[…summaries], …}`` — so the
cockpit's existing recent-audit surface shows change-set activity for free.

For a native-tx backend the audit row is ALSO written into the same DB
transaction as the ops (``backend.stage_audit`` → an ``agent_actions`` table) so
a row exists ⇔ the change committed. The JSONL record is the cross-backend
mirror.
"""
from __future__ import annotations

import uuid
from datetime import UTC, datetime
from typing import Any

from src.agentic_layer.assistant.actions.guardrails import record_audit

CHANGESET_ACTION = "apply_change_set"


def build_audit_record(
    changeset: Any,
    *,
    snapshot_id: str | None,
    backend: str,
    user: str | None,
    conversation_id: str | None,
    applied_count: int,
    phase: str = "applied",
) -> dict[str, Any]:
    ops = getattr(changeset, "ops", ())
    return {
        "auditId": str(uuid.uuid4()),
        "phase": phase,
        "action": CHANGESET_ACTION,
        "backend": backend,
        "opCount": applied_count,
        "snapshotId": snapshot_id,
        "conversationId": conversation_id,
        "user": user,
        "runRef": getattr(changeset, "run_ref", None),
        "ops": [
            {"verb": op.verb, "entity": op.entity, "targetId": op.target_id, "summary": op.summary}
            for op in ops
        ],
        "ts": datetime.now(UTC).isoformat(),
    }


def persist_audit_jsonl(record: dict[str, Any]) -> str | None:
    """Append the record to the shared JSONL. Returns the audit id on success,
    ``None`` on failure (the engine treats a failed write as a denial → restore)."""
    ok = record_audit(record)
    return record.get("auditId") if ok else None


__all__ = ["build_audit_record", "persist_audit_jsonl", "CHANGESET_ACTION"]
