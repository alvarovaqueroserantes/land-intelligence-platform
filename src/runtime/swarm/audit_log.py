"""Swarm audit log (M10 Tier-1) — append-only event journal.

A lightweight, feature-flagged JSONL audit trail for swarm lifecycle events.
Every record carries an ``event`` type, an ISO-8601 ``at`` timestamp, and
arbitrary caller-supplied fields.

Off by default (``REOS_AUDIT_LOG_ENABLED=0``) — the log is a safety feature,
not a hot path, and must not add I/O to every run unless an operator opts in.

Usage::

    from src.runtime.swarm.audit_log import record_audit_event, read_audit_log

    record_audit_event("run.start", run_id="r-20260625-001", mode="live")
    records = read_audit_log(event_type="run.start", limit=10)
"""

from __future__ import annotations

import json
import os
from datetime import UTC, datetime
from pathlib import Path
from typing import Any


def _audit_path() -> Path | None:
    """Return the audit log file path, or None when the feature is disabled."""
    if os.getenv("REOS_AUDIT_LOG_ENABLED", "1").strip() not in {"1", "true", "yes", "on"}:
        return None
    # Same runtime dir as the swarm budget / telemetry.
    base = os.getenv(
        "REOS_SWARM_RUNTIME_DIR",
        str(Path(__file__).resolve().parents[3] / "data" / "runtime" / "swarm"),
    )
    return Path(base) / "audit.jsonl"


def record_audit_event(event_type: str, **fields: Any) -> None:
    """Append a structured audit event to the JSONL log. Never raises.

    Args:
        event_type: One of the canonical event types (``run.start``,
                    ``run.stop``, ``run.cycle_start``, ``run.cycle_end``,
                    ``run.budget_exceeded``, ``swarm.trigger``,
                    ``conversation.create``, ``conversation.delete``).
        **fields: Arbitrary key-value payload stored alongside the event.
    """
    path = _audit_path()
    if path is None:
        return
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        record: dict[str, Any] = {
            "event": event_type,
            "at": datetime.now(UTC).isoformat(),
            **fields,
        }
        with path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record, default=str) + "\n")
    except Exception:  # noqa: BLE001 — audit must never break a run
        pass


def read_audit_log(
    *,
    event_type: str | None = None,
    since: str | None = None,
    limit: int = 100,
) -> list[dict[str, Any]]:
    """Read audit records from the JSONL log, newest-first.

    Args:
        event_type: Optional filter — only return records matching this type.
        since: Optional ISO-8601 timestamp — only return records at or after
               this time.
        limit: Maximum number of records to return (default 100).

    Returns:
        A list of audit record dicts, newest-first. Empty list when the feature
        is disabled or the log file is missing/corrupt.
    """
    path = _audit_path()
    if path is None or not path.exists():
        return []
    records: list[dict[str, Any]] = []
    try:
        with path.open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if event_type is not None and rec.get("event") != event_type:
                    continue
                if since is not None and rec.get("at", "") < since:
                    continue
                records.append(rec)
    except Exception:  # noqa: BLE001 — read path must not raise
        return []
    # Newest first.
    records.sort(key=lambda r: r.get("at", ""), reverse=True)
    return records[:limit]
