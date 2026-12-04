"""Guardrails for gated agent actions — kill switch, budget cap, audit log.

Agent *actions* mutate real state or cost money (launch a discovery run, optimize
a portfolio, curate the KG), so they are gated three ways:

1. **Kill switch** — `REOS_AGENT_ACTIONS_ENABLED` (default `0`; off in `main`). When
   off, every action is refused before any side effect.
2. **Per-conversation budget cap** — `REOS_AGENT_ACTIONS_MAX_PER_CONVERSATION`
   (default `5`) executed actions per conversation, counted from the audit log.
3. **Audit log** — every proposal/execution/denial is appended to an append-only
   JSONL (`data/runtime/agent_audit.jsonl`) for review.

All of this is fail-soft: a logging hiccup never blocks (or silently allows) an
action — a failed audit write on an *execute* is treated as a denial.
"""

from __future__ import annotations

import json
import os
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from src.config.logger import get_logger
from src.config.settings import config

logger = get_logger("assistant.actions.guardrails")

_DEFAULT_MAX_PER_CONVERSATION = 5


def actions_enabled() -> bool:
    from src.runtime.backbone_flags import backbone_flag_enabled

    return backbone_flag_enabled("REOS_AGENT_ACTIONS_ENABLED")


def max_actions_per_conversation() -> int:
    raw = os.getenv("REOS_AGENT_ACTIONS_MAX_PER_CONVERSATION", "").strip()
    if not raw:
        return _DEFAULT_MAX_PER_CONVERSATION
    try:
        return max(0, int(raw))
    except ValueError:
        return _DEFAULT_MAX_PER_CONVERSATION


def audit_path() -> Path:
    """Audit JSONL location (env-overridable so tests isolate it)."""
    override = os.getenv("REOS_AGENT_AUDIT_PATH", "").strip()
    if override:
        return Path(override)
    return config.Paths.BASE_DIR / "data" / "runtime" / "agent_audit.jsonl"


def record_audit(event: dict[str, Any]) -> bool:
    """Append one audit record (stamped with UTC ts). Returns success."""
    record = {"ts": datetime.now(UTC).isoformat(), **event}
    try:
        path = audit_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")
        return True
    except Exception as exc:  # noqa: BLE001
        logger.warning("Audit write failed: %s", exc)
        return False


def read_audit(*, conversation_id: str | None = None, limit: int = 200) -> list[dict[str, Any]]:
    """Most-recent audit records (optionally filtered by conversation)."""
    path = audit_path()
    if not path.exists():
        return []
    out: list[dict[str, Any]] = []
    try:
        for line in path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            if conversation_id and rec.get("conversationId") != conversation_id:
                continue
            out.append(rec)
    except Exception as exc:  # noqa: BLE001
        logger.warning("Audit read failed: %s", exc)
        return []
    return out[-limit:]


def executed_count(conversation_id: str | None) -> int:
    """How many actions have already *executed* in this conversation."""
    if not conversation_id:
        return 0
    return sum(1 for r in read_audit(conversation_id=conversation_id) if r.get("phase") == "executed")


def budget_remaining(conversation_id: str | None) -> int:
    return max(0, max_actions_per_conversation() - executed_count(conversation_id))


__all__ = [
    "actions_enabled",
    "max_actions_per_conversation",
    "audit_path",
    "record_audit",
    "read_audit",
    "executed_count",
    "budget_remaining",
]
