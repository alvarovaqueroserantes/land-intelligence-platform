"""Feature flags + budget knobs for the change-set engine.

The engine is a **dark launch**: it ships wired but inert. Every mutating path is
gated behind BOTH the existing agent-actions kill switch
(``REOS_AGENT_ACTIONS_ENABLED``, read via ``assistant.actions.guardrails``) and a
dedicated ``REOS_CHANGESET_ENGINE`` flag (default OFF). Until an operator sets
both, the engine refuses to apply — zero behaviour change.
"""
from __future__ import annotations

import os

_DEFAULT_MAX_CHANGES = 25


def changeset_engine_enabled() -> bool:
    """The dedicated change-set kill switch. Default ON in the cockpit build
    (deterministic, snapshot-undoable, audited); this is *in addition* to
    ``REOS_AGENT_ACTIONS_ENABLED`` — both must be on for an apply to run."""
    from src.runtime.backbone_flags import backbone_flag_enabled

    return backbone_flag_enabled("REOS_CHANGESET_ENGINE")


def max_changes() -> int:
    """Hard cap on the number of ops a single change-set may carry.

    Mirrors the spirit of ``guardrails.budget_remaining`` — a small, explicit
    ceiling so a runaway tool loop can't stage an unbounded batch."""
    raw = os.getenv("REOS_CHANGESET_MAX_CHANGES", "").strip()
    if not raw:
        return _DEFAULT_MAX_CHANGES
    try:
        return max(1, int(raw))
    except ValueError:
        return _DEFAULT_MAX_CHANGES


__all__ = ["changeset_engine_enabled", "max_changes"]
