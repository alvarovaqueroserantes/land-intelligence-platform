"""Service layer for the change-set engine (`/api/v1/assistant/changeset/*`).

Thin wrappers over ``agentic_layer.changeset`` exposing dry-run → apply → undo.
Every mutating path is gated behind BOTH the existing agent-actions kill switch
(``REOS_AGENT_ACTIONS_ENABLED``) and the dedicated ``REOS_CHANGESET_ENGINE`` flag
(default OFF), so the whole surface is inert until an operator turns both on.

Invariant: the diff's per-row valuation delta is computed server-side by the
deterministic ``LandValuationSpecialist`` (never an LLM); the cockpit only renders
it.
"""
from __future__ import annotations

import os
from typing import Any

from src.agentic_layer.assistant.actions.guardrails import actions_enabled
from src.agentic_layer.changeset import ChangeSet, ChangeSetEngine
from src.agentic_layer.changeset.flags import changeset_engine_enabled


def engine_enabled() -> bool:
    """Both switches must be on before any change-set path runs."""
    return actions_enabled() and changeset_engine_enabled()


def _disabled_payload() -> dict[str, Any]:
    return {
        "ok": False,
        "enabled": False,
        "error": (
            "Change-set engine is disabled. Enable it with "
            "REOS_AGENT_ACTIONS_ENABLED=1 and REOS_CHANGESET_ENGINE=1."
        ),
    }


def _resolve_registry_path(payload: dict[str, Any]) -> str | None:
    explicit = str(payload.get("registryPath") or payload.get("registry_path") or "").strip()
    if explicit:
        return explicit
    env = os.getenv("REOS_MAPS_CANDIDATE_REGISTRY", "").strip()
    return env or None


def _build_engine(payload: dict[str, Any]) -> ChangeSetEngine:
    return ChangeSetEngine(registry_path=_resolve_registry_path(payload))


def _build_changeset(payload: dict[str, Any]) -> ChangeSet:
    return ChangeSet.from_dict(
        {"ops": payload.get("ops") or [], "run_ref": payload.get("runRef") or payload.get("run_ref")}
    )


def dry_run(payload: dict[str, Any]) -> dict[str, Any]:
    """Side-effect-free preview + diff (with server-side valuation deltas)."""
    if not engine_enabled():
        return _disabled_payload()
    try:
        result = _build_engine(payload).dry_run(_build_changeset(payload))
    except Exception as exc:  # noqa: BLE001
        return {"ok": False, "enabled": True, "error": str(exc)}
    out = result.to_dict()
    out["enabled"] = True
    return out


def apply(payload: dict[str, Any], *, user: str | None, conversation_id: str | None) -> dict[str, Any]:
    """Commit the change-set as one atomic, audited, undoable unit of work."""
    if not engine_enabled():
        return _disabled_payload()
    try:
        result = _build_engine(payload).apply(
            _build_changeset(payload), user=user, conversation_id=conversation_id
        )
    except Exception as exc:  # noqa: BLE001
        return {"ok": False, "enabled": True, "error": str(exc)}
    out = result.to_dict()
    out["enabled"] = True
    return out


def undo(payload: dict[str, Any], *, user: str | None) -> dict[str, Any]:
    """Operator-only restore of a prior apply's snapshot."""
    if not engine_enabled():
        return _disabled_payload()
    snapshot_id = str(payload.get("snapshotId") or payload.get("snapshot_id") or "").strip()
    if not snapshot_id:
        return {"ok": False, "enabled": True, "error": "snapshotId is required."}
    try:
        result = ChangeSetEngine(registry_path=_resolve_registry_path(payload)).undo(
            snapshot_id, user=user
        )
    except Exception as exc:  # noqa: BLE001
        return {"ok": False, "enabled": True, "error": str(exc)}
    result["enabled"] = True
    return result


__all__ = ["dry_run", "apply", "undo", "engine_enabled"]
