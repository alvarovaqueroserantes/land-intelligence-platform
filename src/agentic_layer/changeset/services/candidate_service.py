"""Caller-owned-commit write-service over a candidate registry JSON file.

The registry is the same ``{"candidates": [...]}`` document the
:class:`ApprovalGate` consumes. A ``candidate_update`` / ``candidate_reject``
change-op writes the SAME schema the gate reads (``approval_state`` /
``promote_to_optimizer``) so cockpit edits and manifest replay converge on one
source of truth.

The service loads the file once, mutates the in-memory list, and lets the caller
(the change-set engine) own the single atomic write (``tmp + os.replace``).
Rollback restores the byte-snapshot captured before any mutation.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

# Candidate id keys, in resolution order (mirrors ApprovalGate._candidate_id).
_ID_KEYS = ("candidate_id", "source_id", "id")


def candidate_id(candidate: dict[str, Any]) -> str:
    for key in _ID_KEYS:
        value = str(candidate.get(key, "")).strip()
        if value:
            return value
    return ""


class CandidateWriteService:
    """In-memory candidate-registry mutation with caller-owned commit."""

    def __init__(self, registry_path: str | Path) -> None:
        self._path = Path(registry_path)
        self._doc: dict[str, Any] = {}
        self._candidates: list[dict[str, Any]] = []
        self._loaded = False

    # ── load ──────────────────────────────────────────────────────────────
    def _ensure_loaded(self) -> None:
        if self._loaded:
            return
        if not self._path.exists():
            raise FileNotFoundError(f"Candidate registry not found at {self._path}")
        doc = json.loads(self._path.read_text(encoding="utf-8"))
        if not isinstance(doc, dict) or not isinstance(doc.get("candidates"), list):
            raise ValueError(f"Registry at {self._path} has no `candidates` list.")
        self._doc = doc
        self._candidates = doc["candidates"]
        self._loaded = True

    def get(self, cid: str) -> dict[str, Any] | None:
        self._ensure_loaded()
        for c in self._candidates:
            if isinstance(c, dict) and candidate_id(c) == cid:
                return c
        return None

    # ── writes (no persist) ───────────────────────────────────────────────
    def update_candidate(self, cid: str, patch: dict[str, Any]) -> dict[str, Any]:
        self._ensure_loaded()
        target = self.get(cid)
        if target is None:
            raise KeyError(f"Candidate {cid!r} not found in {self._path.name}")
        target.update(patch)
        return target

    def reject_candidate(self, cid: str, *, reason: str | None = None) -> dict[str, Any]:
        patch: dict[str, Any] = {"approval_state": "rejected", "promote_to_optimizer": False}
        if reason:
            patch["rejection_reason"] = reason
        return self.update_candidate(cid, patch)

    # ── snapshot / restore ────────────────────────────────────────────────
    def snapshot_bytes(self) -> str | None:
        """Raw file contents before any mutation (``None`` when the file is absent)."""
        if not self._path.exists():
            return None
        return self._path.read_text(encoding="utf-8")

    def restore_bytes(self, blob: str | None) -> None:
        if blob is None:
            self._path.unlink(missing_ok=True)
            return
        self._atomic_write(blob)

    # ── commit ────────────────────────────────────────────────────────────
    def flush(self) -> None:
        self._ensure_loaded()
        self._atomic_write(json.dumps(self._doc, indent=2, ensure_ascii=False, default=str))

    def _atomic_write(self, blob: str) -> None:
        self._path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self._path.with_suffix(self._path.suffix + ".tmp")
        tmp.write_text(blob, encoding="utf-8")
        os.replace(tmp, self._path)


__all__ = ["CandidateWriteService", "candidate_id"]
