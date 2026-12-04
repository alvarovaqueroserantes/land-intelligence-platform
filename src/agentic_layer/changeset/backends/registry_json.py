"""Candidate/portfolio registry mutation backend (byte-snapshot rollback).

Operates on ONE JSON file (the candidate registry, or a portfolio artifact).
``native_tx=False``: capture takes a byte-snapshot of the file, ops mutate an
in-memory copy, commit writes once via ``os.replace``, and rollback restores the
captured bytes. Candidate ops write the SAME ``approval_state`` /
``promote_to_optimizer`` schema the :class:`ApprovalGate` consumes.
"""
from __future__ import annotations

import copy
import json
import os
from pathlib import Path
from typing import Any

from src.agentic_layer.changeset.backends.base import OpApplyError, build_diff_rows
from src.agentic_layer.changeset.ops import ChangeOp, DiffRow
from src.agentic_layer.changeset.services.candidate_service import CandidateWriteService


class RegistryJsonMutationBackend:
    kind = "registry_json"
    native_tx = False

    def __init__(self, registry_path: str | Path | None = None) -> None:
        self._path: Path | None = Path(registry_path) if registry_path else None
        self._svc: CandidateWriteService | None = None
        self._snapshot_blob: str | None = None
        self._before: dict[int, dict[str, Any] | None] = {}
        self._targets: dict[int, str] = {}
        self._portfolio_content: dict[Path, Any] = {}

    # ── path resolution ─────────────────────────────────────────────────────
    def _resolve_path(self, ops: list[ChangeOp]) -> Path:
        if self._path is not None:
            return self._path
        for op in ops:
            raw = str((op.args or {}).get("path") or "").strip()
            if raw:
                self._path = Path(raw)
                return self._path
        raise OpApplyError(-1, "registry backend needs a registry_path (none supplied)")

    def _candidate_svc(self) -> CandidateWriteService:
        if self._svc is None:
            assert self._path is not None
            self._svc = CandidateWriteService(self._path)
        return self._svc

    # ── MutationBackend surface ─────────────────────────────────────────────
    def capture(self, ops: list[ChangeOp]) -> dict[str, Any]:
        path = self._resolve_path(ops)
        self._snapshot_blob = path.read_text(encoding="utf-8") if path.exists() else None
        self._targets = {}
        self._before = {}
        for i, op in enumerate(ops):
            if op.entity == "candidate":
                cid = op.target_id or ""
                self._targets[i] = cid
                current = self._candidate_svc().get(cid)
                self._before[i] = copy.deepcopy(current) if current is not None else None
            elif op.entity == "portfolio_artifact":
                self._before[i] = (
                    json.loads(self._snapshot_blob) if self._snapshot_blob is not None else None
                )
        return {"kind": self.kind, "path": str(path), "blob": self._snapshot_blob}

    def stage_and_apply(self, ops: list[ChangeOp], *, run_ref: str | None) -> int:
        applied = 0
        for i, op in enumerate(ops):
            try:
                self._apply_one(op, run_ref=run_ref)
            except OpApplyError as exc:
                raise OpApplyError(i, exc.message) from exc
            except Exception as exc:  # noqa: BLE001
                raise OpApplyError(i, str(exc)) from exc
            applied += 1
        return applied

    def _apply_one(self, op: ChangeOp, *, run_ref: str | None) -> None:
        if op.entity == "candidate":
            svc = self._candidate_svc()
            cid = op.target_id or ""
            if op.verb == "delete":
                svc.reject_candidate(cid, reason=str((op.args or {}).get("reason") or "changeset delete"))
            elif op.verb == "update":
                args = dict(op.args or {})
                if str(args.get("approval_state") or "").lower() == "rejected":
                    svc.reject_candidate(cid, reason=str(args.get("reason") or args.get("rejection_reason") or ""))
                else:
                    svc.update_candidate(cid, args)
            else:  # create
                raise OpApplyError(-1, "candidate create is not supported (discovery owns creation)")
        elif op.entity == "portfolio_artifact":
            assert self._path is not None
            self._portfolio_content[self._path] = dict(op.args or {}).get("content", op.args)
        else:  # pragma: no cover — resolver keeps non-registry ops out
            raise OpApplyError(-1, f"registry backend cannot apply entity {op.entity!r}")

    def diff(self, ops: list[ChangeOp]) -> list[DiffRow]:
        after: dict[int, dict[str, Any] | None] = {}
        for i, op in enumerate(ops):
            if op.entity == "candidate":
                current = self._candidate_svc().get(self._targets.get(i, ""))
                after[i] = copy.deepcopy(current) if current is not None else None
            elif op.entity == "portfolio_artifact" and self._path is not None:
                after[i] = self._portfolio_content.get(self._path)
        return build_diff_rows(ops, self._before, after)

    def rollback(self, snapshot: dict[str, Any]) -> None:
        path = Path(snapshot.get("path") or (self._path or ""))
        blob = snapshot.get("blob")
        # Drop in-memory state so a fresh load reflects disk on any re-read.
        self._svc = None
        self._portfolio_content = {}
        if not path.name:
            return
        if blob is None:
            path.unlink(missing_ok=True)
        else:
            self._atomic_write(path, blob)

    def commit(self) -> None:
        if self._svc is not None:
            self._svc.flush()
        for path, content in self._portfolio_content.items():
            self._atomic_write(path, json.dumps(content, indent=2, ensure_ascii=False, default=str))

    def stage_audit(self, record: dict[str, Any]) -> None:  # non-tx: audit is JSONL-only
        return None

    @staticmethod
    def _atomic_write(path: Path, blob: str) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(path.suffix + ".tmp")
        tmp.write_text(blob, encoding="utf-8")
        os.replace(tmp, path)


__all__ = ["RegistryJsonMutationBackend"]
