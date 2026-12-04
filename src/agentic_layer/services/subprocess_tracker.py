"""SubprocessTracker — Phase 10 (G-16 / TD-003).

Tracks PIDs of running LandIntel subprocesses against their `run_ref` so a
later cancel request can SIGTERM (and SIGKILL after a grace period) the
right process. Persisted on disk at `manifests/subprocess_pid.json` inside
each run directory so cancellation survives FastAPI restarts.

Acceptance criterion (G-16): `POST /api/v1/jobs/{job_id}/cancel` terminates
a running LandIntel sweep within 10 seconds (default `grace_seconds=10.0`).

Reference: docs-vault:docs/08-knowledge/wtb/improvement-plan/2026-05-09_sitescout-improvement-plan.md §8 G-16,
docs-vault:docs/08-knowledge/wtb/improvement-plan/2026-05-09_sitescout-implementation-phases.md §13.
"""
from __future__ import annotations

import json
import logging
import os
import signal
import threading
import time
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Protocol

logger = logging.getLogger(__name__)

DEFAULT_GRACE_SECONDS = 10.0
DEFAULT_KIND = "landintel"


@dataclass(frozen=True)
class TrackedSubprocess:
    """One active subprocess record persisted to disk."""

    run_ref: str
    pid: int
    kind: str
    started_at: str
    spawn_command: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "run_ref": self.run_ref,
            "pid": int(self.pid),
            "kind": self.kind,
            "started_at": self.started_at,
            "spawn_command": self.spawn_command,
        }


@dataclass(frozen=True)
class TerminationResult:
    """Outcome of one termination attempt."""

    run_ref: str
    pid: int | None
    found: bool
    sent_sigterm: bool
    escalated_sigkill: bool
    elapsed_seconds: float
    final_alive: bool
    note: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "run_ref": self.run_ref,
            "pid": self.pid,
            "found": self.found,
            "sent_sigterm": self.sent_sigterm,
            "escalated_sigkill": self.escalated_sigkill,
            "elapsed_seconds": round(self.elapsed_seconds, 3),
            "final_alive": self.final_alive,
            "note": self.note,
        }


class _ProcessSignalProtocol(Protocol):
    """The minimal contract the tracker uses against the OS — enables tests
    to inject deterministic stubs without spawning real processes."""

    def is_alive(self, pid: int) -> bool: ...

    def send_signal(self, pid: int, sig: int) -> None: ...


class _OSProcessSignaller:
    """Real-OS implementation. Uses `os.kill(pid, 0)` for liveness checks
    (POSIX standard) and `os.kill(pid, signum)` to send signals."""

    def is_alive(self, pid: int) -> bool:
        try:
            os.kill(int(pid), 0)
            return True
        except ProcessLookupError:
            return False
        except PermissionError:
            # Process exists but we can't signal it — treat as alive.
            return True
        except Exception as exc:
            logger.warning("is_alive(%s) raised: %s", pid, exc)
            return False

    def send_signal(self, pid: int, sig: int) -> None:
        try:
            os.kill(int(pid), sig)
        except ProcessLookupError:
            logger.info("send_signal(%s, %s): process not found.", pid, sig)
        except Exception as exc:
            logger.warning("send_signal(%s, %s) failed: %s", pid, sig, exc)


# ---------------------------------------------------------------------------
# SubprocessTracker
# ---------------------------------------------------------------------------


class SubprocessTracker:
    """Per-run subprocess registration + termination.

    The tracker writes one JSON file per run at
    `<run_dir>/manifests/subprocess_pid.json`. Multiple subprocesses for the
    same run are stored as a list; a single record is the normal case.
    """

    MANIFEST_FILENAME = "subprocess_pid.json"

    def __init__(
        self,
        *,
        signaller: _ProcessSignalProtocol | None = None,
    ) -> None:
        self._lock = threading.RLock()
        self._signaller: _ProcessSignalProtocol = signaller or _OSProcessSignaller()

    # ------------------------------------------------------------------
    # Path helpers
    # ------------------------------------------------------------------

    @staticmethod
    def manifest_path_for(run_dir: Path | str) -> Path:
        return Path(run_dir) / "manifests" / SubprocessTracker.MANIFEST_FILENAME

    # ------------------------------------------------------------------
    # Register
    # ------------------------------------------------------------------

    def register(
        self,
        *,
        run_dir: Path | str,
        run_ref: str,
        pid: int,
        kind: str = DEFAULT_KIND,
        spawn_command: str = "",
    ) -> TrackedSubprocess:
        """Persist a new subprocess record. Multiple records per run_ref are
        appended (e.g. tribunal + landintel + pipeline running in parallel)."""
        with self._lock:
            record = TrackedSubprocess(
                run_ref=str(run_ref),
                pid=int(pid),
                kind=str(kind),
                started_at=datetime.now(UTC).isoformat(),
                spawn_command=str(spawn_command),
            )
            existing = self._read_records(run_dir)
            # Drop any prior record with the same (kind, pid) — defensive.
            filtered = [r for r in existing if not (r.get("kind") == kind and int(r.get("pid", -1)) == int(pid))]
            filtered.append(record.to_dict())
            self._write_records(run_dir, filtered)
            return record

    def list_records(self, *, run_dir: Path | str) -> list[TrackedSubprocess]:
        records = self._read_records(run_dir)
        return [
            TrackedSubprocess(
                run_ref=str(r.get("run_ref", "")),
                pid=int(r.get("pid", -1)),
                kind=str(r.get("kind", DEFAULT_KIND)),
                started_at=str(r.get("started_at", "")),
                spawn_command=str(r.get("spawn_command", "")),
            )
            for r in records
        ]

    def deregister(
        self,
        *,
        run_dir: Path | str,
        pid: int,
    ) -> bool:
        """Remove the record for `pid`. Returns True iff a record was removed."""
        with self._lock:
            existing = self._read_records(run_dir)
            kept = [r for r in existing if int(r.get("pid", -1)) != int(pid)]
            removed = len(existing) != len(kept)
            self._write_records(run_dir, kept)
            return removed

    # ------------------------------------------------------------------
    # Terminate
    # ------------------------------------------------------------------

    def terminate(
        self,
        *,
        run_dir: Path | str,
        kind: str | None = None,
        grace_seconds: float = DEFAULT_GRACE_SECONDS,
        poll_interval_seconds: float = 0.25,
    ) -> list[TerminationResult]:
        """SIGTERM every tracked subprocess for this run; SIGKILL stragglers
        after `grace_seconds`. Returns one `TerminationResult` per record.

        `kind` filter — when set (e.g. `"landintel"`), only subprocesses of
        that kind are terminated. Other kinds (tribunal, pipeline) are left
        alone so a partial cancel doesn't take down the whole run.
        """
        records = self.list_records(run_dir=run_dir)
        if kind:
            records = [r for r in records if r.kind == kind]
        if not records:
            return []
        results: list[TerminationResult] = []
        for record in records:
            results.append(
                self._terminate_one(
                    run_dir=run_dir,
                    record=record,
                    grace_seconds=grace_seconds,
                    poll_interval_seconds=poll_interval_seconds,
                )
            )
        return results

    def _terminate_one(
        self,
        *,
        run_dir: Path | str,
        record: TrackedSubprocess,
        grace_seconds: float,
        poll_interval_seconds: float,
    ) -> TerminationResult:
        started = time.time()
        pid = record.pid
        signaller = self._signaller

        if not signaller.is_alive(pid):
            self.deregister(run_dir=run_dir, pid=pid)
            return TerminationResult(
                run_ref=record.run_ref,
                pid=pid,
                found=True,
                sent_sigterm=False,
                escalated_sigkill=False,
                elapsed_seconds=time.time() - started,
                final_alive=False,
                note="already_exited",
            )

        signaller.send_signal(pid, signal.SIGTERM)
        deadline = started + max(0.0, float(grace_seconds))
        while time.time() < deadline:
            if not signaller.is_alive(pid):
                self.deregister(run_dir=run_dir, pid=pid)
                return TerminationResult(
                    run_ref=record.run_ref,
                    pid=pid,
                    found=True,
                    sent_sigterm=True,
                    escalated_sigkill=False,
                    elapsed_seconds=time.time() - started,
                    final_alive=False,
                    note="exited_after_sigterm",
                )
            time.sleep(max(0.01, float(poll_interval_seconds)))

        # Grace period elapsed; escalate.
        signaller.send_signal(pid, signal.SIGKILL)
        # Brief wait so `is_alive` reflects post-kill state.
        time.sleep(min(0.5, max(0.05, float(poll_interval_seconds))))
        final_alive = signaller.is_alive(pid)
        if not final_alive:
            self.deregister(run_dir=run_dir, pid=pid)
        return TerminationResult(
            run_ref=record.run_ref,
            pid=pid,
            found=True,
            sent_sigterm=True,
            escalated_sigkill=True,
            elapsed_seconds=time.time() - started,
            final_alive=final_alive,
            note="exited_after_sigkill" if not final_alive else "still_alive_after_sigkill",
        )

    # ------------------------------------------------------------------
    # Persistence helpers
    # ------------------------------------------------------------------

    def _read_records(self, run_dir: Path | str) -> list[dict[str, Any]]:
        path = self.manifest_path_for(run_dir)
        if not path.exists():
            return []
        try:
            blob = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return []
        records = blob.get("records") if isinstance(blob, dict) else []
        return list(records) if isinstance(records, list) else []

    def _write_records(self, run_dir: Path | str, records: list[dict[str, Any]]) -> None:
        path = self.manifest_path_for(run_dir)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "records": records,
            "updated_at": datetime.now(UTC).isoformat(),
        }
        tmp = path.with_suffix(path.suffix + ".tmp")
        try:
            tmp.write_text(
                json.dumps(payload, indent=2, ensure_ascii=False, default=str),
                encoding="utf-8",
            )
            tmp.replace(path)
        except OSError as exc:
            logger.warning("SubprocessTracker: persist failed (%s); record in memory only.", exc)


# ---------------------------------------------------------------------------
# Module-level singleton accessor (mirrors KGStore pattern)
# ---------------------------------------------------------------------------

_DEFAULT_TRACKER: SubprocessTracker | None = None
_SINGLETON_LOCK = threading.Lock()


def get_default_tracker() -> SubprocessTracker:
    global _DEFAULT_TRACKER
    if _DEFAULT_TRACKER is None:
        with _SINGLETON_LOCK:
            if _DEFAULT_TRACKER is None:
                _DEFAULT_TRACKER = SubprocessTracker()
    return _DEFAULT_TRACKER


def reset_default_tracker() -> None:
    """Test hook."""
    global _DEFAULT_TRACKER
    with _SINGLETON_LOCK:
        _DEFAULT_TRACKER = None


# ---------------------------------------------------------------------------
# Public function used by FastAPI cancel route
# ---------------------------------------------------------------------------


def terminate_run_subprocess(
    *,
    run_dir: Path | str,
    kind: str | None = DEFAULT_KIND,
    grace_seconds: float = DEFAULT_GRACE_SECONDS,
) -> list[dict[str, Any]]:
    """Convenience function the FastAPI cancel route calls.

    Returns a list of result dicts (one per tracked subprocess) suitable for
    embedding in the cancel response payload.
    """
    tracker = get_default_tracker()
    results = tracker.terminate(run_dir=run_dir, kind=kind, grace_seconds=grace_seconds)
    return [r.to_dict() for r in results]
