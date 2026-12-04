"""Phase 10 (G-16 / TD-003) — SubprocessTracker unit tests.

The tracker is exercised through a deterministic stub `_ProcessSignalProtocol`
that lets us model live / exit-on-SIGTERM / refuse-SIGTERM scenarios without
spawning real processes. The G-16 acceptance criterion (terminate within 10s
of cancel) is verified at the contract level.

Reference: docs-vault:docs/08-knowledge/wtb/improvement-plan/2026-05-09_sitescout-improvement-plan.md §8 G-16.
"""
from __future__ import annotations

import json
import signal
import threading
from pathlib import Path
from typing import Any

import pytest

from src.agentic_layer.services.subprocess_tracker import (
    DEFAULT_GRACE_SECONDS,
    DEFAULT_KIND,
    SubprocessTracker,
    TerminationResult,
    TrackedSubprocess,
    _OSProcessSignaller,
    get_default_tracker,
    reset_default_tracker,
    terminate_run_subprocess,
)


# ---------------------------------------------------------------------------
# Stub signaller for deterministic tests
# ---------------------------------------------------------------------------


class _StubSignaller:
    """Models per-PID liveness + signal handling.

    `behavior[pid]` may be:
      • "live"          — process never exits.
      • "term_responsive" — SIGTERM exits cleanly.
      • "kill_only"     — only SIGKILL exits.
      • "missing"       — already gone (PID not on system).
    """

    def __init__(self, behavior: dict[int, str]) -> None:
        self._behavior = dict(behavior)
        self._alive = {pid: state != "missing" for pid, state in behavior.items()}
        self._lock = threading.Lock()
        self.signals_sent: list[tuple[int, int]] = []

    def is_alive(self, pid: int) -> bool:
        with self._lock:
            return bool(self._alive.get(int(pid), False))

    def send_signal(self, pid: int, sig: int) -> None:
        with self._lock:
            self.signals_sent.append((int(pid), int(sig)))
            state = self._behavior.get(int(pid))
            if state == "term_responsive" and sig == signal.SIGTERM:
                self._alive[int(pid)] = False
            elif state == "kill_only" and sig == signal.SIGKILL:
                self._alive[int(pid)] = False
            # "live" → no-op (process never exits)
            # "missing" → no-op (process already gone)


def _tracker(behavior: dict[int, str]) -> SubprocessTracker:
    return SubprocessTracker(signaller=_StubSignaller(behavior))


def _signaller_of(tracker: SubprocessTracker) -> _StubSignaller:
    return tracker._signaller  # type: ignore[return-value]


# ---------------------------------------------------------------------------
# Registration
# ---------------------------------------------------------------------------


def test_register_persists_record_to_disk(tmp_path: Path) -> None:
    tracker = _tracker({1234: "live"})
    record = tracker.register(
        run_dir=tmp_path,
        run_ref="run-1",
        pid=1234,
        kind="landintel",
        spawn_command="python -c '...'",
    )
    assert isinstance(record, TrackedSubprocess)
    assert record.pid == 1234
    manifest = tmp_path / "manifests" / "subprocess_pid.json"
    assert manifest.exists()
    blob = json.loads(manifest.read_text(encoding="utf-8"))
    assert blob["records"][0]["pid"] == 1234


def test_list_records_returns_typed_records(tmp_path: Path) -> None:
    tracker = _tracker({1234: "live", 5678: "live"})
    tracker.register(run_dir=tmp_path, run_ref="run-1", pid=1234)
    tracker.register(run_dir=tmp_path, run_ref="run-1", pid=5678, kind="tribunal")
    records = tracker.list_records(run_dir=tmp_path)
    assert {r.pid for r in records} == {1234, 5678}
    assert {r.kind for r in records} == {DEFAULT_KIND, "tribunal"}


def test_register_dedups_same_pid_kind_pair(tmp_path: Path) -> None:
    tracker = _tracker({1234: "live"})
    tracker.register(run_dir=tmp_path, run_ref="run-1", pid=1234)
    tracker.register(run_dir=tmp_path, run_ref="run-1", pid=1234)  # same kind+pid
    records = tracker.list_records(run_dir=tmp_path)
    assert len(records) == 1


def test_deregister_removes_record(tmp_path: Path) -> None:
    tracker = _tracker({1234: "live"})
    tracker.register(run_dir=tmp_path, run_ref="run-1", pid=1234)
    removed = tracker.deregister(run_dir=tmp_path, pid=1234)
    assert removed is True
    assert tracker.list_records(run_dir=tmp_path) == []


# ---------------------------------------------------------------------------
# Defensive paths
# ---------------------------------------------------------------------------


def test_list_records_handles_missing_manifest(tmp_path: Path) -> None:
    tracker = _tracker({})
    assert tracker.list_records(run_dir=tmp_path) == []


def test_list_records_recovers_from_corrupt_manifest(tmp_path: Path) -> None:
    manifest = tmp_path / "manifests" / "subprocess_pid.json"
    manifest.parent.mkdir(parents=True)
    manifest.write_text("not-json", encoding="utf-8")
    tracker = _tracker({})
    assert tracker.list_records(run_dir=tmp_path) == []


def test_terminate_with_no_records_returns_empty(tmp_path: Path) -> None:
    tracker = _tracker({})
    assert tracker.terminate(run_dir=tmp_path) == []


# ---------------------------------------------------------------------------
# Termination paths
# ---------------------------------------------------------------------------


def test_terminate_already_exited_process(tmp_path: Path) -> None:
    """A process that already exited (PID gone from system) should be
    deregistered without sending any signal."""
    tracker = _tracker({1234: "missing"})
    tracker.register(run_dir=tmp_path, run_ref="run-1", pid=1234)
    [result] = tracker.terminate(run_dir=tmp_path)
    assert isinstance(result, TerminationResult)
    assert result.sent_sigterm is False
    assert result.escalated_sigkill is False
    assert result.final_alive is False
    assert result.note == "already_exited"
    # Record was removed.
    assert tracker.list_records(run_dir=tmp_path) == []


def test_terminate_sigterm_responsive(tmp_path: Path) -> None:
    tracker = _tracker({1234: "term_responsive"})
    tracker.register(run_dir=tmp_path, run_ref="run-1", pid=1234)
    [result] = tracker.terminate(run_dir=tmp_path, grace_seconds=1.0)
    assert result.sent_sigterm is True
    assert result.escalated_sigkill is False
    assert result.final_alive is False
    assert result.note == "exited_after_sigterm"
    sigs = _signaller_of(tracker).signals_sent
    assert sigs == [(1234, signal.SIGTERM)]


def test_terminate_escalates_to_sigkill_when_unresponsive(tmp_path: Path) -> None:
    tracker = _tracker({1234: "kill_only"})
    tracker.register(run_dir=tmp_path, run_ref="run-1", pid=1234)
    # Short grace_seconds keeps the test fast.
    [result] = tracker.terminate(run_dir=tmp_path, grace_seconds=0.1, poll_interval_seconds=0.05)
    assert result.sent_sigterm is True
    assert result.escalated_sigkill is True
    assert result.final_alive is False
    assert result.note == "exited_after_sigkill"
    sigs = _signaller_of(tracker).signals_sent
    assert (1234, signal.SIGTERM) in sigs
    assert (1234, signal.SIGKILL) in sigs


def test_terminate_handles_processes_that_refuse_sigkill(tmp_path: Path) -> None:
    """Pathological case: process ignores both SIGTERM and SIGKILL.

    The result records `final_alive=True` and a `still_alive_after_sigkill`
    note so the caller can surface the failure to operators."""
    tracker = _tracker({1234: "live"})  # process never exits
    tracker.register(run_dir=tmp_path, run_ref="run-1", pid=1234)
    [result] = tracker.terminate(run_dir=tmp_path, grace_seconds=0.1, poll_interval_seconds=0.05)
    assert result.sent_sigterm is True
    assert result.escalated_sigkill is True
    assert result.final_alive is True
    assert result.note == "still_alive_after_sigkill"


def test_terminate_with_kind_filter(tmp_path: Path) -> None:
    """Only the matching kind should be terminated; others stay registered."""
    tracker = _tracker({1234: "term_responsive", 5678: "live"})
    tracker.register(run_dir=tmp_path, run_ref="run-1", pid=1234, kind="landintel")
    tracker.register(run_dir=tmp_path, run_ref="run-1", pid=5678, kind="tribunal")
    results = tracker.terminate(run_dir=tmp_path, kind="landintel", grace_seconds=0.1)
    assert len(results) == 1
    assert results[0].pid == 1234
    # Tribunal record still registered.
    remaining = tracker.list_records(run_dir=tmp_path)
    assert [r.pid for r in remaining] == [5678]


def test_terminate_with_kind_none_targets_all_kinds(tmp_path: Path) -> None:
    """TD-003 — `kind=None` must terminate every registered subprocess.

    Mirrors the FastAPI cancel route after TD-003: a single cancel must
    stop pipeline, tribunal, and landintel together, not only the historical
    `landintel` filter.
    """
    tracker = _tracker(
        {1234: "term_responsive", 5678: "term_responsive", 9012: "term_responsive"}
    )
    tracker.register(run_dir=tmp_path, run_ref="run-1", pid=1234, kind="landintel")
    tracker.register(run_dir=tmp_path, run_ref="run-1", pid=5678, kind="pipeline")
    tracker.register(run_dir=tmp_path, run_ref="run-1", pid=9012, kind="tribunal")

    results = tracker.terminate(run_dir=tmp_path, kind=None, grace_seconds=0.1)

    assert len(results) == 3
    assert {r.pid for r in results} == {1234, 5678, 9012}
    # Every record should be gone after a successful kind=None termination.
    assert tracker.list_records(run_dir=tmp_path) == []


def test_terminate_returns_a_result_per_record(tmp_path: Path) -> None:
    tracker = _tracker({1234: "term_responsive", 5678: "term_responsive"})
    tracker.register(run_dir=tmp_path, run_ref="run-1", pid=1234)
    tracker.register(run_dir=tmp_path, run_ref="run-1", pid=5678)
    results = tracker.terminate(run_dir=tmp_path, grace_seconds=0.1)
    assert len(results) == 2
    assert {r.pid for r in results} == {1234, 5678}


# ---------------------------------------------------------------------------
# Acceptance criterion: 10-second deadline
# ---------------------------------------------------------------------------


def test_terminate_completes_within_10_seconds_for_responsive_process(
    tmp_path: Path,
) -> None:
    """Phase-10 G-16.1: terminate within 10 seconds of cancel."""
    import time as _time

    tracker = _tracker({1234: "term_responsive"})
    tracker.register(run_dir=tmp_path, run_ref="run-1", pid=1234)
    started = _time.time()
    [result] = tracker.terminate(run_dir=tmp_path, grace_seconds=DEFAULT_GRACE_SECONDS)
    elapsed = _time.time() - started
    assert elapsed < 10.0
    assert result.elapsed_seconds < 10.0
    assert result.final_alive is False


def test_default_grace_seconds_is_documented_value() -> None:
    """The 10-second deadline is the documented G-16 acceptance criterion."""
    assert DEFAULT_GRACE_SECONDS == 10.0


# ---------------------------------------------------------------------------
# Module-level conveniences
# ---------------------------------------------------------------------------


def test_default_tracker_is_singleton() -> None:
    reset_default_tracker()
    a = get_default_tracker()
    b = get_default_tracker()
    assert a is b


def test_terminate_run_subprocess_returns_serialized_results(tmp_path: Path) -> None:
    """The FastAPI cancel route calls this convenience function."""
    reset_default_tracker()
    tracker = get_default_tracker()
    # Replace the OS signaller with a stub so the test is hermetic.
    tracker._signaller = _StubSignaller({1234: "term_responsive"})  # type: ignore[attr-defined]
    tracker.register(run_dir=tmp_path, run_ref="run-1", pid=1234)
    results = terminate_run_subprocess(run_dir=tmp_path, grace_seconds=0.1)
    assert isinstance(results, list)
    assert results[0]["pid"] == 1234
    assert results[0]["final_alive"] is False
    # Result dicts carry every documented field.
    for required in ("run_ref", "pid", "found", "sent_sigterm", "escalated_sigkill",
                     "elapsed_seconds", "final_alive", "note"):
        assert required in results[0]


def test_os_process_signaller_handles_missing_pid() -> None:
    """The real OS signaller must not raise when a PID is gone."""
    signaller = _OSProcessSignaller()
    # PID 99999999 is virtually guaranteed to not exist on a normal system.
    assert signaller.is_alive(99999999) is False
    # send_signal logs but doesn't raise.
    signaller.send_signal(99999999, signal.SIGTERM)


def test_terminate_clears_registry_after_kill(tmp_path: Path) -> None:
    """Successful termination must remove the record so future cancels don't
    chase ghost PIDs."""
    tracker = _tracker({1234: "term_responsive"})
    tracker.register(run_dir=tmp_path, run_ref="run-1", pid=1234)
    tracker.terminate(run_dir=tmp_path, grace_seconds=0.1)
    assert tracker.list_records(run_dir=tmp_path) == []
