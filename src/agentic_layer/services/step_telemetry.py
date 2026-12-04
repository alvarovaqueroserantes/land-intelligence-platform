"""Per-step telemetry collector — Phase 17.10-F.

Today the agent produces a 6 MB registry but operators have to trawl the
log to figure out which step succeeded, degraded, or skipped. This module
provides a tiny thread-safe collector that the agent populates as the
pipeline progresses; the result is written under
`maps_candidate_registry.json -> step_telemetry`.

Usage:

    telem = StepTelemetry()
    with telem.timed("brightdata_tier1") as step:
        ...
        step.set_metric("records", 422)
        step.set_status("ok")
    # ...
    registry["step_telemetry"] = telem.to_dict()

Each step entry has the shape:

    {
        "status": "ok" | "degraded" | "error" | "skipped",
        "duration_ms": <int>,
        "error": "<short message>" | None,
        "metrics": {...}              # step-specific counters
    }

The collector is intentionally minimal — no external deps, no I/O. It
is safe to instantiate once per run and pass around; concurrent step
writers serialize through a single lock.
"""
from __future__ import annotations

import threading
import time
from contextlib import contextmanager
from typing import Any, Iterator


class _StepHandle:
    """Returned by `StepTelemetry.timed(...)`; the agent writes to it."""

    __slots__ = ("_owner", "_name", "_metrics", "_status", "_error", "_start_ms")

    def __init__(self, owner: "StepTelemetry", name: str) -> None:
        self._owner = owner
        self._name = name
        self._metrics: dict[str, Any] = {}
        self._status: str = "ok"
        self._error: str | None = None
        self._start_ms: float = time.monotonic() * 1000.0

    def set_status(self, status: str) -> None:
        """Set the documented status — `ok`, `degraded`, `error`, `skipped`."""
        self._status = str(status).strip().lower() or "ok"

    def set_error(self, message: str | None) -> None:
        if message:
            self._error = str(message)[:300]
            if self._status == "ok":
                self._status = "error"

    def set_metric(self, key: str, value: Any) -> None:
        """Attach a counter or summary to this step."""
        self._metrics[str(key)] = value

    def set_metrics(self, mapping: dict[str, Any]) -> None:
        for k, v in mapping.items():
            self.set_metric(k, v)

    def name(self) -> str:
        return self._name


class StepTelemetry:
    """Thread-safe per-run step collector.

    Concurrent writes are serialized through `_lock` so multi-thread
    sections (e.g. parallel qualification batches) can mark up the same
    step entry atomically.
    """

    KNOWN_STATUSES = ("ok", "degraded", "error", "skipped")

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._steps: dict[str, dict[str, Any]] = {}
        # Ordered list so the registry preserves the documented pipeline
        # order. Steps not yet started are simply absent.
        self._order: list[str] = []

    @contextmanager
    def timed(self, name: str) -> Iterator[_StepHandle]:
        """Time a step. Exceptions in the block mark the step `error`."""
        handle = _StepHandle(self, name)
        try:
            yield handle
        except Exception as exc:  # noqa: BLE001
            handle.set_error(f"{type(exc).__name__}: {exc}")
            self._commit(handle)
            raise
        self._commit(handle)

    def begin(self, name: str) -> _StepHandle:
        """Manual lifecycle when a context manager doesn't fit."""
        return _StepHandle(self, name)

    def commit(self, handle: _StepHandle) -> None:
        self._commit(handle)

    def _commit(self, handle: _StepHandle) -> None:
        duration_ms = int(time.monotonic() * 1000.0 - handle._start_ms)
        entry: dict[str, Any] = {
            "status": handle._status,
            "duration_ms": duration_ms,
        }
        if handle._error:
            entry["error"] = handle._error
        if handle._metrics:
            entry["metrics"] = dict(handle._metrics)
        with self._lock:
            if handle._name not in self._steps:
                self._order.append(handle._name)
            self._steps[handle._name] = entry

    def mark_skipped(self, name: str, *, reason: str | None = None) -> None:
        """Record a step that didn't run at all (e.g. enrichment disabled)."""
        with self._lock:
            if name not in self._steps:
                self._order.append(name)
            entry: dict[str, Any] = {"status": "skipped", "duration_ms": 0}
            if reason:
                entry["error"] = str(reason)[:300]
            self._steps[name] = entry

    def to_dict(self) -> dict[str, Any]:
        """Snapshot for the registry. Preserves first-seen step order."""
        with self._lock:
            return {name: dict(self._steps[name]) for name in self._order}

    def has(self, name: str) -> bool:
        with self._lock:
            return name in self._steps

    def summary(self) -> dict[str, int]:
        """Counts per status (useful for a one-line health log)."""
        counts = {s: 0 for s in self.KNOWN_STATUSES}
        with self._lock:
            for entry in self._steps.values():
                status = str(entry.get("status", "ok")).lower()
                counts[status] = counts.get(status, 0) + 1
        return counts
