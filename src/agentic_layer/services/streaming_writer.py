"""StreamingWriter — Phase 9 (G-15) async streaming registry sidecar.

Append-only NDJSON sidecar (`04_agentic/maps_candidate_registry.ndjson`)
written one line per qualified candidate as it completes the assembly loop.
The Decision Room subscribes via SSE for sub-second visibility of new rows;
the canonical `maps_candidate_registry.json` is still written atomically at
sweep completion (Cognitive Circuit Breaker continues to gate ALNS on the
canonical file's `status: "completed"` sentinel).

Reference: docs-vault:docs/08-knowledge/wtb/improvement-plan/2026-05-09_sitescout-improvement-plan.md §8 G-15,
docs-vault:docs/08-knowledge/wtb/improvement-plan/2026-05-09_sitescout-implementation-phases.md §12.
"""
from __future__ import annotations

import json
import logging
import threading
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Documented event-type strings — the SSE consumer maps these to UI states.
# ---------------------------------------------------------------------------

EVENT_OPEN = "stream_open"
EVENT_CANDIDATE = "candidate"
EVENT_FINALIZED = "stream_finalized"
EVENT_ERROR = "stream_error"

ALL_EVENT_TYPES: tuple[str, ...] = (
    EVENT_OPEN,
    EVENT_CANDIDATE,
    EVENT_FINALIZED,
    EVENT_ERROR,
)


class StreamingWriter:
    """Thread-safe NDJSON appender for one sweep.

    Lifecycle:
      • Constructor opens (or creates) the NDJSON sidecar at `path` and writes
        a `stream_open` line carrying `run_ref` + `started_at`.
      • `append_candidate(candidate)` writes one `candidate` line per call.
        Candidates are JSON-encoded with `default=str` so `datetime` /
        `Decimal` survive without raising.
      • `finalize(status)` writes a `stream_finalized` line with `status` +
        `count` + `finished_at`, then closes the file handle.

    The sidecar is *append-only* during the sweep; the canonical
    `maps_candidate_registry.json` is the atomic terminal artifact.
    """

    DEFAULT_FILENAME = "maps_candidate_registry.ndjson"

    def __init__(
        self,
        *,
        path: Path | str,
        run_ref: str,
    ) -> None:
        self._path = Path(path)
        self._run_ref = str(run_ref)
        self._lock = threading.RLock()
        self._count = 0
        self._closed = False
        self._path.parent.mkdir(parents=True, exist_ok=True)
        # Truncate any partial file from a prior aborted run — the NDJSON is
        # per-sweep, never accumulated across runs.
        self._handle = self._path.open("w", encoding="utf-8")
        self._write_event(
            event=EVENT_OPEN,
            payload={
                "run_ref": self._run_ref,
                "started_at": datetime.now(UTC).isoformat(),
            },
        )

    # ------------------------------------------------------------------
    # Public surface
    # ------------------------------------------------------------------

    @property
    def path(self) -> Path:
        return self._path

    @property
    def count(self) -> int:
        return self._count

    @property
    def closed(self) -> bool:
        return self._closed

    def append_candidate(self, candidate: dict[str, Any]) -> None:
        """Write one candidate row. Never raises — failures are logged so the
        sweep continues even if the disk is full or the file is moved.

        Thread-safe: the lock wraps the `_count` read + payload serialization
        + file write + increment so concurrent producers cannot race on
        `sequence` numbers.
        """
        if self._closed:
            logger.warning("StreamingWriter: append after close — ignoring.")
            return
        try:
            with self._lock:
                if self._closed:  # double-check under lock
                    return
                payload = {
                    "candidate": candidate,
                    "sequence": self._count,
                    "appended_at": datetime.now(UTC).isoformat(),
                }
                line = json.dumps(
                    {"event": EVENT_CANDIDATE, **payload},
                    ensure_ascii=False,
                    default=str,
                )
                self._handle.write(line)
                self._handle.write("\n")
                self._handle.flush()
                self._count += 1
        except Exception as exc:
            logger.warning("StreamingWriter: append_candidate failed: %s", exc)

    def finalize(self, *, status: str = "completed") -> None:
        """Emit the terminal `stream_finalized` event and close the file.

        After `finalize()` the file is read-only from the writer's
        perspective; `append_candidate` no-ops with a warning. The canonical
        `maps_candidate_registry.json` is still the artifact ALNS reads —
        the Cognitive Circuit Breaker contract is preserved by *not* writing
        the canonical file from this class.
        """
        if self._closed:
            return
        try:
            self._write_event(
                event=EVENT_FINALIZED,
                payload={
                    "run_ref": self._run_ref,
                    "status": str(status),
                    "count": self._count,
                    "finished_at": datetime.now(UTC).isoformat(),
                },
            )
        except Exception as exc:
            logger.warning("StreamingWriter: finalize failed: %s", exc)
        finally:
            try:
                self._handle.flush()
                self._handle.close()
            except Exception:
                pass
            self._closed = True

    def emit_error(self, *, reason: str) -> None:
        """Optional: emit an `stream_error` event without finalizing.
        The sweep can still recover and emit further candidates."""
        if self._closed:
            return
        try:
            self._write_event(
                event=EVENT_ERROR,
                payload={
                    "run_ref": self._run_ref,
                    "reason": str(reason),
                    "occurred_at": datetime.now(UTC).isoformat(),
                },
            )
        except Exception as exc:
            logger.warning("StreamingWriter: emit_error failed: %s", exc)

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _write_event(self, *, event: str, payload: dict[str, Any]) -> None:
        with self._lock:
            line = json.dumps(
                {"event": event, **payload},
                ensure_ascii=False,
                default=str,
            )
            self._handle.write(line)
            self._handle.write("\n")
            self._handle.flush()


# ---------------------------------------------------------------------------
# Read helpers — used by the SSE endpoint and tests
# ---------------------------------------------------------------------------


def read_ndjson_events(path: Path | str) -> list[dict[str, Any]]:
    """Defensive reader: each non-blank line is one event dict.

    Skips malformed lines (records a `stream_error` synthetic event in their
    place) so a partial flush never crashes the SSE consumer.
    """
    p = Path(path)
    if not p.exists():
        return []
    events: list[dict[str, Any]] = []
    try:
        for raw in p.read_text(encoding="utf-8").splitlines():
            text = raw.strip()
            if not text:
                continue
            try:
                events.append(json.loads(text))
            except json.JSONDecodeError as exc:
                events.append(
                    {
                        "event": EVENT_ERROR,
                        "reason": f"malformed_line: {exc}",
                        "raw": text[:240],
                    }
                )
    except OSError as exc:
        logger.warning("read_ndjson_events: read failed for %s: %s", p, exc)
    return events


def is_finalized(path: Path | str) -> bool:
    """True iff the sidecar contains a terminal `stream_finalized` event."""
    for ev in read_ndjson_events(path):
        if ev.get("event") == EVENT_FINALIZED:
            return True
    return False


def candidate_events(path: Path | str) -> list[dict[str, Any]]:
    """Return only the `event == "candidate"` records, in append order."""
    return [ev for ev in read_ndjson_events(path) if ev.get("event") == EVENT_CANDIDATE]
