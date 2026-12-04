"""Workflow Telemetry — structured event emitter for the three-phase workflow.

Every phase orchestrator (Phase 0, Phase 1, Phase 2) and the umbrella
:class:`src.workflow.SpatialIntelligenceWorkflow` calls
``telemetry.emit(event_name, payload)`` at well-defined points in the
lifecycle. The emitter writes to:

  * the existing run-level logger (text format, unchanged)
  * a JSON Lines sidecar at ``<run_dir>/logs/workflow.jsonl`` which is
    parseable by jq, Loki, or any structured-log shipper without a
    custom regex

The emitter is intentionally simple — no async, no batching. The cost
of a single ``json.dumps`` + ``file.write`` is negligible compared to
the work each phase performs (minutes per phase).

Consumers downstream:

  * ``GET /api/v1/workflows/{run_ref}/stream`` SSE endpoint will tail
    this file once the API rewires (Unit 7 in the plan).
  * Grafana / Loki ingestors should target the same path.
  * Tests can assert event sequences by reading the file deterministically.
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any

from src.config.logger import get_logger


_logger = get_logger("WorkflowTelemetry")


class WorkflowTelemetry:
    """Append-only structured event emitter for a single workflow run."""

    def __init__(self, log_path: Path, run_ref: str):
        self.log_path = Path(log_path)
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self.run_ref = run_ref
        self._opened = False

    def _now(self) -> str:
        return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())

    def emit(self, event: str, payload: dict[str, Any] | None = None) -> None:
        record = {
            "ts": self._now(),
            "run_ref": self.run_ref,
            "event": str(event),
            "payload": payload or {},
            "pid": os.getpid(),
        }
        line = json.dumps(record, default=str)
        try:
            with self.log_path.open("a", encoding="utf-8") as fh:
                fh.write(line)
                fh.write("\n")
        except OSError as exc:  # pragma: no cover — never fail a run on telemetry
            _logger.warning("Could not append workflow event %s: %s", event, exc)
        # Also surface a one-line summary in the standard log so operators
        # browsing pipeline.log still see the phase boundaries.
        _logger.info("workflow.event %s | %s", event, _summarise_payload(payload))


def _summarise_payload(payload: dict[str, Any] | None) -> str:
    if not payload:
        return ""
    keys_of_interest = ("phase", "elapsed_seconds", "abort", "approved_count", "total_candidates")
    summary = {k: payload[k] for k in keys_of_interest if k in payload}
    return json.dumps(summary, default=str) if summary else "(see jsonl)"


class NullTelemetry:
    """No-op telemetry used by callers that don't want a sidecar.

    Useful in unit tests and in the legacy CLI path that doesn't go
    through :class:`src.workflow.SpatialIntelligenceWorkflow`.
    """

    def emit(self, event: str, payload: dict[str, Any] | None = None) -> None:  # noqa: ARG002
        return None
