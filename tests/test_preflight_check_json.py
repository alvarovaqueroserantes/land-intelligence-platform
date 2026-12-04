"""P5 — preflight_check.py --json output tests.

Verifies that ``python scripts/preflight_check.py --json`` emits a
parseable JSON document with the expected schema and that the exit
code mirrors the human-readable mode (0 = all green, non-zero = at
least one failure).
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _run_preflight() -> tuple[int, str, str]:
    """Invoke preflight as a subprocess so we exercise the real CLI."""
    proc = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "preflight_check.py"), "--json"],
        capture_output=True,
        text=True,
        cwd=str(ROOT),
    )
    return proc.returncode, proc.stdout, proc.stderr


def test_preflight_json_emits_valid_schema() -> None:
    rc, stdout, _ = _run_preflight()
    # Don't assert rc here — external APIs may legitimately fail in CI.
    # The schema is what we're locking.
    payload = json.loads(stdout)

    assert "checks" in payload, "JSON payload must have a 'checks' key"
    assert "summary" in payload, "JSON payload must have a 'summary' key"

    assert isinstance(payload["checks"], list)
    assert payload["checks"], "checks list must be non-empty (preflight runs ≥ 1 check)"
    for row in payload["checks"]:
        assert set(row.keys()) >= {"check", "status", "detail"}
        assert row["status"] in {"pass", "fail", "warn"}

    summary = payload["summary"]
    assert set(summary.keys()) >= {"ok", "total", "failed"}
    assert isinstance(summary["ok"], bool)
    assert isinstance(summary["total"], int)
    assert isinstance(summary["failed"], int)
    assert summary["total"] >= summary["failed"] >= 0


def test_preflight_json_exit_code_matches_summary() -> None:
    rc, stdout, _ = _run_preflight()
    payload = json.loads(stdout)
    summary = payload["summary"]
    if summary["ok"]:
        assert rc == 0
    else:
        assert rc != 0
        assert summary["failed"] >= 1
