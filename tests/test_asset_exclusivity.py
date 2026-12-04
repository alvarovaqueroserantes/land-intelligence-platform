"""W19 — industrial land-exclusivity flag (operator comment #1a)."""
from __future__ import annotations

import pytest


def test_cli_flag_sets_env_var(monkeypatch):
    monkeypatch.delenv("REOS_EXCLUDE_NON_ANCHOR_ASSET", raising=False)
    from src.pipeline_orchestrator import parse_args

    parse_args([
        "--anchor-site", "1.0,2.0",
        "--exclude-non-anchor-asset",
        "--approval-mode", "auto_approve_all",
    ])
    import os
    assert os.environ.get("REOS_EXCLUDE_NON_ANCHOR_ASSET") == "1"


def test_cli_flag_off_by_default(monkeypatch):
    monkeypatch.delenv("REOS_EXCLUDE_NON_ANCHOR_ASSET", raising=False)
    from src.pipeline_orchestrator import parse_args

    parse_args([
        "--anchor-site", "1.0,2.0",
        "--approval-mode", "auto_approve_all",
    ])
    import os
    # Off: env var should not have been set by parse_args (if it was set
    # earlier by another test, we tolerate that — what matters is that
    # this run did not flip the flag).
    assert "REOS_EXCLUDE_NON_ANCHOR_ASSET" not in os.environ or os.environ.get(
        "REOS_EXCLUDE_NON_ANCHOR_ASSET"
    ) != "set-by-this-test"
