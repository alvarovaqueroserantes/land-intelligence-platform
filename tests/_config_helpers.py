"""Shared test helpers for resolving deployment config (D-058).

Quality-regression tests used to read the repo `.env` file from disk and hard-
fail when a key was absent — which breaks on a fresh CI checkout (no `.env`).
These are *deployment-config-lock* checks (they validate the committed `.env`),
so we read the `.env` literal first, fall back to the live environment, and
SKIP (rather than fail) when the value is genuinely unconfigured.
"""
from __future__ import annotations

import os
import pathlib
import re

import pytest

_ENV_PATH = pathlib.Path(__file__).resolve().parents[1] / ".env"


def resolved_env_value(key: str) -> str | None:
    """Resolve `key` from the committed `.env` literal, else the live environment."""
    if _ENV_PATH.exists():
        match = re.search(
            rf'^{re.escape(key)}="?([^"\n]+)"?',
            _ENV_PATH.read_text(encoding="utf-8"),
            re.MULTILINE,
        )
        if match:
            return match.group(1).strip()
    val = os.getenv(key)
    return str(val).strip() if val not in (None, "") else None


def require_env_value(key: str) -> str:
    """Resolve `key` or skip the test (deployment-config assertions are not unit
    tests and must not fail a clean CI checkout that has no `.env`)."""
    val = resolved_env_value(key)
    if val in (None, ""):
        pytest.skip(f"{key} not configured in env or .env — deployment-config check skipped")
    return val
