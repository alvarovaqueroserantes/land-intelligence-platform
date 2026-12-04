"""TD-016 — `--provider-overrides-json` accepts file path or inline JSON.

The helper is exercised here directly so it does not need a subprocess
shell-out. The two behaviours we care about:

  1. Backward-compatible inline JSON parses identically to ``json.loads``.
  2. A `.json` path that exists on disk is read and parsed.

Anything else (e.g. a `.json`-suffixed string that is not a real file) falls
back to inline JSON parsing — preserving the original failure mode for typos.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.pipeline_orchestrator import _load_provider_overrides


def test_returns_none_for_empty_value() -> None:
    assert _load_provider_overrides(None) is None
    assert _load_provider_overrides("") is None


def test_parses_inline_json_object() -> None:
    payload = '{"providers": {"maps": true}, "options": {"runAsset": false}}'
    parsed = _load_provider_overrides(payload)
    assert parsed == {
        "providers": {"maps": True},
        "options": {"runAsset": False},
    }


def test_reads_json_file_when_path_exists(tmp_path: Path) -> None:
    payload = {"providers": {"web": False}, "discoveryPlan": {"radius": 75.0}}
    overrides_path = tmp_path / "overrides.json"
    overrides_path.write_text(json.dumps(payload), encoding="utf-8")

    parsed = _load_provider_overrides(str(overrides_path))
    assert parsed == payload


def test_json_suffix_without_file_falls_back_to_inline(tmp_path: Path) -> None:
    """A non-existent `.json` value must not be treated as a path —
    we keep the original ``json.loads`` failure mode for typos."""
    bogus = str(tmp_path / "missing.json")
    with pytest.raises(json.JSONDecodeError):
        _load_provider_overrides(bogus)


def test_inline_json_with_whitespace() -> None:
    assert _load_provider_overrides('  {"a": 1}  ') == {"a": 1}


def test_inline_json_malformed_raises() -> None:
    with pytest.raises(json.JSONDecodeError):
        _load_provider_overrides("{not valid json}")
