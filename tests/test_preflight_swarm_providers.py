"""M7 tests — preflight `check_swarm_providers` (DeepSeek / Neo4j / Geocoding)."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def _load_preflight():
    spec = importlib.util.spec_from_file_location(
        "preflight_check", ROOT / "scripts" / "preflight_check.py"
    )
    mod = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture
def _no_swarm_creds(monkeypatch):
    for var in (
        "DEEPSEEK_API_KEY",
        "NEO4J_URI",
        "NEO4J_USERNAME",
        "NEO4J_USER",
        "NEO4J_PASSWORD",
        "GOOGLE_GEOCODING_API_KEY",
        "GOOGLE_PLACES_API_KEY",
        "GOOGLE_MAPS_API_KEY",
    ):
        monkeypatch.delenv(var, raising=False)


def test_no_creds_warns_and_passes(_no_swarm_creds):
    mod = _load_preflight()
    mod._set_json_mode(True)
    ok = mod.check_swarm_providers()
    assert ok is True  # all optional → warnings, not failures
    rows = [r for r in mod._JSON_BUFFER if "swarm providers" in r["check"].lower()]
    assert len(rows) == 3
    assert all(r["status"] == "warn" for r in rows)
    blob = " ".join(r["detail"].lower() for r in rows)
    assert "deepseek" in blob and "neo4j" in blob and "geocoding" in blob


def test_deepseek_present_but_broken_fails(monkeypatch, _no_swarm_creds):
    monkeypatch.setenv("DEEPSEEK_API_KEY", "sk-broken")
    mod = _load_preflight()

    class _Resp:
        status_code = 401
        text = "invalid api key"

        def json(self):
            return {}

    import httpx

    monkeypatch.setattr(httpx, "post", lambda *a, **k: _Resp())
    mod._set_json_mode(True)
    ok = mod.check_swarm_providers()
    assert ok is False  # configured but broken → hard failure
    ds = [r for r in mod._JSON_BUFFER if r["detail"].lower().startswith("deepseek")]
    assert any(r["status"] == "fail" for r in ds)


def test_check_is_registered_in_main_pipeline():
    mod = _load_preflight()
    # The check is part of the default preflight run.
    import inspect

    src = inspect.getsource(mod.main)
    assert "check_swarm_providers" in src
