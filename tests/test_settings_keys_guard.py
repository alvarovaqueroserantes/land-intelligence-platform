"""Settings → API keys: only managed names, only safe values, only privileged callers.

Before 2026-09-13 `POST /api/v1/settings/keys` wrote any key name and any value into `.env` and
`os.environ` with no role check (so `REOS_AUTH_MODE=off`, or a newline-injected extra line, was one
request away). The pure rules live in `src.api.settings_keys`; the route wiring is checked on the app.
"""
from __future__ import annotations

import inspect

import pytest

from src.api.settings_keys import (
    MANAGED_SETTINGS_KEYS,
    SettingsKeysError,
    mask,
    render_env,
    validate_updates,
)


# ── validate_updates ─────────────────────────────────────────────────────────


def test_accepts_managed_keys_with_plain_values():
    assert validate_updates({"keys": {"DEEPSEEK_API_KEY": "sk-abc123"}}) == {"DEEPSEEK_API_KEY": "sk-abc123"}


@pytest.mark.parametrize("name", ["REOS_AUTH_MODE", "REOS_ENV", "PATH", "deepseek_api_key"])
def test_refuses_names_outside_the_allow_list(name):
    with pytest.raises(SettingsKeysError, match="Not a managed setting"):
        validate_updates({"keys": {name: "x"}})


@pytest.mark.parametrize("value", ["abc\nREOS_AUTH_MODE=off", "abc\r\nX=1", "a\x00b", 'a"b'])
def test_refuses_values_that_could_inject_lines_or_break_quoting(value):
    with pytest.raises(SettingsKeysError, match="newline, NUL or double quote"):
        validate_updates({"keys": {"CLAUDE_API_KEY": value}})


@pytest.mark.parametrize("payload", [None, {}, {"keys": {}}, {"keys": []}, {"keys": "not-a-mapping"}])
def test_refuses_empty_or_malformed_payloads(payload):
    with pytest.raises(SettingsKeysError, match="No keys provided"):
        validate_updates(payload)


def test_refuses_non_string_and_oversized_values():
    with pytest.raises(SettingsKeysError, match="must be a string"):
        validate_updates({"keys": {"HF_TOKEN": 123}})
    with pytest.raises(SettingsKeysError, match="longer than"):
        validate_updates({"keys": {"HF_TOKEN": "x" * 5000}})


# ── mask / render_env ────────────────────────────────────────────────────────


def test_mask_reveals_at_most_the_last_four_characters():
    assert mask("sk-live-1234567890") == "****7890"
    assert mask("short") == "****"
    assert mask("") == ""


def test_render_env_rewrites_every_definition_and_appends_new_keys():
    content = '# CLAUDE_API_KEY=placeholder\nOTHER=1\nCLAUDE_API_KEY="old"\n'
    rendered, updated = render_env(content, {"CLAUDE_API_KEY": "new", "HF_TOKEN": "hf_x"})
    assert rendered.splitlines() == ['CLAUDE_API_KEY="new"', "OTHER=1", 'CLAUDE_API_KEY="new"', 'HF_TOKEN="hf_x"']
    assert updated == ["CLAUDE_API_KEY", "HF_TOKEN"]


def test_the_allow_list_covers_every_key_the_cockpit_sends():
    from pathlib import Path

    panel = Path(__file__).resolve().parents[1] / "frontend" / "src" / "components" / "swarm" / "SettingsPanel.tsx"
    if not panel.exists():
        pytest.skip("frontend not present")
    import re

    sent = set(re.findall(r"envKey: '([A-Z0-9_]+)'", panel.read_text(encoding="utf-8")))
    assert sent, "no envKey found in SettingsPanel.tsx — the regex no longer matches the component"
    assert sent <= set(MANAGED_SETTINGS_KEYS)


# ── route wiring ─────────────────────────────────────────────────────────────


def _allowed_roles(path: str, method: str) -> list[tuple[str, ...]]:
    from fastapi.routing import APIRoute

    from src.api.app import app

    for route in app.routes:
        if isinstance(route, APIRoute) and route.path == path and method in route.methods:
            roles = []
            for dep in route.dependant.dependencies:
                allowed = inspect.getclosurevars(dep.call).nonlocals.get("allowed")
                if allowed is not None:
                    roles.append(tuple(allowed))
            return roles
    raise AssertionError(f"route {method} {path} not found")


def test_writing_keys_requires_the_admin_role():
    assert _allowed_roles("/api/v1/settings/keys", "POST") == [("admin",)]


def test_reading_key_status_requires_an_operator():
    assert _allowed_roles("/api/v1/settings/keys", "GET") == [("operator", "admin")]
