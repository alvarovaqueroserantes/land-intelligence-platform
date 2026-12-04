"""Cockpit Settings → API keys: what may be read and written, and how.

`POST /api/v1/settings/keys` rewrites the repository `.env` and the live process environment. Before
2026-09-13 it accepted any key name with no role check, so any caller that reached the API could set
e.g. `REOS_AUTH_MODE=off` or inject extra lines through a newline in a value. Everything the route
needs to decide is here, free of FastAPI, so it can be tested directly.
"""
from __future__ import annotations

from typing import Any

#: The only names the cockpit may read or write. Anything else is refused.
MANAGED_SETTINGS_KEYS: tuple[str, ...] = (
    "DEEPSEEK_API_KEY",
    "CLAUDE_API_KEY",
    "ANTHROPIC_API_KEY",
    "GOOGLE_PLACES_API_KEY",
    "GOOGLE_MAPS_API_KEY",
    "GOOGLE_ROUTES_API_KEY",
    "GOOGLE_ELEVATION_API_KEY",
    "GOOGLE_SOLAR_API_KEY",
    "GOOGLE_AIR_QUALITY_API_KEY",
    "GOOGLE_ADDRESS_VALIDATION_API_KEY",
    "BRAVE_SEARCH_API_KEY",
    "TAVILY_API_KEY",
    "SERPER_API_KEY",
    "OPENCORPORATES_API_KEY",
    "HF_TOKEN",
    "NEO4J_URI",
    "NEO4J_USERNAME",
    "NEO4J_PASSWORD",
    "NEO4J_DATABASE",
    "REOS_POSTGRES_DSN",
)

MAX_VALUE_LENGTH = 4096
_FORBIDDEN_CHARS = ("\r", "\n", "\x00", '"')


class SettingsKeysError(ValueError):
    """The update was refused; the message is safe to return to the caller."""


def mask(value: str) -> str:
    """Show only that a value exists and its last four characters."""
    value = (value or "").strip()
    if not value:
        return ""
    return "****" + value[-4:] if len(value) > 8 else "****"


def validate_updates(payload: Any) -> dict[str, str]:
    """Return the `keys` mapping of a request body, or raise SettingsKeysError."""
    updates = payload.get("keys") if isinstance(payload, dict) else None
    if not isinstance(updates, dict) or not updates:
        raise SettingsKeysError("No keys provided.")
    unknown = sorted(str(k) for k in updates if k not in MANAGED_SETTINGS_KEYS)
    if unknown:
        raise SettingsKeysError(f"Not a managed setting: {', '.join(unknown)}")
    clean: dict[str, str] = {}
    for key, value in updates.items():
        if not isinstance(value, str):
            raise SettingsKeysError(f"{key}: value must be a string")
        if len(value) > MAX_VALUE_LENGTH:
            raise SettingsKeysError(f"{key}: value longer than {MAX_VALUE_LENGTH} characters")
        if any(ch in value for ch in _FORBIDDEN_CHARS):
            raise SettingsKeysError(f"{key}: value contains a newline, NUL or double quote")
        clean[key] = value
    return clean


def render_env(content: str, updates: dict[str, str]) -> tuple[str, list[str]]:
    """Apply validated updates to `.env` text.

    Every `KEY=` or `# KEY=` line of an updated key is rewritten (dotenv keeps the last definition,
    so leaving an older duplicate in place would silently win); keys not present are appended.
    """
    seen: set[str] = set()
    lines: list[str] = []
    for line in content.splitlines():
        stripped = line.strip()
        key = next((k for k in updates if stripped.startswith((f"{k}=", f"# {k}="))), None)
        if key is None:
            lines.append(line)
        else:
            lines.append(f'{key}="{updates[key]}"')
            seen.add(key)
    lines.extend(f'{key}="{value}"' for key, value in updates.items() if key not in seen)
    return "\n".join(lines) + "\n", sorted(updates)
