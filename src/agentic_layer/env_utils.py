from __future__ import annotations

import json
import os
from typing import Any


def configure_env_int(name: str, default: int) -> int:
    raw = os.getenv(name)
    if raw is None:
        return int(default)
    try:
        return int(raw.strip())
    except Exception:
        return int(default)


def configure_env_float(name: str, default: float) -> float:
    raw = os.getenv(name)
    if raw is None:
        return float(default)
    try:
        return float(raw.strip())
    except Exception:
        return float(default)


def configure_env_bool(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return bool(default)
    return raw.strip().lower() not in {"0", "false", "no", "off", ""}


def configure_env_json(name: str, default: dict[str, Any] | None = None) -> dict[str, Any]:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return dict(default or {})
    try:
        parsed = json.loads(raw)
    except Exception:
        return dict(default or {})
    return dict(parsed) if isinstance(parsed, dict) else dict(default or {})
