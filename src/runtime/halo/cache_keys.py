"""Cache-key helpers for distributed DAG stages."""
from __future__ import annotations

import hashlib
import json
from typing import Any


def stable_cache_key(prefix: str, payload: dict[str, Any]) -> str:
    raw = json.dumps(payload, sort_keys=True, default=str, separators=(",", ":")).encode("utf-8")
    return f"{prefix}:{hashlib.sha256(raw).hexdigest()[:24]}"

