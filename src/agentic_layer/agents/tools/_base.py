"""Shared base for S4 discovery tools.

Each tool reuses the same on-disk caching pattern as the S2 universal
entity resolver. Cache files land under
`data/.cache/discovery_tools/<tool_id>_<key_hash>.json` with a 7-day TTL.

The base class also encapsulates the `fetch_impl=...` test hook so unit
tests can stub HTTP responses without monkey-patching `requests`.
"""
from __future__ import annotations

import hashlib
import json
import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from src.config.logger import get_logger
from src.config.settings import config

logger = get_logger("DiscoveryTool")


CACHE_DIR_DEFAULT = "data/.cache/discovery_tools"
CACHE_TTL_DAYS_DEFAULT = 7


@dataclass(frozen=True)
class ToolResult:
    """Common output for every discovery tool."""
    tool_id: str
    query: str
    payload: dict[str, Any]
    citations: tuple[str, ...] = field(default_factory=tuple)
    cache_hit: bool = False
    fetch_status: str = "ok"      # 'ok' / 'cached' / 'error' / 'skipped_disabled' / 'no_match'
    error: str | None = None


def cache_dir() -> Path:
    override = os.getenv("REOS_DISCOVERY_TOOLS_CACHE_DIR")
    if override:
        return Path(override).expanduser().resolve()
    return config.Paths.BASE_DIR / CACHE_DIR_DEFAULT


def cache_path(tool_id: str, key: str) -> Path:
    h = hashlib.sha256(key.encode("utf-8")).hexdigest()[:24]
    return cache_dir() / f"{tool_id}_{h}.json"


def cache_read(tool_id: str, key: str) -> dict[str, Any] | None:
    path = cache_path(tool_id, key)
    if not path.exists():
        return None
    ttl_days = int(
        os.getenv("REOS_DISCOVERY_TOOLS_CACHE_TTL_DAYS", str(CACHE_TTL_DAYS_DEFAULT))
    )
    age_days = (time.time() - path.stat().st_mtime) / 86400
    if age_days > ttl_days:
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def cache_write(tool_id: str, key: str, payload: dict[str, Any]) -> None:
    target = cache_path(tool_id, key)
    target.parent.mkdir(parents=True, exist_ok=True)
    try:
        target.write_text(json.dumps(payload, default=str), encoding="utf-8")
    except OSError as exc:
        logger.debug("Discovery tool cache write failed for %s: %s", tool_id, exc)


class BaseDiscoveryTool:
    """Common scaffolding for all 5 tools."""

    tool_id: str = "base"
    user_agent: str = "platform-landintel/1.0 (S4-discovery)"
    timeout_s: float = 10.0

    def __init__(
        self,
        *,
        fetch_impl: Callable[..., dict[str, Any]] | None = None,
    ) -> None:
        # Test hook: when provided, replaces the live HTTP call. Tests
        # supply a callable that returns a (parsed JSON) dict so the
        # rest of the parsing path runs unchanged.
        self._fetch_impl = fetch_impl

    # ── Subclass hook ────────────────────────────────────────────────────

    def _cache_key(self, **kwargs: Any) -> str:
        """Default cache key — joins kwargs deterministically."""
        return "|".join(f"{k}={v}" for k, v in sorted(kwargs.items()))

    def _build_result(
        self,
        *,
        query: str,
        payload: dict[str, Any],
        citations: tuple[str, ...] = (),
        cache_hit: bool = False,
        fetch_status: str = "ok",
        error: str | None = None,
    ) -> ToolResult:
        return ToolResult(
            tool_id=self.tool_id,
            query=query,
            payload=payload,
            citations=citations,
            cache_hit=cache_hit,
            fetch_status=fetch_status,
            error=error,
        )
