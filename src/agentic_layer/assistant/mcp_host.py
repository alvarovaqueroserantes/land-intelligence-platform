"""MCP host — the Agent Platform as an MCP client.

Makes the conversational agent a standards-based **MCP host**: it connects to
MCP servers via FastMCP's `Client` and exposes their tools to the agent —
our own server **in-memory** (MCP-protocol-correct, no network) plus any
external servers declared in `config/mcp_servers.yaml`. This unlocks the
domain tools (asset valuation, CI score, carbon economics, pipeline routing, run
readers) and an open extension point for third-party MCP servers.

`list_tools()` / `call_tool()` are **sync** wrappers over the async client
(`asyncio.run`; the agent runs in a worker thread with no live loop) and
**fail-soft** — a server hiccup yields an error outcome, never breaks chat.
"""

from __future__ import annotations

import asyncio
import concurrent.futures
import logging
from typing import Any

from src.config.settings import config

logger = logging.getLogger(__name__)

_EXTERNAL_CONFIG = config.Paths.BASE_DIR / "config" / "mcp_servers.yaml"


def _run(coro: Any) -> Any:
    """Run an async coroutine to completion from either a sync or an async
    context. `asyncio.run` can't be called while a loop is already running (e.g.
    inside a FastAPI async route), so in that case we run it on a worker thread
    with its own loop."""
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coro)  # no loop running — normal sync path
    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
        return pool.submit(lambda: asyncio.run(coro)).result()


def _extract_result(res: Any) -> Any:
    """Pull a JSON-ish value out of a FastMCP CallToolResult (structured `data`
    when present, else concatenated text content)."""
    data = getattr(res, "data", None)
    if data is not None:
        return data
    structured = getattr(res, "structured_content", None)
    if structured:
        return structured
    content = getattr(res, "content", None) or []
    texts = [getattr(b, "text", "") for b in content if getattr(b, "text", "")]
    return "\n".join(texts) if texts else str(res)


def _build_target(name: str, spec: Any) -> Any | None:
    """Turn one `config/mcp_servers.yaml` entry into a FastMCP `Client` target.

    - a bare string or ``{url: ...}`` → the URL/path (Client infers HTTP/stdio);
    - ``{command, args?, env?}`` → a single-server **MCPConfig** so FastMCP spawns
      the stdio subprocess (a bare command string is NOT a valid Client target in
      FastMCP 3.x — it must be an MCPConfig; this is the fix that makes the
      `command:` form actually connect).
    Returns None for an unusable entry (skipped, never raised)."""
    if not spec:
        return None
    if isinstance(spec, str):
        return spec
    if not isinstance(spec, dict):
        return None
    url = spec.get("url")
    if url:
        return str(url)
    command = spec.get("command")
    if command:
        entry: dict[str, Any] = {"command": str(command)}
        args = spec.get("args")
        if isinstance(args, list):
            entry["args"] = [str(a) for a in args]
        env = spec.get("env")
        if isinstance(env, dict):
            entry["env"] = {str(k): str(v) for k, v in env.items()}
        return {"mcpServers": {name: entry}}
    return None


def _load_external() -> dict[str, Any]:
    """name → FastMCP Client target from config/mcp_servers.yaml (optional).

    Supports `url:` (Streamable-HTTP / SSE) and `command:`(+`args`/`env`) stdio
    servers. Malformed entries are skipped, never fatal."""
    if not _EXTERNAL_CONFIG.exists():
        return {}
    try:
        import yaml

        data = yaml.safe_load(_EXTERNAL_CONFIG.read_text(encoding="utf-8")) or {}
        servers = data.get("servers") or {}
        out: dict[str, Any] = {}
        for name, spec in servers.items():
            target = _build_target(str(name), spec)
            if target is not None:
                out[str(name)] = target
        return out
    except Exception as exc:  # noqa: BLE001
        logger.warning("Could not read %s: %s", _EXTERNAL_CONFIG, exc)
        return {}


def _tools_cache_ttl() -> float:
    """Seconds to cache the aggregated tool list (external stdio servers spawn a
    subprocess per connect; caching keeps the frequently-polled capabilities
    surface cheap). 0 disables the cache."""
    import os

    raw = os.getenv("REOS_MCP_TOOLS_CACHE_TTL", "30").strip()
    try:
        return max(0.0, float(raw))
    except ValueError:
        return 30.0


class McpHost:
    """Connects to our in-memory FastMCP server + external servers; lists/calls
    their tools for the agent. Defensive: any failure is reported, never raised."""

    def __init__(self, *, server: Any | None = None, external: dict[str, Any] | None = None) -> None:
        self._server = server  # our FastMCP server object (in-memory transport)
        self._external = external if external is not None else _load_external()
        self._server_resolved = server is not None
        self._tools_cache: tuple[float, list[dict[str, Any]]] | None = None

    def _own_server(self) -> Any | None:
        if not self._server_resolved:
            try:
                from src.agentic_layer.mcp.server import mcp

                self._server = mcp
            except Exception as exc:  # noqa: BLE001
                logger.warning("Own MCP server unavailable: %s", exc)
                self._server = None
            self._server_resolved = True
        return self._server

    def _targets(self) -> list[tuple[str, Any]]:
        targets: list[tuple[str, Any]] = []
        own = self._own_server()
        if own is not None:
            targets.append(("arx", own))
        for name, url in self._external.items():
            targets.append((name, url))
        return targets

    @staticmethod
    def _client(target: Any) -> Any:
        from fastmcp import Client

        return Client(target)

    def list_tools(self, *, use_cache: bool = True) -> list[dict[str, Any]]:
        """Every tool across all connected MCP servers:
        `{server, name, description, inputSchema}`.

        ``inputSchema`` (the tool's JSON-Schema, when the server exposes one) is
        surfaced so native-tool-use callers can declare the tool to the model.
        Cached for ``REOS_MCP_TOOLS_CACHE_TTL`` seconds — external stdio servers
        spawn a subprocess per connect, so the frequently-polled capabilities
        surface must not re-spawn on every call."""
        import time as _time

        ttl = _tools_cache_ttl()
        if use_cache and ttl > 0 and self._tools_cache is not None:
            ts, cached = self._tools_cache
            if _time.monotonic() - ts < ttl:
                return cached

        out: list[dict[str, Any]] = []
        for label, target in self._targets():
            try:

                async def _ls(t: Any = target) -> Any:
                    async with self._client(t) as client:
                        return await client.list_tools()

                for tool in _run(_ls()):
                    out.append({
                        "server": label,
                        "name": tool.name,
                        "description": (getattr(tool, "description", "") or "")[:200],
                        "inputSchema": getattr(tool, "inputSchema", None)
                        or getattr(tool, "input_schema", None)
                        or {},
                    })
            except Exception as exc:  # noqa: BLE001
                logger.warning("MCP list_tools failed for %s: %s", label, exc)
        if ttl > 0:
            self._tools_cache = (_time.monotonic(), out)
        return out

    def servers(self) -> list[dict[str, Any]]:
        """Per-server health for the cockpit/operators: `{server, connected,
        toolCount}` across the own in-memory server + every external entry.
        Reuses the cached tool list (no extra subprocess spawns)."""
        tools = self.list_tools()
        counts: dict[str, int] = {}
        for t in tools:
            counts[t["server"]] = counts.get(t["server"], 0) + 1
        rows: list[dict[str, Any]] = []
        for label, _target in self._targets():
            n = counts.get(label, 0)
            rows.append({"server": label, "connected": n > 0, "toolCount": n})
        return rows

    def call_tool(self, name: str, args: dict[str, Any] | None = None, *, server: str | None = None) -> dict[str, Any]:
        """Call an MCP tool by name (default: our own server). Returns
        `{ok, result}` or `{ok: False, error}` — never raises."""
        target: Any = None
        if server is None or server == "arx":
            target = self._own_server()
        else:
            target = self._external.get(server)
        if target is None:
            return {"ok": False, "error": f"MCP server {server or 'arx'} unavailable."}
        try:

            async def _call() -> Any:
                async with self._client(target) as client:
                    return await client.call_tool(name, args or {})

            return {"ok": True, "result": _extract_result(_run(_call()))}
        except Exception as exc:  # noqa: BLE001
            logger.warning("MCP call_tool %s failed: %s", name, exc)
            return {"ok": False, "error": str(exc)}


_DEFAULT_HOST: McpHost | None = None


def get_mcp_host() -> McpHost:
    global _DEFAULT_HOST
    if _DEFAULT_HOST is None:
        _DEFAULT_HOST = McpHost()
    return _DEFAULT_HOST


def reset_mcp_host() -> None:
    """Test-only."""
    global _DEFAULT_HOST
    _DEFAULT_HOST = None


__all__ = ["McpHost", "get_mcp_host", "reset_mcp_host"]
