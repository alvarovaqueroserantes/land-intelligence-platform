"""MCP host — external-server config parsing + tool-list caching.

Hermetic: no real subprocess/network. Verifies (a) `config/mcp_servers.yaml`
entries become valid FastMCP `Client` targets (URL string vs stdio MCPConfig —
the fix that makes the `command:` form actually connect), and (b) `list_tools`
caches so external stdio servers don't re-spawn on every capabilities poll.
"""
from __future__ import annotations

from src.agentic_layer.assistant import mcp_host
from src.agentic_layer.assistant.mcp_host import McpHost, _build_target, _load_external


# ── target building ─────────────────────────────────────────────────────────────
def test_build_target_url_and_bare_string() -> None:
    assert _build_target("r", {"url": "https://mcp.example.com/mcp"}) == "https://mcp.example.com/mcp"
    assert _build_target("r", "https://mcp.example.com/mcp") == "https://mcp.example.com/mcp"


def test_build_target_command_becomes_mcpconfig() -> None:
    target = _build_target(
        "memory",
        {"command": "npx", "args": ["-y", "@modelcontextprotocol/server-memory"], "env": {"MEMORY_FILE_PATH": "x.json"}},
    )
    assert target == {
        "mcpServers": {
            "memory": {
                "command": "npx",
                "args": ["-y", "@modelcontextprotocol/server-memory"],
                "env": {"MEMORY_FILE_PATH": "x.json"},
            }
        }
    }


def test_build_target_rejects_empty_or_unusable() -> None:
    assert _build_target("r", None) is None
    assert _build_target("r", {}) is None
    assert _build_target("r", 123) is None


def test_load_external_parses_mixed_yaml(tmp_path, monkeypatch) -> None:
    cfg = tmp_path / "mcp_servers.yaml"
    cfg.write_text(
        "servers:\n"
        "  remote:\n"
        "    url: https://mcp.example.com/mcp\n"
        "  think:\n"
        "    command: npx\n"
        "    args: ['-y', '@modelcontextprotocol/server-sequential-thinking']\n"
        "  broken: null\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(mcp_host, "_EXTERNAL_CONFIG", cfg)
    out = _load_external()
    assert out["remote"] == "https://mcp.example.com/mcp"
    assert out["think"]["mcpServers"]["think"]["command"] == "npx"
    assert "broken" not in out  # null entry skipped, never fatal


def test_load_external_missing_file(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(mcp_host, "_EXTERNAL_CONFIG", tmp_path / "nope.yaml")
    assert _load_external() == {}


# ── tool-list cache ─────────────────────────────────────────────────────────────
class _FakeTool:
    def __init__(self, name: str) -> None:
        self.name = name
        self.description = "d"
        self.inputSchema = {}


class _FakeClient:
    """Counts connects so we can assert the cache prevents re-spawns."""

    calls = 0

    def __init__(self, _target) -> None:
        pass

    async def __aenter__(self):
        _FakeClient.calls += 1
        return self

    async def __aexit__(self, *_a):
        return False

    async def list_tools(self):
        return [_FakeTool("t1"), _FakeTool("t2")]


def _host_with_fake(monkeypatch) -> McpHost:
    monkeypatch.setattr(McpHost, "_client", staticmethod(lambda t: _FakeClient(t)))
    # A dummy own server (non-None ⇒ no real arx import) + no external config ⇒
    # exactly one target ("arx"), so connect counts are deterministic.
    return McpHost(server=object(), external={})


def test_list_tools_caches_within_ttl(monkeypatch) -> None:
    monkeypatch.setenv("REOS_MCP_TOOLS_CACHE_TTL", "60")
    _FakeClient.calls = 0
    host = _host_with_fake(monkeypatch)
    a = host.list_tools()
    b = host.list_tools()
    assert [t["name"] for t in a] == ["t1", "t2"]
    assert a == b
    assert _FakeClient.calls == 1  # second call served from cache


def test_list_tools_bypass_cache(monkeypatch) -> None:
    monkeypatch.setenv("REOS_MCP_TOOLS_CACHE_TTL", "60")
    _FakeClient.calls = 0
    host = _host_with_fake(monkeypatch)
    host.list_tools()
    host.list_tools(use_cache=False)
    assert _FakeClient.calls == 2


def test_servers_reports_per_server_counts(monkeypatch) -> None:
    monkeypatch.setenv("REOS_MCP_TOOLS_CACHE_TTL", "60")
    _FakeClient.calls = 0
    host = _host_with_fake(monkeypatch)
    rows = host.servers()
    assert rows == [{"server": "arx", "connected": True, "toolCount": 2}]
