"""Phase 2 — MCP host + skills registry.

The MCP host connects to our own FastMCP server in-memory (no network) and
exposes its tools to the agent; `simulate_blend` calls a real land-valuation
simulator through it; the skills registry advertises composable playbooks.
These lock the wiring + the fail-soft contract (a bad tool name never raises).
"""
from __future__ import annotations

from pathlib import Path

from src.agentic_layer.assistant.agent import AssistantPlan, execute_plan
from src.agentic_layer.assistant.mcp_host import McpHost, get_mcp_host, reset_mcp_host
from src.agentic_layer.assistant.skills import SKILLS, skill_catalog, supervisor_skill_hint
from src.agentic_layer.assistant.tools import AssistantTools
from src.agentic_layer.services.kg_store import KGStore


# ── MCP host ──────────────────────────────────────────────────────────────
def test_mcp_host_lists_own_server_tools() -> None:
    # Hermetic: pin external={} so this asserts the OWN server's tools regardless
    # of what config/mcp_servers.yaml enables (the shipped default now connects
    # keyless external servers — covered separately in test_mcp_host_external).
    tools = McpHost(external={}).list_tools()
    names = {t["name"] for t in tools}
    assert "simulate_site_valuation" in names
    assert all(t["server"] == "arx" for t in tools)
    assert len(names) >= 5


def test_mcp_host_calls_a_real_simulator() -> None:
    res = get_mcp_host().call_tool(
        "simulate_site_valuation", {"primary_area_sqm": 100.0, "secondary_area_sqm": 20.0}
    )
    assert res["ok"] is True
    result = res["result"]
    assert result  # the land-valuation blend payload
    # When a valuation registry is on disk, the call must produce a REAL result, not a
    # {'error': '... missing ...'} payload (the bug we fixed).
    from src.agentic_layer.mcp.server import _load_asset_registry

    try:
        _load_asset_registry()
        has_registry = True
    except Exception:  # noqa: BLE001
        has_registry = False
    if has_registry:
        text = str(result).lower()
        assert "error" not in text and "missing 1 required" not in text


def test_mcp_host_bad_tool_is_fail_soft() -> None:
    res = get_mcp_host().call_tool("does_not_exist", {})
    assert res["ok"] is False
    assert "error" in res


def test_mcp_host_works_inside_running_event_loop() -> None:
    """list_tools/call_tool must work from an async context (e.g. the FastAPI
    status route) — `asyncio.run` can't nest, so `_run` offloads to a thread."""
    import asyncio

    async def _from_loop() -> tuple[int, bool]:
        host = get_mcp_host()
        tools = host.list_tools()
        res = host.call_tool(
            "simulate_site_valuation", {"primary_area_sqm": 10.0, "secondary_area_sqm": 2.0}
        )
        return len(tools), res["ok"]

    n_tools, ok = asyncio.run(_from_loop())
    assert n_tools >= 5  # the in-memory server's tools, not 0
    assert ok is True


def test_mcp_host_unreachable_server_is_fail_soft() -> None:
    host = McpHost(server=None, external={})
    # Force the own-server resolution to "already resolved as None".
    host._server_resolved = True
    host._server = None
    assert host.list_tools() == []
    res = host.call_tool("simulate_site_valuation", {})
    assert res["ok"] is False


# ── simulate_blend tool (MCP-backed) ────────────────────────────────────────
def test_simulate_blend_tool_returns_observation(tmp_path: Path) -> None:
    reset_mcp_host()
    tools = AssistantTools(kg_store=KGStore(store_path=tmp_path / "kg.json"))
    outcome = tools.simulate_blend(primary_area_sqm=100.0, secondary_area_sqm=20.0)
    assert "simulate_site_valuation" in outcome["observation"]
    assert outcome["artifact"] is None


def test_simulate_blend_tool_fail_soft(monkeypatch, tmp_path: Path) -> None:
    import src.agentic_layer.assistant.tools as tools_mod

    class _BadHost:
        def call_tool(self, *_a, **_k):
            return {"ok": False, "error": "boom"}

    monkeypatch.setattr(tools_mod, "get_mcp_host", lambda: _BadHost(), raising=False)
    # patch the lazily-imported symbol used inside simulate_blend
    monkeypatch.setattr(
        "src.agentic_layer.assistant.mcp_host.get_mcp_host", lambda: _BadHost(), raising=True
    )
    tools = AssistantTools(kg_store=KGStore(store_path=tmp_path / "kg.json"))
    outcome = tools.simulate_blend(primary_area_sqm=1.0, secondary_area_sqm=1.0)
    assert "unavailable" in outcome["observation"]


def test_execute_plan_dispatches_simulate_blend(tmp_path: Path) -> None:
    reset_mcp_host()
    tools = AssistantTools(kg_store=KGStore(store_path=tmp_path / "kg.json"))
    plan = AssistantPlan(tool="simulate_blend", primary_area_sqm=50.0, secondary_area_sqm=10.0)
    outcome = execute_plan(tools, plan)
    assert "simulate_site_valuation" in outcome["observation"]


# ── skills registry ─────────────────────────────────────────────────────────
def test_skill_catalog_shape() -> None:
    cat = skill_catalog()
    names = {s["name"] for s in cat}
    assert {"investment_memo", "compare_sites", "market_brief", "due_diligence"} <= names
    for s in cat:
        assert s["label"] and s["description"] and s["specialists"]


def test_supervisor_skill_hint_lists_all_skills() -> None:
    hint = supervisor_skill_hint()
    for name in SKILLS:
        assert name in hint


def test_supervisor_system_is_skill_aware() -> None:
    from src.agentic_layer.assistant.orchestrator import _SUPERVISOR_SYSTEM

    assert "investment_memo" in _SUPERVISOR_SYSTEM
    assert "Recognised skills" in _SUPERVISOR_SYSTEM
