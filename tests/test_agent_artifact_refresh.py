"""Phase 5 — interactive artifact refresh.

A read-only visual tool can be re-run with new params (generative UI); non-visual
or mutating tools are refused; bad params are fail-soft.
"""
from __future__ import annotations

from src.api.agent_artifact_service import refresh_artifact, refreshable_tools


def test_refresh_allows_visual_tool() -> None:
    res = refresh_artifact("chart_kg_distribution", {"dimension": "assetClass"})
    assert res["ok"] is True
    assert res["artifact"] is not None
    assert isinstance(res["summary"], str)


def test_refresh_refuses_non_visual_tool() -> None:
    assert refresh_artifact("kg_search", {"query": "x"})["ok"] is False
    assert refresh_artifact("launch_discovery_run", {})["ok"] is False
    assert refresh_artifact("final", {})["ok"] is False


def test_refresh_ignores_unknown_params_fail_soft() -> None:
    # unknown keys are dropped, not crashed on
    res = refresh_artifact("chart_kg_distribution", {"dimension": "country", "bogus": 123})
    assert res["ok"] is True


def test_refreshable_tools_are_read_only() -> None:
    tools = set(refreshable_tools())
    assert "chart_kg_distribution" in tools and "entities_map" in tools
    # no mutating / non-visual tools leak in
    assert tools.isdisjoint({"launch_discovery_run", "curate_kg", "kg_search", "final"})


def test_execute_plan_stamps_artifact_provenance() -> None:
    """A refreshable tool's artifact carries {tool, params} so the cockpit can
    offer refresh-in-place controls."""
    from src.agentic_layer.assistant.agent import AssistantPlan, execute_plan
    from src.agentic_layer.assistant.tools import AssistantTools

    outcome = execute_plan(AssistantTools(), AssistantPlan(tool="chart_kg_distribution", dimension="assetClass"))
    art = outcome["artifact"]
    assert isinstance(art, dict)
    assert art["tool"] == "chart_kg_distribution"
    assert art["params"].get("dimension") == "assetClass"


def test_refresh_result_artifact_carries_provenance() -> None:
    res = refresh_artifact("chart_kg_distribution", {"dimension": "country"})
    assert res["ok"] is True
    assert res["artifact"]["tool"] == "chart_kg_distribution"
    assert res["artifact"]["params"].get("dimension") == "country"
