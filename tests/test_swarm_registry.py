"""PR1 — hierarchical swarm registry + per-agent model policy + overrides.

Locks: the YAML registry loads the 4-workflow / 12-agent hierarchy, every agent
tool is a real tool, persisted overrides round-trip, the model policy resolves
DeepSeek V4 Pro by default and escalates to Claude Opus only for high-complexity
(override wins), and the model tiers no longer reference Fable.
"""
from __future__ import annotations

from typing import get_args

import pytest

from src.agentic_layer.assistant import model_tiers
from src.agentic_layer.assistant.agent import ToolName
from src.agentic_layer.assistant.swarm import agent_overrides, registry
from src.agentic_layer.assistant.swarm.model_policy import AVAILABLE_MODELS, effective_model_id


# ── registry ─────────────────────────────────────────────────────────────────
def test_registry_loads_four_workflows_twelve_agents() -> None:
    reg = registry.reload_registry()
    assert reg.master.system_prompt and reg.master.model == "deepseek-v4-pro"
    assert [w.name for w in reg.workflows] == [
        "knowledge_discovery", "market_research", "techno_economic", "synthesis_reporting",
    ]
    assert len(reg.all_agents()) == 12
    for w in reg.workflows:
        assert w.description and w.system_prompt and len(w.agents) == 3


def test_every_agent_has_prompt_tools_and_valid_tool_names() -> None:
    valid = set(get_args(ToolName)) - {"final"}
    for agent in registry.reload_registry().all_agents():
        assert agent.label and agent.description and agent.system_prompt
        assert agent.tools, f"{agent.name} has no tools"
        assert set(agent.tools) <= valid, f"{agent.name} references unknown tools: {set(agent.tools) - valid}"
        assert agent.complexity_default in {"normal", "high"}


def test_catalogs_shape() -> None:
    wf = registry.workflow_catalog()
    assert {w["name"] for w in wf} >= {"knowledge_discovery", "techno_economic"}
    ag = registry.agent_catalog()
    names = {a["name"] for a in ag}
    assert {"kg_search_analyst", "asset_sim_engineer", "report_writer"} <= names
    rw = next(a for a in ag if a["name"] == "report_writer")
    assert rw["default_model"] == "claude-opus-4-8" and rw["complexity_default"] == "high"


# ── overrides ────────────────────────────────────────────────────────────────
@pytest.fixture
def iso_overrides(monkeypatch, tmp_path):
    monkeypatch.setenv("REOS_AGENT_OVERRIDES_PATH", str(tmp_path / "ov.json"))
    return tmp_path


def test_overrides_roundtrip(iso_overrides) -> None:
    assert agent_overrides.get_overrides() == {}
    assert agent_overrides.set_override("financial_analyst", "claude-opus-4-8") is True
    assert agent_overrides.get_override("financial_analyst") == "claude-opus-4-8"
    assert agent_overrides.clear_override("financial_analyst") is True
    assert agent_overrides.get_override("financial_analyst") is None
    assert agent_overrides.set_override("x", "") is False  # empty model rejected


# ── model policy (the dynamic selection) ─────────────────────────────────────
def test_policy_default_is_deepseek_v4_pro(iso_overrides) -> None:
    reg = registry.reload_registry()
    kg = reg.agent("kg_search_analyst")
    assert effective_model_id(kg, "normal") == "deepseek-v4-pro"


def test_policy_escalates_to_opus_on_high_complexity(iso_overrides) -> None:
    reg = registry.reload_registry()
    kg = reg.agent("kg_search_analyst")  # normal-default agent
    assert effective_model_id(kg, "high") == "claude-opus-4-8"


def test_policy_high_default_agent_always_opus(iso_overrides) -> None:
    reg = registry.reload_registry()
    rw = reg.agent("report_writer")  # complexity_default = high
    assert effective_model_id(rw, "normal") == "claude-opus-4-8"


def test_policy_override_wins(iso_overrides) -> None:
    reg = registry.reload_registry()
    kg = reg.agent("kg_search_analyst")
    agent_overrides.set_override("kg_search_analyst", "claude-sonnet-4-6")
    assert effective_model_id(kg, "high") == "claude-sonnet-4-6"  # override beats complexity


def test_policy_auto_override_falls_through(iso_overrides) -> None:
    reg = registry.reload_registry()
    kg = reg.agent("kg_search_analyst")
    assert effective_model_id(kg, "normal", override="auto") == "deepseek-v4-pro"


def test_available_models_excludes_fable() -> None:
    assert "claude-fable-5" not in AVAILABLE_MODELS
    assert "deepseek-v4-pro" in AVAILABLE_MODELS and "claude-opus-4-8" in AVAILABLE_MODELS


# ── model tiers (no Fable; build-by-id routing) ──────────────────────────────
def test_tiers_drop_fable() -> None:
    ids = set(model_tiers.active_tiers().values())
    assert "claude-fable-5" not in ids
    assert model_tiers.tier_model_id("synthesis") == "claude-opus-4-8"
    assert model_tiers.tier_model_id("planner") == "deepseek-v4-pro"
    assert model_tiers.tier_model_id("high") == "claude-opus-4-8"


def test_build_model_by_id_routes_by_prefix(monkeypatch) -> None:
    seen: dict[str, str] = {}
    monkeypatch.setattr(
        "src.agentic_layer.claude_provider.build_deepseek_model",
        lambda *, model, temperature, role: seen.setdefault("id", f"ds:{model}"),
        raising=False,
    )
    monkeypatch.setattr(
        "src.agentic_layer.claude_provider.build_claude_chat_model",
        lambda *, model, temperature: f"cl:{model}",
        raising=False,
    )
    assert model_tiers.build_model_by_id("deepseek-v4-pro").model == "ds:deepseek-v4-pro"
    assert model_tiers.build_model_by_id("claude-opus-4-8").model == "cl:claude-opus-4-8"
