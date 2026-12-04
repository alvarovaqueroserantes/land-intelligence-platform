"""Regression: discovery stages honour REOS_LANDINTEL_LLM_PROVIDER even under
catalog governance (REOS_CATALOG_GOVERNS_DISCOVERY=1).

The bug: with governance on, `_resolve_llm` routed through the provider layer's
auto order (anthropic→openai→deepseek), which grabbed a present-but-invalid
Claude key and ignored a deliberate DeepSeek choice — aborting every live
discovery pipeline at the first stage. The fix threads the operator's chosen
family into `resolve_provider_for_tier(provider=...)`.
"""
from __future__ import annotations

import pytest

from src.agentic_layer.agents._land_stage_base import LandStageAgent
from src.agentic_layer.providers.anthropic_provider import AnthropicProvider
from src.agentic_layer.providers.deepseek_provider import DeepSeekProvider


class _Stub(LandStageAgent):
    _agent_name = "catalyst_scout"


@pytest.fixture(autouse=True)
def _keys(monkeypatch):
    # Both keys "present" so availability passes; Claude is invalid in reality.
    monkeypatch.setenv("CLAUDE_API_KEY", "sk-ant-invalid")
    monkeypatch.setenv("DEEPSEEK_API_KEY", "sk-deepseek-ok")
    monkeypatch.setenv("REOS_CATALOG_GOVERNS_DISCOVERY", "1")


def _underlying(model):
    return type(getattr(model, "_provider", None))


def test_deepseek_choice_routes_discovery_to_deepseek(monkeypatch):
    monkeypatch.setenv("REOS_LANDINTEL_LLM_PROVIDER", "deepseek")
    stub = _Stub()
    stub.apply_catalog_definition(tier="low", role="", system_prompt=None)
    model = stub._resolve_llm(lambda: "LEGACY")
    assert model != "LEGACY"  # governance path taken, not the legacy fallback
    assert _underlying(model) is DeepSeekProvider


def test_claude_choice_still_routes_to_anthropic(monkeypatch):
    monkeypatch.setenv("REOS_LANDINTEL_LLM_PROVIDER", "claude")
    stub = _Stub()
    stub.apply_catalog_definition(tier="low", role="", system_prompt=None)
    model = stub._resolve_llm(lambda: "LEGACY")
    assert _underlying(model) is AnthropicProvider


def test_governance_off_uses_legacy_builder(monkeypatch):
    monkeypatch.setenv("REOS_CATALOG_GOVERNS_DISCOVERY", "0")
    monkeypatch.setenv("REOS_LANDINTEL_LLM_PROVIDER", "deepseek")
    stub = _Stub()
    stub.apply_catalog_definition(tier="low", role="", system_prompt=None)
    assert stub._resolve_llm(lambda: "LEGACY") == "LEGACY"
