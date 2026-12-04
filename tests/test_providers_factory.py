"""Phase 1A — build_provider resolution.

Hermetic: no network. `available()` only checks env keys (no SDK/import needed),
so we drive selection purely with monkeypatched keys.
"""

from __future__ import annotations

import pytest

from src.agentic_layer.providers.anthropic_provider import AnthropicProvider
from src.agentic_layer.providers.base import ProviderUnavailable
from src.agentic_layer.providers.config import models_for, resolve_role_to_tier
from src.agentic_layer.providers.deepseek_provider import DeepSeekProvider
from src.agentic_layer.providers.factory import build_provider
from src.agentic_layer.providers.openai_provider import OpenAIProvider

_ALL_KEYS = [
    "CLAUDE_API_KEY",
    "ANTHROPIC_API_KEY",
    "OPENAI_API_KEY",
    "OPEN_AI_API_KEY",
    "DEEPSEEK_API_KEY",
    "REOS_AI_PROVIDER",
    "REOS_LLM_CASSETTE_MODE",
]


@pytest.fixture(autouse=True)
def _clean_keys(monkeypatch):
    for key in _ALL_KEYS:
        monkeypatch.delenv(key, raising=False)
    yield


# ── auto order by key presence ────────────────────────────────────────────────
def test_auto_prefers_deepseek_when_all_keys_present(monkeypatch):
    # DeepSeek is the platform default now (auto order = deepseek-first).
    monkeypatch.delenv("REOS_AI_PROVIDER", raising=False)
    monkeypatch.setenv("CLAUDE_API_KEY", "k")
    monkeypatch.setenv("OPENAI_API_KEY", "k")
    monkeypatch.setenv("DEEPSEEK_API_KEY", "k")
    provider = build_provider(role="qualify")
    assert isinstance(provider, DeepSeekProvider)
    assert provider.name == "deepseek"


def test_explicit_anthropic_wins_over_default(monkeypatch):
    # The swap knob: REOS_AI_PROVIDER=anthropic routes everything to Claude.
    monkeypatch.setenv("REOS_AI_PROVIDER", "anthropic")
    monkeypatch.setenv("CLAUDE_API_KEY", "k")
    monkeypatch.setenv("DEEPSEEK_API_KEY", "k")
    provider = build_provider(role="qualify")
    assert isinstance(provider, AnthropicProvider)
    assert provider.name == "anthropic"


def test_auto_degrades_to_openai_when_only_openai_key(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "k")
    provider = build_provider(role="qualify")
    assert isinstance(provider, OpenAIProvider)
    assert provider.name == "openai"


def test_auto_degrades_to_deepseek_when_only_deepseek_key(monkeypatch):
    monkeypatch.setenv("DEEPSEEK_API_KEY", "k")
    provider = build_provider(role="qualify")
    assert isinstance(provider, DeepSeekProvider)
    assert provider.name == "deepseek"


# ── explicit provider wins ────────────────────────────────────────────────────
def test_explicit_provider_wins_over_auto_order(monkeypatch):
    monkeypatch.setenv("CLAUDE_API_KEY", "k")
    monkeypatch.setenv("DEEPSEEK_API_KEY", "k")
    provider = build_provider(role="qualify", provider="deepseek")
    assert isinstance(provider, DeepSeekProvider)


def test_env_ai_provider_respected(monkeypatch):
    monkeypatch.setenv("CLAUDE_API_KEY", "k")
    monkeypatch.setenv("DEEPSEEK_API_KEY", "k")
    monkeypatch.setenv("REOS_AI_PROVIDER", "deepseek")
    provider = build_provider(role="qualify")
    assert isinstance(provider, DeepSeekProvider)


def test_explicit_provider_degrades_when_its_key_missing(monkeypatch):
    # ask for deepseek explicitly but only claude is configured → degrade to claude
    monkeypatch.setenv("CLAUDE_API_KEY", "k")
    provider = build_provider(role="qualify", provider="deepseek")
    assert isinstance(provider, AnthropicProvider)


# ── role → tier → model ───────────────────────────────────────────────────────
@pytest.mark.parametrize(
    "role",
    [
        # router
        "t1_extract", "t2_reason", "t3_premium", "qualify", "debate", "narrative", "critic",
        "type_detection", "evidence_parse", "enrich", "discover", "resolve", "estimate", "expert_draft",
        # assistant
        "planner", "reason", "fast", "high", "synthesis",
        # claude
        "model", "reasoning", "supervisor", "vlm", "utility",
        # landintel
        "triage", "graphrag", "polyglot", "scout", "specialist_reasoning",
    ],
)
def test_role_to_tier_to_model_for_every_legacy_role(monkeypatch, role):
    monkeypatch.setenv("CLAUDE_API_KEY", "k")
    provider = build_provider(role=role)
    assert isinstance(provider, AnthropicProvider)
    expected_tier = resolve_role_to_tier(role)
    assert provider.model == models_for("anthropic", expected_tier)
    assert provider.role == role


def test_explicit_tier_overrides_role(monkeypatch):
    monkeypatch.setenv("CLAUDE_API_KEY", "k")
    provider = build_provider(role="qualify", tier="high")  # qualify → low, override → high
    assert provider.model == models_for("anthropic", "high")


def test_max_tokens_flows_through(monkeypatch):
    monkeypatch.setenv("CLAUDE_API_KEY", "k")
    provider = build_provider(role="qualify", max_tokens=999)
    assert provider.max_tokens == 999


# ── missing keys → ProviderUnavailable ────────────────────────────────────────
def test_no_keys_raises_provider_unavailable():
    with pytest.raises(ProviderUnavailable):
        build_provider(role="qualify")
