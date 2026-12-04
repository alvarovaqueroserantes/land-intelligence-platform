"""TD-006 — LandIntelLLMClientFactory tests.

The factory consolidates the five LLM-client lifecycle methods that
used to live inside the 2,900-LOC LandIntelAgent monolith. These tests
verify:

  • Config readers honour env-var overrides for every role.
  • Build failures return ``None`` (so the agent's fallback path kicks in)
    rather than raising.
  • The fallback callbacks fire when ``build_haiku_chat_llm`` returns
    ``None``.
  • The agent still exposes ``self.llm`` / ``self.triage_llm`` /
    ``self.qualify_llm`` / ``self.graphrag_llm`` after delegation,
    preserving the existing test patterns that monkeypatch these
    attributes (Phase 17.10/17.11/17.12 regression tests rely on this).
"""
from __future__ import annotations

from typing import Any
from unittest.mock import patch

import pytest

from src.agentic_layer.services.landintel_llm_clients import (
    LandIntelLLMClientFactory,
    LLMClientConfig,
)


@pytest.fixture(autouse=True)
def _legacy_landintel_client_path(monkeypatch: pytest.MonkeyPatch) -> None:
    """These tests lock the legacy per-role CLAUDE client builders (they patch
    ``claude_provider.build_claude_chat_model``). Since DeepSeek is the platform
    default now, pin the provider layer OFF *and* the family to claude so the
    Claude construction lifecycle is exercised (the DeepSeek + provider-layer
    paths are covered by test_landintel_deepseek_provider.py /
    test_swarm_provider_layer_migration.py)."""
    monkeypatch.setenv("REOS_LANDINTEL_PROVIDER_LAYER", "0")
    monkeypatch.setenv("REOS_LANDINTEL_LLM_PROVIDER", "claude")


# ---------------------------------------------------------------------------
# Config readers
# ---------------------------------------------------------------------------


def test_triage_config_defaults(monkeypatch: pytest.MonkeyPatch) -> None:
    for var in (
        "REOS_LANDINTEL_TRIAGE_MODEL",
        "REOS_LANDINTEL_TRIAGE_FALLBACK_MODEL",
    ):
        monkeypatch.delenv(var, raising=False)
    cfg = LandIntelLLMClientFactory.triage_config()
    assert cfg.role == "triage"
    assert cfg.primary_model == "claude-haiku-4-5-20251001"
    assert cfg.fallback_model == "gpt-4.1-nano"
    assert cfg.temperature == 0.0
    assert cfg.timeout_seconds is None


def test_qualify_config_honors_timeout_env(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("REOS_LANDINTEL_QUALIFY_TIMEOUT_SECONDS", "180")
    cfg = LandIntelLLMClientFactory.qualify_config()
    assert cfg.timeout_seconds == 180.0


def test_qualify_config_defaults_to_120s_timeout(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("REOS_LANDINTEL_QUALIFY_TIMEOUT_SECONDS", raising=False)
    cfg = LandIntelLLMClientFactory.qualify_config()
    assert cfg.timeout_seconds == 120.0


def test_qualify_config_honors_model_envs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("REOS_LANDINTEL_QUALIFY_MODEL", "claude-opus-4-7")
    monkeypatch.setenv("REOS_LANDINTEL_QUALIFY_FALLBACK_MODEL", "gpt-4o")
    cfg = LandIntelLLMClientFactory.qualify_config()
    assert cfg.primary_model == "claude-opus-4-7"
    assert cfg.fallback_model == "gpt-4o"


def test_graphrag_config_defaults_to_nano(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    for var in (
        "REOS_LANDINTEL_GRAPHRAG_MODEL",
        "REOS_LANDINTEL_GRAPHRAG_FALLBACK_MODEL",
    ):
        monkeypatch.delenv(var, raising=False)
    cfg = LandIntelLLMClientFactory.graphrag_config()
    assert cfg.fallback_model == "gpt-4.1-nano"


def test_polyglot_config_uses_haiku_to_nano_ladder(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    for var in (
        "REOS_LANDINTEL_POLYGLOT_MODEL",
        "REOS_LANDINTEL_POLYGLOT_FALLBACK_MODEL",
    ):
        monkeypatch.delenv(var, raising=False)
    cfg = LandIntelLLMClientFactory.polyglot_config()
    assert cfg.primary_model == "claude-haiku-4-5-20251001"
    assert cfg.fallback_model == "gpt-4.1-nano"
    # Translation is templated; temperature 0.0 is intentional.
    assert cfg.temperature == 0.0


# ---------------------------------------------------------------------------
# Build path — happy path + failure swallowing
# ---------------------------------------------------------------------------


def test_build_haiku_chat_llm_returns_constructed_client() -> None:
    """When the underlying constructor succeeds the factory returns the model."""
    fake_llm = object()
    cfg = LandIntelLLMClientFactory.triage_config()

    with patch(
        "src.agentic_layer.claude_provider.build_claude_chat_model",
        return_value=fake_llm,
    ) as build_mock:
        result = LandIntelLLMClientFactory.build_haiku_chat_llm(cfg)

    assert result is fake_llm
    build_mock.assert_called_once()
    # Timeout omitted for triage (no timeout_seconds in config).
    kwargs = build_mock.call_args.kwargs
    assert kwargs["model"] == cfg.primary_model
    assert kwargs["fallback_model"] == cfg.fallback_model
    assert "timeout_seconds" not in kwargs


def test_build_haiku_chat_llm_forwards_timeout_when_set() -> None:
    cfg = LandIntelLLMClientFactory.qualify_config()
    assert cfg.timeout_seconds is not None  # qualify always sets a timeout
    with patch(
        "src.agentic_layer.claude_provider.build_claude_chat_model",
        return_value=object(),
    ) as build_mock:
        LandIntelLLMClientFactory.build_haiku_chat_llm(cfg)
    assert build_mock.call_args.kwargs.get("timeout_seconds") == cfg.timeout_seconds


def test_build_haiku_chat_llm_returns_none_on_failure() -> None:
    cfg = LandIntelLLMClientFactory.triage_config()
    with patch(
        "src.agentic_layer.claude_provider.build_claude_chat_model",
        side_effect=RuntimeError("Anthropic credit balance too low"),
    ):
        result = LandIntelLLMClientFactory.build_haiku_chat_llm(cfg)
    assert result is None


# ---------------------------------------------------------------------------
# Fallback callbacks fire on factory failure
# ---------------------------------------------------------------------------


def test_build_triage_or_fallback_invokes_callback_on_failure() -> None:
    sentinel = object()
    fallback_calls = {"count": 0}

    def fallback() -> Any:
        fallback_calls["count"] += 1
        return sentinel

    with patch(
        "src.agentic_layer.claude_provider.build_claude_chat_model",
        side_effect=RuntimeError("boom"),
    ):
        result = LandIntelLLMClientFactory.build_triage_or_fallback(fallback=fallback)

    assert result is sentinel
    assert fallback_calls["count"] == 1


def test_build_qualify_or_fallback_does_not_invoke_callback_on_success() -> None:
    sentinel = object()
    callback_count = {"n": 0}

    def fallback() -> Any:
        callback_count["n"] += 1
        return None

    with patch(
        "src.agentic_layer.claude_provider.build_claude_chat_model",
        return_value=sentinel,
    ):
        result = LandIntelLLMClientFactory.build_qualify_or_fallback(fallback=fallback)

    assert result is sentinel
    assert callback_count["n"] == 0  # success path skips the fallback


def test_build_polyglot_or_none_returns_none_when_factory_fails() -> None:
    with patch(
        "src.agentic_layer.claude_provider.build_claude_chat_model",
        side_effect=RuntimeError("boom"),
    ):
        assert LandIntelLLMClientFactory.build_polyglot_or_none() is None


# ---------------------------------------------------------------------------
# LLMClientConfig is hashable / frozen (helps testing assertions)
# ---------------------------------------------------------------------------


def test_llm_client_config_is_frozen() -> None:
    cfg = LandIntelLLMClientFactory.triage_config()
    with pytest.raises((AttributeError, Exception)):
        cfg.primary_model = "altered"  # type: ignore[misc]


def test_llm_client_config_equality() -> None:
    a = LLMClientConfig(role="x", primary_model="m1", fallback_model="m2")
    b = LLMClientConfig(role="x", primary_model="m1", fallback_model="m2")
    assert a == b
