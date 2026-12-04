from __future__ import annotations

import pytest

import src.agentic_layer.claude_provider as claude_provider
from src.agentic_layer.claude_provider import build_claude_chat_model, build_provider_status_payload


def test_openai_key_is_not_used_when_fallback_is_disabled(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("REOS_TESTING_MODE", raising=False)
    monkeypatch.delenv("CLAUDE_API_KEY", raising=False)
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-openai")
    monkeypatch.delenv("OPEN_AI_API_KEY", raising=False)
    monkeypatch.delenv("REOS_LLM_FALLBACK_ENABLED", raising=False)
    monkeypatch.setattr(claude_provider, "read_provider_status", lambda: None)

    status = build_provider_status_payload()

    assert status["activeProvider"] == "none"
    assert status["openaiConfigured"] is True
    assert status["openaiFallbackEnabled"] is False
    assert status["status"] == "error"
    assert "OpenAI fallback is disabled" in status["message"]


def test_openai_fallback_requires_explicit_opt_in(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("REOS_TESTING_MODE", raising=False)
    monkeypatch.setenv("CLAUDE_API_KEY", "sk-ant-test")
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-openai")
    monkeypatch.delenv("OPEN_AI_API_KEY", raising=False)
    monkeypatch.delenv("REOS_LLM_FALLBACK_ENABLED", raising=False)

    model = build_claude_chat_model(model="claude-test", temperature=0.0)

    assert model.primary is not None
    assert model.fallback is None


def test_openai_fallback_can_be_enabled_explicitly(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("REOS_TESTING_MODE", raising=False)
    monkeypatch.delenv("CLAUDE_API_KEY", raising=False)
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-openai")
    monkeypatch.delenv("OPEN_AI_API_KEY", raising=False)
    monkeypatch.setenv("REOS_LLM_FALLBACK_ENABLED", "1")
    monkeypatch.setattr(claude_provider, "read_provider_status", lambda: None)

    status = build_provider_status_payload()

    assert status["activeProvider"] == "openai"
    assert status["openaiFallbackEnabled"] is True
    assert status["status"] == "warning"
