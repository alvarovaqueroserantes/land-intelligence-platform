"""P9.B-fix · I1 — qualify LLM max_tokens ceiling tests.

Run ``20260603T063844Z`` (the first Google-Places-primary Example Site sweep)
failed when every qualify batch hit a ``max_tokens`` stop reason on
Sonnet 4.6 — the structured ``BatchQualificationResult`` schema is
verbose (per-candidate reasoning + tier + provenance) and the default
``REOS_LLM_MAX_TOKENS=4096`` could not absorb a 25-candidate batch.
The output-parser then raised a Pydantic ``ValidationError`` and the
candidates fell through to the deterministic floor — the same silent
degradation pattern G1 fixed for the Scout.

This test pins three invariants on ``build_qualify_or_fallback``:

  1. The builder temporarily sets ``REOS_LLM_MAX_TOKENS=16384``
  2. ``REOS_LANDINTEL_QUALIFY_MAX_TOKENS`` overrides the default
  3. The operator's env value is restored after the build
"""
from __future__ import annotations

import os

import pytest

from src.agentic_layer.services.landintel_llm_clients import (
    LandIntelLLMClientFactory,
)


def test_qualify_builder_sets_high_max_tokens(monkeypatch):
    """I1 — the builder must temporarily set REOS_LLM_MAX_TOKENS to
    16 384 so the structured-output qualify batch finishes cleanly
    instead of truncating to 4096 and raising ValidationError."""
    operator_value = "4096"
    monkeypatch.setenv("REOS_LLM_MAX_TOKENS", operator_value)
    monkeypatch.delenv("REOS_LANDINTEL_QUALIFY_MAX_TOKENS", raising=False)

    seen_max_tokens: list[str | None] = []

    def fake_builder(**kwargs):
        # Read what the env says AT BUILD TIME — that's what
        # build_claude_chat_model would consume.
        seen_max_tokens.append(os.environ.get("REOS_LLM_MAX_TOKENS"))
        return object()  # any non-None to short-circuit the fallback

    def fallback():  # pragma: no cover — should not run when builder returns a value
        raise AssertionError("fallback should not be invoked when builder returns a value")

    LandIntelLLMClientFactory.build_qualify_or_fallback(
        fallback=fallback, builder=fake_builder
    )

    # During the build, the env had 16384 (the I1 default).
    assert seen_max_tokens == ["16384"]
    # After the build, the operator's value is restored.
    assert os.environ.get("REOS_LLM_MAX_TOKENS") == operator_value


def test_qualify_builder_respects_env_override(monkeypatch):
    """If the operator pins REOS_LANDINTEL_QUALIFY_MAX_TOKENS, that wins
    over the 16 384 default."""
    monkeypatch.setenv("REOS_LANDINTEL_QUALIFY_MAX_TOKENS", "32000")
    monkeypatch.delenv("REOS_LLM_MAX_TOKENS", raising=False)

    seen: list[str | None] = []

    def fake_builder(**kwargs):
        seen.append(os.environ.get("REOS_LLM_MAX_TOKENS"))
        return object()

    LandIntelLLMClientFactory.build_qualify_or_fallback(
        fallback=lambda: None, builder=fake_builder
    )
    assert seen == ["32000"]


def test_qualify_builder_restores_unset_env_after_build(monkeypatch):
    """When the operator had no REOS_LLM_MAX_TOKENS set at all, the
    builder must POP the env var on exit so other roles fall back to
    their own defaults — not be pinned at 16384 for the rest of the
    process lifetime."""
    monkeypatch.delenv("REOS_LLM_MAX_TOKENS", raising=False)
    monkeypatch.delenv("REOS_LANDINTEL_QUALIFY_MAX_TOKENS", raising=False)

    def fake_builder(**kwargs):
        # Inside the build, the env IS set
        assert os.environ.get("REOS_LLM_MAX_TOKENS") == "16384"
        return object()

    LandIntelLLMClientFactory.build_qualify_or_fallback(
        fallback=lambda: None, builder=fake_builder
    )
    # After the build, the env is back to unset (not pinned at 16384)
    assert "REOS_LLM_MAX_TOKENS" not in os.environ


def test_qualify_builder_falls_back_when_builder_returns_none(monkeypatch):
    """When the builder returns None (key absent / construction failed),
    the fallback callable is invoked and its return value is propagated.
    This preserves the legacy ``build_qualify_or_fallback`` contract."""
    monkeypatch.delenv("REOS_LLM_MAX_TOKENS", raising=False)
    sentinel = object()

    def fake_builder(**kwargs):
        return None

    result = LandIntelLLMClientFactory.build_qualify_or_fallback(
        fallback=lambda: sentinel, builder=fake_builder
    )
    assert result is sentinel
    # And the env must not be polluted by the failed build.
    assert "REOS_LLM_MAX_TOKENS" not in os.environ
