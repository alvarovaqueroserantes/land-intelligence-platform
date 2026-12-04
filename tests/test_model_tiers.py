"""Model tiers — the central tier→model map for the Agent Platform.

Locks the researched defaults (planner=Opus 4.8, reason=DeepSeek V4 Pro,
fast=DeepSeek V4 Flash, synthesis=Fable 5), env overrides, provider selection by
model-id prefix, and graceful Claude fallback when the DeepSeek key is missing.
No live API calls — provider builders are monkeypatched.
"""
from __future__ import annotations

import pytest

from src.agentic_layer.assistant import model_tiers


@pytest.fixture(autouse=True)
def _legacy_tier_path(monkeypatch: pytest.MonkeyPatch) -> None:
    """These tests lock the legacy id-centric ``build_model_by_id`` tier path.
    The unified provider layer is default-ON now, so pin REOS_SWARM_PROVIDER_LAYER
    off here (the provider-layer path is covered by
    ``test_swarm_provider_layer_migration.py``)."""
    monkeypatch.setenv("REOS_SWARM_PROVIDER_LAYER", "0")


def test_default_tier_ids() -> None:
    t = model_tiers.active_tiers()
    assert t["planner"] == "deepseek-v4-pro"   # routing on DeepSeek (no Fable)
    assert t["reason"] == "deepseek-v4-pro"
    assert t["fast"] == "deepseek-v4-flash"
    assert t["synthesis"] == "claude-opus-4-8"  # synthesis on Opus (Fable removed)


def test_env_override(monkeypatch) -> None:
    monkeypatch.setenv("REOS_ASSISTANT_SYNTHESIS_MODEL", "claude-opus-4-8")
    assert model_tiers.tier_model_id("synthesis") == "claude-opus-4-8"


def test_build_tier_routes_to_provider_by_id(monkeypatch) -> None:
    seen: dict[str, str] = {}

    def fake_claude(*, model, temperature):
        seen["claude"] = model
        return f"claude::{model}"

    def fake_deepseek(*, model, temperature, role):
        seen["deepseek"] = model
        return f"deepseek::{model}"

    monkeypatch.setattr("src.agentic_layer.claude_provider.build_claude_chat_model", fake_claude, raising=False)
    monkeypatch.setattr("src.agentic_layer.claude_provider.build_deepseek_model", fake_deepseek, raising=False)

    syn = model_tiers.build_tier_model("synthesis")
    assert syn.model == "claude::claude-opus-4-8" and "Opus 4.8" in syn.label
    rea = model_tiers.build_tier_model("reason")
    assert rea.model == "deepseek::deepseek-v4-pro" and "DeepSeek" in rea.label


def test_deepseek_tier_falls_back_to_claude_when_key_missing(monkeypatch) -> None:
    def boom(*, model, temperature, role):
        raise RuntimeError("DEEPSEEK_API_KEY missing")

    captured: dict[str, str] = {}

    def fake_claude(*, model, temperature):
        captured["model"] = model
        return f"claude::{model}"

    monkeypatch.setattr("src.agentic_layer.claude_provider.build_deepseek_model", boom, raising=False)
    monkeypatch.setattr("src.agentic_layer.claude_provider.build_claude_chat_model", fake_claude, raising=False)

    tm = model_tiers.build_tier_model("reason")
    assert tm.model == "claude::claude-opus-4-8"  # graceful Claude fallback
    assert tm.model_id == "claude-opus-4-8"


def test_fable5_is_temperature_free() -> None:
    from src.agentic_layer.claude_provider import _NO_TEMPERATURE_MODELS

    assert "claude-fable-5" in _NO_TEMPERATURE_MODELS


@pytest.mark.parametrize(
    "tier,provider,expect_id",
    [
        ("premium", "auto", "deepseek-v4-pro"),     # planner tier → DeepSeek (no Fable era)
        ("synthesis", "auto", "claude-opus-4-8"),   # synthesis → Opus (Fable removed)
        ("reason", "auto", "deepseek-v4-pro"),
        ("reason", "deepseek", "deepseek-v4-pro"),
        ("premium", "deepseek", "deepseek-v4-pro"),  # provider override forces DeepSeek
    ],
)
def test_build_specialist_model_tiering(monkeypatch, tier, provider, expect_id) -> None:
    seen: dict[str, str] = {}

    def fake_claude(*, model, temperature):
        seen["id"] = model
        return f"claude::{model}"

    def fake_deepseek(*, model, temperature, role):
        seen["id"] = model
        return f"deepseek::{model}"

    monkeypatch.setattr("src.agentic_layer.claude_provider.build_claude_chat_model", fake_claude, raising=False)
    monkeypatch.setattr("src.agentic_layer.claude_provider.build_deepseek_model", fake_deepseek, raising=False)

    from src.agentic_layer.assistant.specialists import build_specialist_model

    build_specialist_model(tier, provider)
    assert seen["id"] == expect_id


def test_tiers_are_authoritative_no_silent_downgrade(monkeypatch) -> None:
    """The provider toggle must NOT downgrade workers — `auto`/`claude` both use the
    configured reason tier (DeepSeek V4 Pro); the best models are the default."""
    seen: dict[str, str] = {}
    monkeypatch.setattr(
        "src.agentic_layer.claude_provider.build_deepseek_model",
        lambda *, model, temperature, role: seen.setdefault("id", model),
        raising=False,
    )
    from src.agentic_layer.assistant.specialists import build_specialist_model

    build_specialist_model("reason", "claude")
    assert seen["id"] == "deepseek-v4-pro"
