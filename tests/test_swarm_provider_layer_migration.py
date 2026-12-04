"""Phase 1C — swarm / assistant model resolution onto the unified provider layer.

`model_tiers.build_tier_model` routes its tier path through
`build_provider(tier=<canonical>).as_chat_model()` when `REOS_SWARM_PROVIDER_LAYER=1`
(a concrete `REOS_ASSISTANT_<TIER>_MODEL` pin stays legacy), and
`landintel_llm_clients` gains the same flag-gated option (`REOS_LANDINTEL_PROVIDER_LAYER`).
Default OFF ⇒ byte-identical legacy behaviour; a provider-layer error falls back
to the legacy builder. Routing is exercised hermetically (no live LLM).
"""

from __future__ import annotations

import pytest

from src.agentic_layer.assistant import model_tiers
from src.agentic_layer.services import landintel_llm_clients as llc


# ══════════════════════════════════════════════════════════════════════════════
# model_tiers.build_tier_model
# ══════════════════════════════════════════════════════════════════════════════
def test_flag_off_uses_legacy_build_model_by_id(monkeypatch):
    monkeypatch.setenv("REOS_SWARM_PROVIDER_LAYER", "0")  # default is now ON; pin off for legacy
    monkeypatch.setattr(
        model_tiers,
        "build_model_by_id",
        lambda mid, **k: model_tiers.TierModel(model=("legacy", mid), model_id=mid, label="legacy"),
    )
    monkeypatch.setattr(
        model_tiers,
        "_provider_layer_tier_model",
        lambda *a, **k: pytest.fail("provider layer must not be used when the flag is off"),
    )
    tm = model_tiers.build_tier_model("reason")
    assert tm.model == ("legacy", "deepseek-v4-pro")  # legacy tier default id
    assert tm.model_id == "deepseek-v4-pro"


def test_flag_on_uses_provider_layer(monkeypatch):
    monkeypatch.setenv("REOS_SWARM_PROVIDER_LAYER", "1")
    monkeypatch.setattr(
        model_tiers,
        "build_model_by_id",
        lambda *a, **k: pytest.fail("legacy must not be used when the provider layer succeeds"),
    )
    monkeypatch.setattr(
        model_tiers,
        "_provider_layer_tier_model",
        lambda tier, *, temperature: model_tiers.TierModel(
            model=f"prov:{tier}:{temperature}", model_id=f"id-{tier}", label=f"L-{tier}"
        ),
    )
    tm = model_tiers.build_tier_model("reason", temperature=0.2)
    assert tm.model == "prov:reason:0.2"
    assert tm.model_id == "id-reason"
    assert tm.label == "L-reason"


def test_flag_on_falls_back_to_legacy_on_provider_error(monkeypatch):
    monkeypatch.setenv("REOS_SWARM_PROVIDER_LAYER", "1")
    # None from the helper signals "fall back to legacy".
    monkeypatch.setattr(model_tiers, "_provider_layer_tier_model", lambda *a, **k: None)
    monkeypatch.setattr(
        model_tiers,
        "build_model_by_id",
        lambda mid, **k: model_tiers.TierModel(model=("legacy", mid), model_id=mid, label="legacy"),
    )
    tm = model_tiers.build_tier_model("fast")
    assert tm.model == ("legacy", "deepseek-v4-flash")


def test_concrete_env_pin_stays_legacy_even_when_flag_on(monkeypatch):
    monkeypatch.setenv("REOS_SWARM_PROVIDER_LAYER", "1")
    monkeypatch.setenv("REOS_ASSISTANT_REASON_MODEL", "claude-opus-4-8")
    monkeypatch.setattr(
        model_tiers,
        "_provider_layer_tier_model",
        lambda *a, **k: pytest.fail("a pinned concrete model id must stay on the legacy path"),
    )
    monkeypatch.setattr(
        model_tiers,
        "build_model_by_id",
        lambda mid, **k: model_tiers.TierModel(model=("legacy", mid), model_id=mid, label="legacy"),
    )
    tm = model_tiers.build_tier_model("reason")
    assert tm.model_id == "claude-opus-4-8"


def test_provider_layer_tier_model_maps_canonical_tier_and_shape(monkeypatch):
    """The helper maps a model_tiers tier → canonical tier via the alias table and
    returns the preserved `TierModel(model, model_id, label)` shape."""
    monkeypatch.setenv("REOS_SWARM_PROVIDER_LAYER", "1")

    class _FakeProvider:
        name = "anthropic"
        model = "claude-sonnet-4-6"

        def as_chat_model(self):
            return "compat-model"

    captured: dict[str, object] = {}

    def fake_build(*, tier, temperature):
        captured["tier"] = tier
        captured["temperature"] = temperature
        return _FakeProvider()

    monkeypatch.setattr("src.agentic_layer.providers.factory.build_provider", fake_build)

    tm = model_tiers.build_tier_model("reason", temperature=0.1)
    assert captured == {"tier": "medium", "temperature": 0.1}  # reason → medium
    assert tm.model == "compat-model"
    assert tm.model_id == "claude-sonnet-4-6"
    assert "Sonnet" in tm.label

    model_tiers.build_tier_model("fast")
    assert captured["tier"] == "low"  # fast → low

    model_tiers.build_tier_model("synthesis")
    assert captured["tier"] == "high"  # synthesis → high


# ══════════════════════════════════════════════════════════════════════════════
# landintel_llm_clients per-role builders
# ══════════════════════════════════════════════════════════════════════════════
def test_landintel_flag_off_uses_legacy(monkeypatch):
    monkeypatch.delenv("REOS_LANDINTEL_PROVIDER_LAYER", raising=False)
    monkeypatch.setattr(
        llc, "_provider_layer_chat", lambda *a, **k: pytest.fail("must not route when the flag is off")
    )
    out = llc.LandIntelLLMClientFactory.build_haiku_chat_llm(
        llc.LandIntelLLMClientFactory.triage_config(),
        builder=lambda **k: ("legacy", k["model"]),
    )
    assert out[0] == "legacy"


def test_landintel_flag_on_routes_when_no_builder(monkeypatch):
    monkeypatch.setenv("REOS_LANDINTEL_PROVIDER_LAYER", "1")
    monkeypatch.setattr(llc, "_provider_layer_chat", lambda role, temperature: f"prov:{role}:{temperature}")
    out = llc.LandIntelLLMClientFactory.build_haiku_chat_llm(
        llc.LandIntelLLMClientFactory.triage_config()
    )
    assert out == "prov:triage:0.0"  # triage role, temperature 0.0


def test_landintel_injected_builder_stays_legacy_even_flag_on(monkeypatch):
    monkeypatch.setenv("REOS_LANDINTEL_PROVIDER_LAYER", "1")
    monkeypatch.setattr(
        llc, "_provider_layer_chat", lambda *a, **k: pytest.fail("an injected builder must stay legacy")
    )
    out = llc.LandIntelLLMClientFactory.build_haiku_chat_llm(
        llc.LandIntelLLMClientFactory.qualify_config(),
        builder=lambda **k: ("legacy", k["model"]),
    )
    assert out[0] == "legacy"


def test_landintel_provider_layer_chat_builds_via_factory(monkeypatch):
    class _FakeProvider:
        model = "claude-haiku-4-5"

        def as_chat_model(self):
            return "compat"

    captured: dict[str, object] = {}

    def fake_build(*, role, temperature, max_tokens):
        captured.update(role=role, temperature=temperature, max_tokens=max_tokens)
        return _FakeProvider()

    monkeypatch.setattr("src.agentic_layer.providers.factory.build_provider", fake_build)
    monkeypatch.delenv("REOS_LLM_MAX_TOKENS", raising=False)

    out = llc._provider_layer_chat("triage", 0.0)
    assert out == "compat"
    assert captured == {"role": "triage", "temperature": 0.0, "max_tokens": None}


def test_landintel_provider_layer_chat_honours_max_tokens(monkeypatch):
    class _FakeProvider:
        model = "claude-haiku-4-5"

        def as_chat_model(self):
            return "compat"

    captured: dict[str, object] = {}

    def fake_build(*, role, temperature, max_tokens):
        captured["max_tokens"] = max_tokens
        return _FakeProvider()

    monkeypatch.setattr("src.agentic_layer.providers.factory.build_provider", fake_build)
    monkeypatch.setenv("REOS_LLM_MAX_TOKENS", "16384")
    llc._provider_layer_chat("qualify", 0.1)
    assert captured["max_tokens"] == 16384
