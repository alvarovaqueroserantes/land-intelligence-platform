"""Phase 1B — LangGraph Tribunal migration onto the unified provider layer.

The role builders route through `build_provider(role=...).as_chat_model()` when
`REOS_TRIBUNAL_PROVIDER_LAYER=1`, else the legacy `claude_provider.build_*_model`.
Default OFF ⇒ byte-identical legacy behaviour. A provider-layer error falls back
to the legacy builder. These tests exercise the ROUTING hermetically (no live LLM
— the builders + provider layer are stubbed).
"""
from __future__ import annotations

import pytest

from src.agentic_layer.graph.tools import llm_factory


@pytest.fixture(autouse=True)
def _keys_available(monkeypatch):
    # Pretend a provider key is configured so the None-gate doesn't short-circuit.
    monkeypatch.setattr(llm_factory, "is_llm_available", lambda: True)


def test_flag_off_uses_legacy_builder(monkeypatch):
    monkeypatch.setenv("REOS_TRIBUNAL_PROVIDER_LAYER", "0")  # default is now ON; pin off for legacy
    monkeypatch.setattr(llm_factory, "build_reasoning_model", lambda **k: ("legacy", k))
    monkeypatch.setattr(
        llm_factory, "_provider_layer_model",
        lambda *a, **k: pytest.fail("provider layer must not be used when flag is off"),
    )
    out = llm_factory.get_reasoning_llm()
    assert out == ("legacy", {"temperature": 0.1})


def test_flag_on_uses_provider_layer(monkeypatch):
    monkeypatch.setenv("REOS_TRIBUNAL_PROVIDER_LAYER", "1")
    monkeypatch.setattr(llm_factory, "build_reasoning_model", lambda **k: "legacy")
    monkeypatch.setattr(
        llm_factory, "_provider_layer_model",
        lambda role, *, temperature: f"provider:{role}:{temperature}",
    )
    assert llm_factory.get_reasoning_llm() == "provider:reasoning:0.1"
    assert llm_factory.get_supervisor_llm() == "provider:supervisor:0.0"
    assert llm_factory.get_narrative_llm() == "provider:narrative:0.2"
    assert llm_factory.get_utility_llm() == "provider:utility:0.0"


def test_debate_threads_temperature_through_provider_layer(monkeypatch):
    monkeypatch.setenv("REOS_TRIBUNAL_PROVIDER_LAYER", "1")
    monkeypatch.setattr(
        llm_factory, "_provider_layer_model",
        lambda role, *, temperature: f"provider:{role}:{temperature}",
    )
    # The ensemble varies debate temperature per run — it must reach the provider.
    assert llm_factory.get_debate_llm(temperature=0.85) == "provider:debate:0.85"
    # Out-of-range clamps, None → default.
    assert llm_factory.get_debate_llm(temperature=None) == "provider:debate:0.15"


def test_flag_on_falls_back_to_legacy_on_provider_error(monkeypatch):
    monkeypatch.setenv("REOS_TRIBUNAL_PROVIDER_LAYER", "1")
    monkeypatch.setattr(llm_factory, "build_debate_model", lambda **k: ("legacy_debate", k))
    # None from the provider-layer helper signals "fall back".
    monkeypatch.setattr(llm_factory, "_provider_layer_model", lambda *a, **k: None)
    out = llm_factory.get_debate_llm(temperature=0.3)
    assert out == ("legacy_debate", {"temperature": 0.3})


def test_no_keys_returns_none_regardless_of_flag(monkeypatch):
    monkeypatch.setenv("REOS_TRIBUNAL_PROVIDER_LAYER", "1")
    monkeypatch.setattr(llm_factory, "is_llm_available", lambda: False)
    assert llm_factory.get_reasoning_llm() is None
    assert llm_factory.get_debate_llm() is None


def test_provider_layer_model_returns_compat_with_content_contract(monkeypatch):
    """The compat model must expose `.invoke(...).content` — the exact surface the
    graph agents consume (e.g. cfo_agent `str(response.content)`)."""
    monkeypatch.setenv("REOS_TRIBUNAL_PROVIDER_LAYER", "1")

    class _FakeTurn:
        text = "verdict text"
        tool_calls: list = []
        stop_reason = "end"
        usage = (1, 1)

    class _FakeProvider:
        role = "debate"
        model = "fake"

        async def run_tools(self, **_):
            return _FakeTurn()

        def as_chat_model(self):
            from src.agentic_layer.providers.compat import LangChainCompat
            return LangChainCompat(self)

    monkeypatch.setattr(
        "src.agentic_layer.providers.factory.build_provider",
        lambda **_: _FakeProvider(),
    )
    model = llm_factory._provider_layer_model("debate", temperature=0.15)
    msg = model.invoke([("system", "you are the CFO"), ("user", "assess")])
    assert str(msg.content) == "verdict text"
