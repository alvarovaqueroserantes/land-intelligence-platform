"""Tests for the Model Router (M1) + the DeepSeek provider seam.

Hermetic: no live LLM calls. The DeepSeek base_url routing is verified with a
fake httpx client; router resolution uses inline configs; model construction
runs in testing mode so the Claude path builds without keys.
"""

from __future__ import annotations

import pytest
from langchain_core.messages import HumanMessage

from src.agentic_layer import claude_provider as cp
from src.agentic_layer.model_router import (
    CascadingChatModel,
    ModelRouter,
    ModelSpec,
    RoleRateLimiter,
    default_accept,
    get_model_router,
    reset_model_router,
)

_INLINE_CONFIG = {
    "version": 1,
    "cascade_enabled": False,
    "tiers": {
        "t1_extract": {
            "candidates": [
                {
                    "provider": "deepseek",
                    "id": "deepseek-chat",
                    "in_per_mtok": 0.28,
                    "out_per_mtok": 0.42,
                    "rpm": 60,
                },
                {
                    "provider": "claude",
                    "id": "claude-haiku-4-5",
                    "in_per_mtok": 1.0,
                    "out_per_mtok": 5.0,
                    "rpm": 50,
                },
            ]
        },
        "t3_premium": {
            "candidates": [
                {
                    "provider": "claude",
                    "id": "claude-opus-4-8",
                    "in_per_mtok": 15.0,
                    "out_per_mtok": 75.0,
                    "rpm": 20,
                },
            ]
        },
    },
    "roles": {"qualify": "t1_extract", "debate": "t3_premium"},
    "default_tier": "t1_extract",
}


# ─────────────────────────────────────────────────────────────────────────
# DeepSeek provider seam
# ─────────────────────────────────────────────────────────────────────────
def test_build_deepseek_model_requires_key(monkeypatch):
    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
    with pytest.raises(RuntimeError, match="DEEPSEEK_API_KEY"):
        cp.build_deepseek_model(model="deepseek-chat")


def test_build_deepseek_model_targets_deepseek(monkeypatch):
    monkeypatch.setenv("DEEPSEEK_API_KEY", "sk-deepseek-test")
    model = cp.build_deepseek_model(model="deepseek-chat", role="qualify")
    assert isinstance(model, cp.OpenAICompatChatModel)
    assert model.provider == "deepseek"
    assert model._adapter.base_url == cp.DEEPSEEK_BASE_URL
    assert model._adapter.provider == "deepseek"
    assert model._adapter.model == "deepseek-chat"


class _FakeResp:
    status_code = 200
    text = "ok"

    def json(self):
        return {"choices": [{"message": {"content": "hello from deepseek"}}]}


class _FakeClient:
    last_url: str | None = None
    last_headers: dict | None = None

    def __init__(self, *a, **k):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def post(self, url, headers=None, json=None):
        _FakeClient.last_url = url
        _FakeClient.last_headers = headers
        return _FakeResp()


def test_openai_adapter_base_url_override_routes_to_deepseek(monkeypatch):
    monkeypatch.setenv("REOS_TESTING_MODE", "0")  # avoid the Ollama hijack
    monkeypatch.setattr(cp.httpx, "Client", _FakeClient)
    adapter = cp._OpenAIChatAdapter(
        model="deepseek-chat",
        temperature=0.0,
        role="qualify",
        base_url="https://api.deepseek.com/v1",
        api_key="sk-deepseek-test",
        provider="deepseek",
    )
    out = adapter.invoke([HumanMessage(content="hi")])
    assert out.content == "hello from deepseek"
    assert _FakeClient.last_url == "https://api.deepseek.com/v1/chat/completions"
    assert _FakeClient.last_headers["Authorization"] == "Bearer sk-deepseek-test"


# ─────────────────────────────────────────────────────────────────────────
# Router resolution
# ─────────────────────────────────────────────────────────────────────────
def test_router_maps_role_to_tier_primary():
    router = ModelRouter(config=_INLINE_CONFIG)
    assert router.tier_for_role("qualify") == "t1_extract"
    assert router.tier_for_role("debate") == "t3_premium"
    assert router.tier_for_role("unmapped_role") == "t1_extract"  # default tier
    primary = router.for_role("qualify")
    assert (primary.provider, primary.id) == ("deepseek", "deepseek-chat")
    assert router.for_role("debate").provider == "claude"


def test_router_chain_is_cheap_to_premium():
    router = ModelRouter(config=_INLINE_CONFIG)
    chain = router.chain_for_role("qualify")
    assert [s.provider for s in chain] == ["deepseek", "claude"]
    assert [s.id for s in chain] == ["deepseek-chat", "claude-haiku-4-5"]


def test_router_real_yaml_parses_and_reserves_premium_for_tribunal():
    reset_model_router()
    router = get_model_router()  # loads config/model_router.yaml
    assert router.for_role("qualify").provider == "deepseek"
    assert router.tier_for_role("debate") == "t3_premium"
    assert router.for_role("debate").provider == "claude"
    reset_model_router()


# ─────────────────────────────────────────────────────────────────────────
# Build + graceful degradation
# ─────────────────────────────────────────────────────────────────────────
def test_build_for_role_degrades_to_claude_without_deepseek_key(monkeypatch):
    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
    monkeypatch.setenv("REOS_TESTING_MODE", "1")  # Claude path builds keylessly
    router = ModelRouter(config=_INLINE_CONFIG)
    model = router.build_for_role("qualify")
    assert isinstance(model, cp.FallbackChatModel)  # degraded to the claude candidate


def test_build_for_role_uses_deepseek_when_key_present(monkeypatch):
    monkeypatch.setenv("DEEPSEEK_API_KEY", "sk-deepseek-test")
    monkeypatch.setenv("REOS_TESTING_MODE", "1")
    router = ModelRouter(config=_INLINE_CONFIG)
    model = router.build_for_role("qualify")
    assert isinstance(model, cp.OpenAICompatChatModel)
    assert model.provider == "deepseek"


def test_build_for_role_cascade_wraps_all_candidates(monkeypatch):
    monkeypatch.setenv("DEEPSEEK_API_KEY", "sk-deepseek-test")
    monkeypatch.setenv("REOS_TESTING_MODE", "1")
    router = ModelRouter(config=_INLINE_CONFIG)
    model = router.build_for_role("qualify", cascade=True)
    assert isinstance(model, CascadingChatModel)
    assert len(model._candidates) == 2


# ─────────────────────────────────────────────────────────────────────────
# Cascade escalation
# ─────────────────────────────────────────────────────────────────────────
class _StubModel:
    def __init__(self, text):
        self._text = text
        self.calls = 0

    def invoke(self, messages):
        from langchain_core.messages import AIMessage

        self.calls += 1
        return AIMessage(content=self._text)


def _spec(provider, id_):
    return ModelSpec(provider=provider, id=id_)


def test_cascade_escalates_on_rejected_response():
    cheap = _StubModel("")  # rejected by default_accept (empty)
    premium = _StubModel("solid answer")
    casc = CascadingChatModel(
        candidates=[
            (_spec("deepseek", "deepseek-chat"), cheap),
            (_spec("claude", "opus"), premium),
        ],
        role="qualify",
        accept=default_accept,
    )
    out = casc.invoke([HumanMessage(content="q")])
    assert out.content == "solid answer"
    assert cheap.calls == 1 and premium.calls == 1


def test_cascade_stops_at_first_accepted():
    cheap = _StubModel("good enough")
    premium = _StubModel("premium")
    casc = CascadingChatModel(
        candidates=[
            (_spec("deepseek", "deepseek-chat"), cheap),
            (_spec("claude", "opus"), premium),
        ],
        role="qualify",
        accept=default_accept,
    )
    out = casc.invoke([HumanMessage(content="q")])
    assert out.content == "good enough"
    assert cheap.calls == 1 and premium.calls == 0


# ─────────────────────────────────────────────────────────────────────────
# Rate limiter
# ─────────────────────────────────────────────────────────────────────────
def test_rate_limiter_window():
    t = [0.0]
    rl = RoleRateLimiter(2, clock=lambda: t[0], sleep=lambda s: None)
    assert rl.try_acquire() is True
    assert rl.try_acquire() is True
    assert rl.try_acquire() is False  # 3rd within the window
    t[0] = 61.0
    assert rl.try_acquire() is True  # window slid past 60s


def test_rate_limiter_unlimited_when_zero():
    rl = RoleRateLimiter(0)
    assert all(rl.try_acquire() for _ in range(200))


# ─────────────────────────────────────────────────────────────────────────
# Existing Claude roles unchanged (regression)
# ─────────────────────────────────────────────────────────────────────────
def test_claude_role_builders_unchanged(monkeypatch):
    monkeypatch.setenv("REOS_TESTING_MODE", "1")
    model = cp.build_reasoning_model()
    assert isinstance(model, cp.FallbackChatModel)
    assert model.role == cp.DEFAULT_REASONING_MODEL
