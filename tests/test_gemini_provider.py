"""Phase 1F — the additive Gemini provider + its factory registration.

Hermetic: transcript↔Gemini translation + response parsing are pure functions
(no SDK); the ``run_tools`` envelope is exercised with a mocked ``_client``; the
factory / config / key-detection hooks are checked directly. No network, no keys.
"""

from __future__ import annotations

import asyncio
from types import SimpleNamespace

import pytest

from src.agentic_layer.providers.base import reset_rate_limiters
from src.agentic_layer.providers.gemini_provider import (
    GeminiProvider,
    parse_gemini_response,
    toolspecs_to_gemini,
    transcript_to_gemini_contents,
)
from src.agentic_layer.providers.tooling import (
    AssistantMsg,
    ToolCall,
    ToolResult,
    ToolResultsMsg,
    ToolSpec,
    UserMsg,
)
from src.runtime.llm_circuit_breaker import reset_llm_breakers
from src.runtime.llm_telemetry import get_llm_metrics_snapshot, reset_llm_metrics


@pytest.fixture(autouse=True)
def _reset_state():
    reset_llm_breakers()
    reset_llm_metrics()
    reset_rate_limiters()
    yield
    reset_llm_breakers()
    reset_llm_metrics()
    reset_rate_limiters()


# ── translation ───────────────────────────────────────────────────────────────
def test_transcript_translation_roles_and_function_parts():
    transcript = [
        UserMsg(content="find parcels"),
        AssistantMsg(
            text="searching",
            tool_calls=[ToolCall(id="kg_search", name="kg_search", arguments={"q": "x"})],
        ),
        ToolResultsMsg(results=[ToolResult(call_id="kg_search", content="3 parcels")]),
    ]
    contents = transcript_to_gemini_contents(transcript)

    assert contents[0]["role"] == "user"
    assert contents[0]["parts"][0]["text"] == "find parcels"

    assert contents[1]["role"] == "model"  # Gemini uses 'model', not 'assistant'
    assert contents[1]["parts"][0]["text"] == "searching"
    fc = contents[1]["parts"][1]["function_call"]
    assert fc["name"] == "kg_search" and fc["args"] == {"q": "x"}

    assert contents[2]["role"] == "user"
    fr = contents[2]["parts"][0]["function_response"]
    assert fr["name"] == "kg_search" and fr["response"] == {"result": "3 parcels"}


def test_toolspecs_translation_omits_empty_parameters():
    tools = [
        ToolSpec(name="kg_stats", description="stats", input_schema={"type": "object", "properties": {}}),
        ToolSpec(
            name="kg_search",
            description="search",
            input_schema={"type": "object", "properties": {"q": {"type": "string"}}},
        ),
    ]
    out = toolspecs_to_gemini(tools)
    decls = out[0]["function_declarations"]
    stats = next(d for d in decls if d["name"] == "kg_stats")
    search = next(d for d in decls if d["name"] == "kg_search")
    assert "parameters" not in stats  # empty props → Gemini rejects, so omitted
    assert search["parameters"]["properties"]["q"]["type"] == "string"


def test_parse_response_text_toolcalls_and_usage():
    resp = SimpleNamespace(
        candidates=[
            SimpleNamespace(
                finish_reason="STOP",
                content=SimpleNamespace(
                    parts=[
                        SimpleNamespace(text="here you go", function_call=None),
                        SimpleNamespace(
                            text=None,
                            function_call=SimpleNamespace(name="kg_search", args={"q": "region_a"}),
                        ),
                    ]
                ),
            )
        ],
        usage_metadata=SimpleNamespace(prompt_token_count=12, candidates_token_count=5),
    )
    turn = parse_gemini_response(resp)
    assert turn.text == "here you go"
    assert turn.usage == (12, 5)
    assert len(turn.tool_calls) == 1
    assert turn.tool_calls[0].name == "kg_search"
    assert turn.tool_calls[0].arguments == {"q": "region_a"}
    # function name doubles as the neutral id (Gemini has no call ids)
    assert turn.tool_calls[0].id == "kg_search"


# ── run_tools envelope (mocked client) ────────────────────────────────────────
def test_gemini_run_tools_envelope_records_telemetry(monkeypatch):
    provider = GeminiProvider(model="gemini-2.5-flash", role="reason")
    captured: dict[str, object] = {}

    class _FakeModels:
        def generate_content(self, **kwargs):
            captured.update(kwargs)
            return SimpleNamespace(
                candidates=[
                    SimpleNamespace(
                        finish_reason="STOP",
                        content=SimpleNamespace(parts=[SimpleNamespace(text="done", function_call=None)]),
                    )
                ],
                usage_metadata=SimpleNamespace(prompt_token_count=10, candidates_token_count=4),
            )

    monkeypatch.setattr(provider, "_client", lambda: SimpleNamespace(models=_FakeModels()))

    turn = asyncio.run(provider.run_tools(system="sys", transcript=[UserMsg(content="hi")], tools=[]))
    assert turn.text == "done"
    assert turn.usage == (10, 4)
    assert captured["model"] == "gemini-2.5-flash"
    snap = get_llm_metrics_snapshot()
    assert snap["providers"]["gemini:gemini-2.5-flash"]["calls"] == 1
    assert snap["providers"]["gemini:gemini-2.5-flash"]["input_tokens"] == 10


# ── factory / config / key detection ──────────────────────────────────────────
def test_factory_registers_gemini():
    from src.agentic_layer.providers.factory import _AUTO_ORDER, _SUPPORTED

    assert "gemini" in _AUTO_ORDER
    assert "gemini" in _SUPPORTED


def test_config_has_gemini_models():
    from src.agentic_layer.providers.config import available_providers, models_for

    assert "gemini" in available_providers()
    assert models_for("gemini", "medium") == "gemini-2.5-flash"
    assert models_for("gemini", "low") == "gemini-2.5-flash-lite"
    assert models_for("gemini", "high") == "gemini-2.5-pro"


def test_key_detection(monkeypatch):
    for key in ("GOOGLE_GEMINI_API_KEY", "GEMINI_API_KEY"):
        monkeypatch.delenv(key, raising=False)
    provider = GeminiProvider(model="gemini-2.5-flash", role="assistant")
    assert provider.available() is False
    monkeypatch.setenv("GEMINI_API_KEY", "k")
    assert provider.available() is True
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.setenv("GOOGLE_GEMINI_API_KEY", "k2")
    assert provider.available() is True


def test_build_provider_selects_gemini_when_only_gemini_key(monkeypatch):
    for key in (
        "CLAUDE_API_KEY", "ANTHROPIC_API_KEY", "OPENAI_API_KEY", "OPEN_AI_API_KEY",
        "DEEPSEEK_API_KEY", "REOS_AI_PROVIDER", "REOS_LLM_CASSETTE_MODE",
        "GOOGLE_GEMINI_API_KEY", "GEMINI_API_KEY",
    ):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("GEMINI_API_KEY", "k")

    from src.agentic_layer.providers.factory import build_provider

    provider = build_provider(role="qualify")
    assert provider.name == "gemini"
    assert isinstance(provider, GeminiProvider)


def test_explicit_gemini_provider_selected(monkeypatch):
    monkeypatch.setenv("CLAUDE_API_KEY", "k")
    monkeypatch.setenv("GEMINI_API_KEY", "k")
    monkeypatch.delenv("REOS_AI_PROVIDER", raising=False)
    monkeypatch.delenv("REOS_LLM_CASSETTE_MODE", raising=False)

    from src.agentic_layer.providers.factory import build_provider

    provider = build_provider(role="reason", provider="gemini")
    assert provider.name == "gemini"
