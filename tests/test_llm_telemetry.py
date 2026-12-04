"""Phase-1D — LLM observability tests (D-021/D-028/D-029/D-030).

Covers the telemetry sink (cost/token/latency capture, price registry, usage
extraction) and confirms the shared `_observe_invoke` wiring records a call.
"""
from __future__ import annotations

import json

import pytest

from src.runtime import llm_telemetry as t


@pytest.fixture(autouse=True)
def _clean_metrics():
    t.reset_llm_metrics()
    yield
    t.reset_llm_metrics()


# ── price registry / cost ─────────────────────────────────────────────────────


def test_cost_exact_for_known_model() -> None:
    # claude-sonnet-4-6 default: input 3.0, output 15.0 USD / 1M tokens
    cost = t.estimate_cost_usd("claude-sonnet-4-6", 1_000_000, 1_000_000)
    assert cost == pytest.approx(18.0)


def test_cost_prefix_match_for_date_pinned_model() -> None:
    # date-pinned Haiku id should match the "claude-haiku-4-5" price row
    cost = t.estimate_cost_usd("claude-haiku-4-5-20251001", 1_000_000, 0)
    assert cost == pytest.approx(1.0)


def test_unknown_model_is_zero_cost() -> None:
    assert t.estimate_cost_usd("totally-unknown-model", 1000, 1000) == 0.0


def test_unknown_model_is_reported_once(caplog: pytest.LogCaptureFixture) -> None:
    t._UNPRICED_WARNED.discard("another-unknown-model")
    with caplog.at_level("WARNING"):
        t.estimate_cost_usd("another-unknown-model", 10, 10)
        t.estimate_cost_usd("another-unknown-model", 10, 10)
    assert sum("another-unknown-model" in r.getMessage() for r in caplog.records) == 1


@pytest.mark.parametrize("model", ["claude-opus-4-8", "claude-opus-4-7", "claude-opus-4-8-20260801"])
def test_current_opus_is_priced_at_5_25_not_the_opus_4_row(model: str) -> None:
    # The single "claude-opus-4" prefix used to bill every Opus 4.x call at $15/$75 (3x).
    assert t.estimate_cost_usd(model, 1_000_000, 1_000_000) == pytest.approx(30.0)


def test_original_opus_4_keeps_its_price() -> None:
    assert t.estimate_cost_usd("claude-opus-4-20250514", 1_000_000, 1_000_000) == pytest.approx(90.0)


def test_deepseek_v4_uses_the_measured_rates() -> None:
    assert t.estimate_cost_usd("deepseek-v4-pro", 1_000_000, 1_000_000) == pytest.approx(1.321 + 3.902)
    assert t.estimate_cost_usd("deepseek-v4-flash", 1_000_000, 1_000_000) == pytest.approx(0.297 + 1.240)


def test_price_override_via_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(
        "REOS_MODEL_PRICES_JSON",
        json.dumps({"my-model": {"input": 2.0, "output": 4.0}}),
    )
    assert t.estimate_cost_usd("my-model", 1_000_000, 1_000_000) == pytest.approx(6.0)


# ── usage extraction ──────────────────────────────────────────────────────────


class _MsgUsageMeta:
    usage_metadata = {"input_tokens": 120, "output_tokens": 34}


class _MsgResponseMeta:
    response_metadata = {"usage": {"prompt_tokens": 50, "completion_tokens": 7}}


def test_extract_usage_from_usage_metadata() -> None:
    assert t.extract_usage(_MsgUsageMeta()) == (120, 34)


def test_extract_usage_from_response_metadata() -> None:
    assert t.extract_usage(_MsgResponseMeta()) == (50, 7)


def test_extract_usage_unknown_is_zero() -> None:
    assert t.extract_usage(object()) == (0, 0)


# ── record + snapshot ─────────────────────────────────────────────────────────


def test_record_updates_snapshot_and_returns_cost() -> None:
    cost = t.record_llm_call(
        provider="anthropic",
        model="claude-sonnet-4-6",
        role="reasoning",
        input_tokens=1_000_000,
        output_tokens=0,
        latency_ms=123.0,
        ok=True,
    )
    assert cost == pytest.approx(3.0)
    snap = t.get_llm_metrics_snapshot()
    assert snap["totals"]["calls"] == 1
    assert snap["totals"]["input_tokens"] == 1_000_000
    assert snap["totals"]["cost_usd"] == pytest.approx(3.0)
    key = "anthropic:claude-sonnet-4-6"
    assert snap["providers"][key]["latency_ms_p95"] == pytest.approx(123.0)
    assert snap["providers"][key]["failures"] == 0


def test_record_counts_failures() -> None:
    t.record_llm_call(provider="anthropic", model="claude-sonnet-4-6", role="r",
                      input_tokens=0, output_tokens=0, latency_ms=10.0, ok=False)
    snap = t.get_llm_metrics_snapshot()
    assert snap["providers"]["anthropic:claude-sonnet-4-6"]["failures"] == 1


def test_record_never_raises_on_bad_input() -> None:
    # Must be impossible for telemetry to break an LLM call.
    assert t.record_llm_call(
        provider="x", model="y", role="z",
        input_tokens=None, output_tokens=None, latency_ms="bad", ok=True,  # type: ignore[arg-type]
    ) == 0.0


# ── shared instrumentation wiring (_observe_invoke) ───────────────────────────


def test_observe_invoke_records_a_call() -> None:
    from src.agentic_layer.claude_provider import _observe_invoke

    class _FakeModel:
        def invoke(self, _messages):
            return _MsgUsageMeta()

    out = _observe_invoke("anthropic", "claude-sonnet-4-6", "reasoning", _FakeModel(), ["hi"])
    assert isinstance(out, _MsgUsageMeta)
    snap = t.get_llm_metrics_snapshot()
    assert snap["totals"]["calls"] == 1
    assert snap["totals"]["input_tokens"] == 120
    assert snap["totals"]["output_tokens"] == 34


def test_observe_invoke_records_failure_and_reraises() -> None:
    from src.agentic_layer.claude_provider import _observe_invoke

    class _Boom:
        def invoke(self, _messages):
            raise RuntimeError("provider down")

    with pytest.raises(RuntimeError):
        _observe_invoke("openai", "gpt-4o-mini", "reasoning", _Boom(), ["hi"])
    snap = t.get_llm_metrics_snapshot()
    assert snap["providers"]["openai:gpt-4o-mini"]["failures"] == 1
