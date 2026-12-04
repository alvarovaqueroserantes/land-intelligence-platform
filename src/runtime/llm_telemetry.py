"""LLM observability — per-call token / cost / latency capture (Phase 1D).

Resolves D-021 (no LLM observability), D-028 (scattered model IDs → one price
registry), D-030 (per-call provider-status disk write → in-memory events).

Design:
  * `record_llm_call(...)` is the single sink. It **never raises** — telemetry
    must not be able to break an LLM call.
  * An in-process aggregator (`get_llm_metrics_snapshot`) is the source of truth
    for tests and `/api/v1/llm-metrics`-style introspection.
  * If OpenTelemetry is importable, the same events are also exported as metrics
    (counter for tokens/cost, histogram for latency). OTel is optional; its
    absence is a silent no-op.

Prices are USD per 1,000,000 tokens. They are **approximate and overridable**
via the `REOS_MODEL_PRICES_JSON` env var (a JSON map of
``{"model": {"input": <usd_per_mtok>, "output": <usd_per_mtok>}}``) so the cost
figure can be corrected without code changes.
"""

from __future__ import annotations

import contextlib
import contextvars
import json
import os
import threading
from collections.abc import Iterator
from dataclasses import dataclass, field
from typing import Any

# ── Price registry (USD per 1M tokens; approximate, override via env) ─────────
_DEFAULT_MODEL_PRICES: dict[str, dict[str, float]] = {
    # Anthropic first-party list prices (per 1M tokens; checked 2026-09-13). Opus 4.5–4.8 and Opus 5
    # cost $5/$25; only the original Opus 4 / 4.1 were $15/$75 — the old single "claude-opus-4" prefix
    # billed every Opus 4.x call at 3x.
    "claude-fable-5": {"input": 10.0, "output": 50.0},
    "claude-opus-5": {"input": 5.0, "output": 25.0},
    "claude-opus-4-8": {"input": 5.0, "output": 25.0},
    "claude-opus-4-7": {"input": 5.0, "output": 25.0},
    "claude-opus-4-6": {"input": 5.0, "output": 25.0},
    "claude-opus-4-5": {"input": 5.0, "output": 25.0},
    "claude-opus-4": {"input": 15.0, "output": 75.0},
    "claude-sonnet-5": {"input": 2.0, "output": 10.0},
    "claude-sonnet-4-6": {"input": 3.0, "output": 15.0},
    "claude-haiku-4-5": {"input": 1.0, "output": 5.0},
    # OpenAI fallbacks
    "gpt-4o-mini": {"input": 0.15, "output": 0.60},
    "gpt-4.1-mini": {"input": 0.40, "output": 1.60},
    "gpt-4.1-nano": {"input": 0.10, "output": 0.40},
    # DeepSeek V4 — MEASURED 2026-09-10 from the account balance at peak hours (06-07 UTC) by
    # phcopilot (ai-svc/app/cost.py, scripts/measure_deepseek_rates.py). The published table this
    # replaced was 2-4x low; off-peak rates are not measured. Cache-hit discounts are not modelled here.
    "deepseek-v4-flash": {"input": 0.297, "output": 1.240},
    "deepseek-v4-pro": {"input": 1.321, "output": 3.902},
}

_UNPRICED_WARNED: set[str] = set()


def _load_prices() -> dict[str, dict[str, float]]:
    prices = dict(_DEFAULT_MODEL_PRICES)
    raw = os.getenv("REOS_MODEL_PRICES_JSON", "").strip()
    if raw:
        try:
            override = json.loads(raw)
            if isinstance(override, dict):
                for model, pair in override.items():
                    if isinstance(pair, dict):
                        prices[str(model)] = {
                            "input": float(pair.get("input", 0.0)),
                            "output": float(pair.get("output", 0.0)),
                        }
        except Exception:  # pragma: no cover - bad override is non-fatal
            pass
    return prices


def _price_for(model: str) -> dict[str, float]:
    prices = _load_prices()
    if model in prices:
        return prices[model]
    # Prefix match handles date-pinned ids like "claude-haiku-4-5-20251001". The LONGEST matching
    # prefix wins, so "claude-opus-4-8-2026…" is priced as Opus 4.8, not as the "claude-opus-4" row.
    matches = [key for key in prices if model.startswith(key)]
    if matches:
        return prices[max(matches, key=len)]
    # An unpriced model costs $0 here, which silently blinds every USD budget and kill-switch built
    # on this estimate — say so once per model instead.
    if model and model not in _UNPRICED_WARNED:
        _UNPRICED_WARNED.add(model)
        import logging

        logging.getLogger(__name__).warning(
            "llm_telemetry: no price for model %r; its calls are counted as $0 "
            "(add it to _DEFAULT_MODEL_PRICES or REOS_MODEL_PRICES_JSON)",
            model,
        )
    return {"input": 0.0, "output": 0.0}


def estimate_cost_usd(model: str, input_tokens: int, output_tokens: int) -> float:
    pair = _price_for(model or "")
    return round(
        (max(0, input_tokens) / 1_000_000.0) * pair["input"]
        + (max(0, output_tokens) / 1_000_000.0) * pair["output"],
        6,
    )


def extract_usage(result: Any) -> tuple[int, int]:
    """Best-effort (input_tokens, output_tokens) from a LangChain message.

    Handles `usage_metadata` (current LangChain), `response_metadata['usage']`
    (Anthropic) and `['token_usage']` (OpenAI). Returns (0, 0) when unknown.
    """
    try:
        usage = getattr(result, "usage_metadata", None)
        if isinstance(usage, dict) and (usage.get("input_tokens") or usage.get("output_tokens")):
            return int(usage.get("input_tokens", 0)), int(usage.get("output_tokens", 0))
        meta = getattr(result, "response_metadata", None)
        if isinstance(meta, dict):
            for key in ("usage", "token_usage"):
                u = meta.get(key)
                if isinstance(u, dict):
                    in_tok = u.get("input_tokens", u.get("prompt_tokens", 0))
                    out_tok = u.get("output_tokens", u.get("completion_tokens", 0))
                    return int(in_tok or 0), int(out_tok or 0)
    except Exception:  # pragma: no cover - never let extraction break a call
        pass
    return 0, 0


# ── In-process aggregator ─────────────────────────────────────────────────────
@dataclass
class _ProviderModelStats:
    calls: int = 0
    failures: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0
    latency_ms_total: float = 0.0
    latency_samples: list[float] = field(default_factory=list)


_LOCK = threading.Lock()
_STATS: dict[str, _ProviderModelStats] = {}
# M2 — secondary rollups so Mission Control can show spend by semantic role,
# by region, and by provider (not just by provider:model).
_BY_ROLE: dict[str, _ProviderModelStats] = {}
_BY_REGION: dict[str, _ProviderModelStats] = {}
_BY_PROVIDER: dict[str, _ProviderModelStats] = {}
_LATENCY_CAP = 1024  # bound per-key sample memory


# ── Ambient call context (role / region / trace_id) ───────────────────────────
# The swarm sets this once per region-planner task; every nested LLM call then
# inherits the semantic role + region + trace without threading them through
# every signature. `record_llm_call` merges it in (explicit args win).
@dataclass(frozen=True)
class LLMCallContext:
    role: str | None = None
    region: str | None = None
    trace_id: str | None = None


_CONTEXT: contextvars.ContextVar[LLMCallContext | None] = contextvars.ContextVar(
    "platform_llm_call_context", default=None
)


def get_llm_context() -> LLMCallContext:
    return _CONTEXT.get() or LLMCallContext()


@contextlib.contextmanager
def llm_context(
    *, role: str | None = None, region: str | None = None, trace_id: str | None = None
) -> Iterator[LLMCallContext]:
    """Set the ambient LLM call context for the duration of the block.

    Nested blocks inherit and override the outer context field-by-field."""
    base = get_llm_context()
    ctx = LLMCallContext(
        role=role or base.role,
        region=region or base.region,
        trace_id=trace_id or base.trace_id,
    )
    token = _CONTEXT.set(ctx)
    try:
        yield ctx
    finally:
        _CONTEXT.reset(token)


# ── Optional OpenTelemetry export ─────────────────────────────────────────────
def _otel_instruments():
    try:
        from opentelemetry import metrics  # type: ignore

        meter = metrics.get_meter("arx.llm")
        return (
            meter.create_counter("llm.tokens", unit="token"),
            meter.create_counter("llm.cost_usd", unit="usd"),
            meter.create_histogram("llm.latency_ms", unit="ms"),
        )
    except Exception:  # pragma: no cover - OTel absent or not configured
        return None


_OTEL = _otel_instruments()


def _accumulate(
    bucket: dict[str, _ProviderModelStats],
    key: str,
    *,
    ok: bool,
    input_tokens: int,
    output_tokens: int,
    cost: float,
    latency_ms: float,
) -> None:
    stats = bucket.setdefault(key, _ProviderModelStats())
    stats.calls += 1
    if not ok:
        stats.failures += 1
    stats.input_tokens += max(0, int(input_tokens))
    stats.output_tokens += max(0, int(output_tokens))
    stats.cost_usd = round(stats.cost_usd + cost, 6)
    stats.latency_ms_total += max(0.0, float(latency_ms))
    if len(stats.latency_samples) < _LATENCY_CAP:
        stats.latency_samples.append(float(latency_ms))


def record_llm_call(
    *,
    provider: str,
    model: str,
    role: str,
    input_tokens: int,
    output_tokens: int,
    latency_ms: float,
    ok: bool,
    trace_id: str | None = None,
    region: str | None = None,
) -> float:
    """Record one LLM call. Never raises. Returns the estimated cost in USD.

    `role` / `region` / `trace_id` fall back to the ambient `llm_context` when
    not passed explicitly, so the swarm's per-region context is captured even
    though the provider ladder only knows the model id."""
    try:
        cost = estimate_cost_usd(model, input_tokens, output_tokens)
        ctx = get_llm_context()
        eff_role = role or ctx.role or model
        eff_region = region or ctx.region
        eff_trace = trace_id or ctx.trace_id
        key = f"{provider}:{model}"
        with _LOCK:
            _accumulate(
                _STATS,
                key,
                ok=ok,
                input_tokens=input_tokens,
                output_tokens=output_tokens,
                cost=cost,
                latency_ms=latency_ms,
            )
            _accumulate(
                _BY_PROVIDER,
                provider,
                ok=ok,
                input_tokens=input_tokens,
                output_tokens=output_tokens,
                cost=cost,
                latency_ms=latency_ms,
            )
            if eff_role:
                _accumulate(
                    _BY_ROLE,
                    eff_role,
                    ok=ok,
                    input_tokens=input_tokens,
                    output_tokens=output_tokens,
                    cost=cost,
                    latency_ms=latency_ms,
                )
            if eff_region:
                _accumulate(
                    _BY_REGION,
                    eff_region,
                    ok=ok,
                    input_tokens=input_tokens,
                    output_tokens=output_tokens,
                    cost=cost,
                    latency_ms=latency_ms,
                )
        if _OTEL is not None:
            tok_counter, cost_counter, lat_hist = _OTEL
            attrs = {
                "provider": provider,
                "model": model,
                "role": eff_role,
                "ok": ok,
                **({"region": eff_region} if eff_region else {}),
                **({"trace_id": eff_trace} if eff_trace else {}),
            }
            tok_counter.add(max(0, int(input_tokens)), {**attrs, "direction": "input"})
            tok_counter.add(max(0, int(output_tokens)), {**attrs, "direction": "output"})
            cost_counter.add(cost, attrs)
            lat_hist.record(max(0.0, float(latency_ms)), attrs)
        # Tier-2 trace span enrichment: when an llm_trace_span is active,
        # close the span with the actual post-call data so the trace tree
        # carries tokens, cost, and latency.
        active_span = _LLM_TRACE_SPAN.get()
        if active_span is not None:
            try:
                from src.runtime.trace_observability import TraceContext

                tc = TraceContext()
                tc.end_span(
                    active_span,
                    status="ok" if ok else "error",
                    input_tokens=input_tokens,
                    output_tokens=output_tokens,
                    cost_usd=cost,
                    latency_ms=latency_ms,
                )
            except Exception:  # pragma: no cover
                pass
        return cost
    except Exception:  # pragma: no cover - telemetry must never break a call
        return 0.0


# ── Trace span integration (Tier-2 observability) ───────────────────────────

import contextlib as _contextlib


@contextlib.contextmanager
def llm_trace_span(
    *,
    provider: str = "",
    model: str = "",
    role: str = "",
    region: str | None = None,
    parent_id: str | None = None,
) -> Iterator[str | None]:
    """Context manager that wraps an LLM call in a trace span.

    Usage::

        with llm_trace_span(provider="claude", model="claude-sonnet-4-6",
                            role="reasoning", region="Region A") as span_id:
            result = llm.invoke(...)
            record_llm_call(provider="claude", model="claude-sonnet-4-6",
                            role="reasoning", input_tokens=500, output_tokens=200,
                            latency_ms=1200, ok=True)

    The span is auto-closed on exit; ``record_llm_call`` enriches it with
    token / cost / latency metadata when a span_id is active.  When tracing
    is disabled (``REOS_TRACE_ENABLED=0``) this is a transparent no-op and
    ``span_id`` is ``None``.

    Service is auto-detected: ``"assistant"`` when the caller is inside an
    assistant context, ``"swarm"`` otherwise.
    """
    try:
        from src.runtime.trace_observability import TraceContext, get_trace_collector

        tc = TraceContext()
        service = _detect_trace_service()
        span_meta: dict[str, Any] = {}
        if provider:
            span_meta["provider"] = provider
        if model:
            span_meta["model"] = model
        if role:
            span_meta["role"] = role
        if region:
            span_meta["region"] = region
        span_id = tc.start_span(
            "llm.call",
            service,
            parent_id=parent_id,
            **span_meta,
        )
        # Stash span_id + collector so record_llm_call can enrich the span.
        token = _LLM_TRACE_SPAN.set(span_id)
        try:
            yield span_id
        except Exception:
            if span_id is not None:
                tc.end_span(span_id, status="error")
            raise
        else:
            # record_llm_call should have called end_span already via
            # _end_active_llm_trace_span; only close here if it didn't.
            if span_id is not None:
                tc.end_span(span_id, status="ok")
        finally:
            _LLM_TRACE_SPAN.reset(token)
            # Persist the span into the collector ring buffer.
            if span_id is not None:
                try:
                    tree = tc.get_trace_tree()
                    if tree:
                        flattened = tree.get("flattened", []) or []
                        trace_id = tc.current_trace_id or "unknown"
                        from src.runtime.trace_observability import TraceSpan as _TraceSpan

                        for s_dict in flattened:
                            span = _TraceSpan(
                                span_id=s_dict["span_id"],
                                parent_id=s_dict.get("parent_id"),
                                name=s_dict["name"],
                                service=s_dict["service"],
                                started_at=s_dict["started_at"],
                                ended_at=s_dict.get("ended_at", s_dict["started_at"]),
                                status=s_dict["status"],
                                metadata=s_dict.get("metadata", {}),
                            )
                            get_trace_collector().record_span(span, trace_id)
                except Exception:  # pragma: no cover
                    pass
    except Exception:  # pragma: no cover — tracing must never break an LLM call
        yield None


# ContextVar that holds the active llm_trace span_id so record_llm_call
# can enrich the span with post-call metadata (tokens, cost, latency).
_LLM_TRACE_SPAN: contextvars.ContextVar[str | None] = contextvars.ContextVar(
    "platform_llm_trace_span_id", default=None
)


def _detect_trace_service() -> str:
    """Return "assistant" when inside an assistant chat context, else "swarm"."""
    try:
        from src.runtime.trace_observability import _TRACE_SCOPE
        scope = _TRACE_SCOPE.get()
        if scope is not None:
            for span in scope.spans:
                if span.service == "assistant":
                    return "assistant"
    except Exception:  # pragma: no cover
        pass
    return "swarm"



def _percentile(samples: list[float], pct: float) -> float:
    if not samples:
        return 0.0
    ordered = sorted(samples)
    idx = min(len(ordered) - 1, int(round((pct / 100.0) * (len(ordered) - 1))))
    return round(ordered[idx], 3)


def _bucket_view(bucket: dict[str, _ProviderModelStats]) -> dict[str, Any]:
    view: dict[str, Any] = {}
    for key, s in bucket.items():
        view[key] = {
            "calls": s.calls,
            "failures": s.failures,
            "input_tokens": s.input_tokens,
            "output_tokens": s.output_tokens,
            "cost_usd": round(s.cost_usd, 6),
            "latency_ms_avg": round(s.latency_ms_total / s.calls, 3) if s.calls else 0.0,
            "latency_ms_p50": _percentile(s.latency_samples, 50),
            "latency_ms_p95": _percentile(s.latency_samples, 95),
            "latency_ms_p99": _percentile(s.latency_samples, 99),
        }
    return view


def get_llm_metrics_snapshot() -> dict[str, Any]:
    """Return a JSON-serializable snapshot of accumulated LLM metrics.

    `providers` is keyed by `provider:model`; `by_provider` / `by_role` /
    `by_region` are the M2 rollups Mission Control renders."""
    with _LOCK:
        out: dict[str, Any] = {"providers": _bucket_view(_STATS)}
        out["by_provider"] = _bucket_view(_BY_PROVIDER)
        out["by_role"] = _bucket_view(_BY_ROLE)
        out["by_region"] = _bucket_view(_BY_REGION)
        tot_calls = tot_in = tot_out = 0
        tot_cost = 0.0
        for s in _STATS.values():
            tot_calls += s.calls
            tot_in += s.input_tokens
            tot_out += s.output_tokens
            tot_cost += s.cost_usd
        out["totals"] = {
            "calls": tot_calls,
            "input_tokens": tot_in,
            "output_tokens": tot_out,
            "cost_usd": round(tot_cost, 6),
        }
        return out


def reset_llm_metrics() -> None:
    """Clear accumulated metrics (used by tests)."""
    with _LOCK:
        _STATS.clear()
        _BY_ROLE.clear()
        _BY_REGION.clear()
        _BY_PROVIDER.clear()
