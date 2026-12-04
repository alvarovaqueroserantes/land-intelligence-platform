"""Tier-2 trace observability for the discovery pipeline and Assistant.

A lightweight, zero-dependency-when-off trace span system that records
named spans with metadata and exposures a tree view. When disabled
(``REOS_TRACE_ENABLED=0``) every function is a no-op — no locks, no
allocations, no imports beyond this module.

Design:
  * ``TraceSpan`` — immutable span record (dataclass).
  * ``TraceContext`` — contextvars-based scoped trace that mirrors the
    existing ``LLMCallContext`` pattern in ``llm_telemetry.py``.
  * ``TraceCollector`` — module-level singleton that stores spans in a
    bounded ring buffer and can export them as a tree or as OTel spans.
  * Optional OTel / Langfuse export when their respective packages are
    importable — degradeless no-op otherwise.
  * Every public entry point is defensive and never raises.
"""

from __future__ import annotations

import contextlib
import contextvars
import os
import threading
import time
import uuid
from collections.abc import Iterator
from dataclasses import dataclass, field
from typing import Any


# ── Feature flags ──────────────────────────────────────────────────────────
def _env_bool(name: str, default: bool = False) -> bool:
    val = os.getenv(name, "").strip().lower()
    if val in ("1", "true", "yes", "on"):
        return True
    if val in ("0", "false", "no", "off"):
        return False
    return default


_TRACE_ENABLED = _env_bool("REOS_TRACE_ENABLED", True)
_OTEL_EXPORT_ENABLED = _env_bool("REOS_OTEL_EXPORT_ENABLED", False)
_LANGFUSE_ENABLED = _env_bool("REOS_LANGFUSE_ENABLED", False)

# ── TraceSpan (immutable record) ────────────────────────────────────────────


@dataclass(frozen=True)
class TraceSpan:
    """One measured span in a trace.

    Fields match the Tier-2 spec: span/ parent ids, span name, service
    discriminator, timestamps, outcome, and arbitrary typed metadata."""

    span_id: str
    parent_id: str | None
    name: str
    service: str  # "swarm" | "assistant"
    started_at: float  # time.monotonic()
    ended_at: float  # time.monotonic()
    status: str  # "ok" | "error" | "timeout"
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def latency_ms(self) -> float:
        return round(max(0.0, (self.ended_at - self.started_at) * 1000.0), 3)

    def to_dict(self) -> dict[str, Any]:
        return {
            "span_id": self.span_id,
            "parent_id": self.parent_id,
            "name": self.name,
            "service": self.service,
            "started_at": self.started_at,
            "ended_at": self.ended_at,
            "latency_ms": self.latency_ms,
            "status": self.status,
            "metadata": dict(self.metadata),
        }


# ── TraceContext (contextvars-based scoped tree) ────────────────────────────


@dataclass
class _TraceScope:
    """Mutable internal accumulator for spans belonging to one trace."""

    trace_id: str
    spans: list[TraceSpan] = field(default_factory=list)
    started_at: float = field(default_factory=time.monotonic)


_TRACE_SCOPE: contextvars.ContextVar[_TraceScope | None] = contextvars.ContextVar(
    "platform_trace_scope", default=None
)


class TraceContext:
    """Scoped trace context — mirrors ``LLMCallContext`` in llm_telemetry.py.

    Usage::

        ctx = TraceContext()
        span_id = ctx.start_span("stage_1_catalyst_scout", "swarm", model="...")
        # ... do work ...
        ctx.end_span(span_id, status="ok", cost_usd=0.12)

    The context is **not** entered automatically — callers wrap it with a
    ``with`` statement or manage the scope token manually. When
    ``REOS_TRACE_ENABLED=0`` every method is a no-op.
    """

    __slots__ = ("_enabled", "_trace_id", "_token")

    def __init__(self, trace_id: str | None = None) -> None:
        self._enabled = _TRACE_ENABLED
        self._trace_id = trace_id or uuid.uuid4().hex[:16]

    # ── public read-only ──────────────────────────────────────────────────

    @property
    def current_trace_id(self) -> str | None:
        if not self._enabled:
            return None
        scope = _TRACE_SCOPE.get()
        return scope.trace_id if scope else None

    @property
    def enabled(self) -> bool:
        return self._enabled

    # ── span lifecycle ────────────────────────────────────────────────────

    def start_span(
        self,
        name: str,
        service: str,
        *,
        parent_id: str | None = None,
        **metadata: Any,
    ) -> str | None:
        """Create a new span in the current trace scope. Returns ``span_id``
        or ``None`` when tracing is disabled."""
        if not self._enabled:
            return None
        try:
            scope = _TRACE_SCOPE.get()
            if scope is None:
                return None
            span_id = uuid.uuid4().hex[:12]
            span = TraceSpan(
                span_id=span_id,
                parent_id=parent_id,
                name=name,
                service=service,
                started_at=time.monotonic(),
                ended_at=0.0,
                status="ok",
                metadata=dict(metadata) if metadata else {},
            )
            scope.spans.append(span)
            return span_id
        except Exception:  # pragma: no cover — never let tracing break work
            return None

    def end_span(
        self,
        span_id: str | None,
        status: str = "ok",
        **metadata: Any,
    ) -> None:
        """Close a span. Silently no-ops when span_id is None (disabled)."""
        if not self._enabled or span_id is None:
            return
        try:
            scope = _TRACE_SCOPE.get()
            if scope is None:
                return
            for i, span in enumerate(scope.spans):
                if span.span_id == span_id and span.ended_at == 0.0:
                    # Replace with frozen copy carrying the final fields.
                    merged_meta = dict(span.metadata)
                    if metadata:
                        merged_meta.update(metadata)
                    scope.spans[i] = TraceSpan(
                        span_id=span.span_id,
                        parent_id=span.parent_id,
                        name=span.name,
                        service=span.service,
                        started_at=span.started_at,
                        ended_at=time.monotonic(),
                        status=status,
                        metadata=merged_meta,
                    )
                    return
        except Exception:  # pragma: no cover — never let tracing break work
            return

    def get_trace_tree(self) -> dict[str, Any] | None:
        """Return all spans in this scope as a nested dict (parent→children).

        Returns None when tracing is disabled."""
        if not self._enabled:
            return None
        try:
            scope = _TRACE_SCOPE.get()
            if scope is None:
                return None
            spans = [s.to_dict() for s in scope.spans]
            # Build lookup by span_id.
            lookup: dict[str, dict[str, Any]] = {}
            roots: list[dict[str, Any]] = []
            for s in spans:
                s["children"] = []
                lookup[s["span_id"]] = s
            for s in spans:
                pid = s.get("parent_id")
                if pid and pid in lookup:
                    lookup[pid]["children"].append(s)
                else:
                    roots.append(s)
            return {
                "trace_id": scope.trace_id,
                "started_at": scope.started_at,
                "span_count": len(spans),
                "root_spans": roots,
                "flattened": spans,
            }
        except Exception:  # pragma: no cover
            return None

    # ── context manager ───────────────────────────────────────────────────

    def __enter__(self) -> TraceContext:
        if not self._enabled:
            return self
        try:
            scope = _TraceScope(trace_id=self._trace_id)
            self._token = _TRACE_SCOPE.set(scope)
        except Exception:  # pragma: no cover
            self._token = None
        return self

    def __exit__(self, *_: Any) -> None:
        if not self._enabled:
            return
        try:
            token = getattr(self, "_token", None)
            if token is not None:
                _TRACE_SCOPE.reset(token)
                self._token = None
        except Exception:  # pragma: no cover
            pass


# ── Context manager helper ─────────────────────────────────────────────────


@contextlib.contextmanager
def trace_context(
    trace_id: str | None = None,
) -> Iterator[TraceContext]:
    """Scoped trace block for the discovery pipeline.

    Usage::

        with trace_context() as tc:
            s = tc.start_span("sitescout.sweep", "swarm", region="Region A")
            # ...
            tc.end_span(s, status="ok")
    """
    ctx = TraceContext(trace_id=trace_id)
    with ctx:
        yield ctx


# ── Convenience: auto-span context manager ─────────────────────────────────


@contextlib.contextmanager
def trace_span(
    name: str,
    service: str,
    *,
    parent_id: str | None = None,
    **metadata: Any,
) -> Iterator[str | None]:
    """Context-manager span: starts on enter, ends on exit.

    Usage::

        with trace_span("llm_call", "swarm", model="claude-sonnet-4-6") as sid:
            # ... call LLM ...
            # span is auto-closed with "ok" on clean exit,
            # "error" on exception.

    When tracing is disabled this is a transparent no-op whose context
    variable holds ``None``."""
    ctx = TraceContext()
    span_id: str | None = None
    status = "ok"
    with ctx:
        try:
            span_id = ctx.start_span(name, service, parent_id=parent_id, **metadata)
            yield span_id
        except Exception:
            status = "error"
            raise
        finally:
            if span_id is not None:
                ctx.end_span(span_id, status=status)


# ── TraceCollector (module-level singleton) ────────────────────────────────


_RING_MAX = 1000
_RING_LOCK = threading.Lock()
_RING: list[TraceSpan] = []

# Map trace_id → list of span ids for quick lookup.
_TRACE_INDEX: dict[str, list[int]] = {}
_TRACE_SUMMARIES: dict[str, dict[str, Any]] = {}


def _collect(span: TraceSpan, trace_id: str) -> None:
    """Append a span to the ring buffer and update the trace index."""
    with _RING_LOCK:
        _RING.append(span)
        if len(_RING) > _RING_MAX:
            _RING.pop(0)
        idx = len(_RING) - 1
        ids = _TRACE_INDEX.setdefault(trace_id, [])
        ids.append(idx)
        # Keep each trace's index bounded.
        if len(ids) > 500:
            ids.pop(0)


class TraceCollector:
    """Module-level singleton collector for span records.

    Callers obtain it via ``get_trace_collector()``; the collector is
    stateless beyond the shared ring buffer, so module-level functions
    also work directly."""

    def record_span(self, span: TraceSpan, trace_id: str) -> None:
        """Store one span in the in-memory ring buffer. Never raises."""
        if not _TRACE_ENABLED:
            return
        try:
            _collect(span, trace_id)
        except Exception:  # pragma: no cover
            pass

    def recent_traces(self, limit: int = 20) -> list[dict[str, Any]]:
        """Return summaries of the N most-recent trace trees."""
        if not _TRACE_ENABLED:
            return []
        try:
            with _RING_LOCK:
                # Build summaries from the trace index (latest first).
                trace_ids = list(_TRACE_INDEX.keys())
                # Sort by the max started_at among their spans (newest first).
                def _max_started(tid: str) -> float:
                    indices = _TRACE_INDEX.get(tid, [])
                    if not indices:
                        return 0.0
                    return max(
                        (_RING[i].started_at for i in indices if 0 <= i < len(_RING)),
                        default=0.0,
                    )

                trace_ids.sort(key=_max_started, reverse=True)
                summaries: list[dict[str, Any]] = []
                for tid in trace_ids[:limit]:
                    indices = _TRACE_INDEX.get(tid, [])
                    spans_in_trace = [
                        _RING[i].to_dict() for i in indices if 0 <= i < len(_RING)
                    ]
                    if not spans_in_trace:
                        continue
                    ok_count = sum(1 for s in spans_in_trace if s["status"] == "ok")
                    err_count = sum(
                        1 for s in spans_in_trace if s["status"] == "error"
                    )
                    total_latency = sum(s["latency_ms"] for s in spans_in_trace)
                    services = list({s["service"] for s in spans_in_trace})
                    started = min(s["started_at"] for s in spans_in_trace)
                    ended = max(
                        s["ended_at"] for s in spans_in_trace if s["ended_at"] > 0
                    )
                    summaries.append(
                        {
                            "trace_id": tid,
                            "span_count": len(spans_in_trace),
                            "ok": ok_count,
                            "error": err_count,
                            "services": services,
                            "total_latency_ms": round(total_latency, 3),
                            "started_at": started,
                            "ended_at": ended if ended > 0 else None,
                        }
                    )
                return summaries
        except Exception:  # pragma: no cover
            return []

    def export_trace_tree(self, trace_id: str) -> dict[str, Any] | None:
        """Reconstruct the nested span tree for a completed trace."""
        if not _TRACE_ENABLED:
            return None
        try:
            with _RING_LOCK:
                indices = _TRACE_INDEX.get(trace_id, [])
                spans = [
                    _RING[i].to_dict() for i in indices if 0 <= i < len(_RING)
                ]
                if not spans:
                    return None
                # Build parent-child tree.
                lookup: dict[str, dict[str, Any]] = {}
                roots: list[dict[str, Any]] = []
                for s in spans:
                    s["children"] = []
                    lookup[s["span_id"]] = s
                for s in spans:
                    pid = s.get("parent_id")
                    if pid and pid in lookup:
                        lookup[pid]["children"].append(s)
                    else:
                        roots.append(s)
                started = min(s["started_at"] for s in spans)
                ended = max(
                    s["ended_at"] for s in spans if s["ended_at"] > 0
                )
                return {
                    "trace_id": trace_id,
                    "started_at": started,
                    "ended_at": ended if ended > 0 else None,
                    "span_count": len(spans),
                    "root_spans": roots,
                    "flattened": spans,
                }
        except Exception:  # pragma: no cover
            return None

    def export_otel_spans(self, trace_id: str) -> list[dict[str, Any]] | None:
        """Export spans as OTel-compatible span dicts with parent-child linkage.

        Gates on ``REOS_OTEL_EXPORT_ENABLED=1`` (default off). Gracefully
        degrades if opentelemetry is not installed. Returns one dict per
        span with ``name, context, parent_id, start_time, end_time, status,
        attributes`` keys that map directly to the OTel SDK."""
        if not (_TRACE_ENABLED and _OTEL_EXPORT_ENABLED):
            return None
        tree = self.export_trace_tree(trace_id)
        if not tree:
            return None
        try:
            flattened = tree.get("flattened", []) or []
            otel_spans: list[dict[str, Any]] = []
            for s in flattened:
                started_ns = int(s["started_at"] * 1_000_000_000)
                ended_ns = int((s["ended_at"] or s["started_at"]) * 1_000_000_000)
                attrs = {
                    "service": s["service"],
                    "status": s["status"],
                    "trace_id": trace_id,
                }
                meta = s.get("metadata", {}) or {}
                for k, v in meta.items():
                    if v is not None:
                        attrs[k] = v
                otel_spans.append(
                    {
                        "name": s["name"],
                        "context": {
                            "trace_id": trace_id,
                            "span_id": s["span_id"],
                        },
                        "parent_id": s.get("parent_id"),
                        "start_time": started_ns,
                        "end_time": ended_ns,
                        "status": {"status_code": s["status"]},
                        "attributes": attrs,
                    }
                )
            # If opentelemetry SDK is installed, also emit via its API.
            try:
                from opentelemetry import trace as otel_trace  # type: ignore

                tracer = otel_trace.get_tracer("arx.trace")
                for otel_span in otel_spans:
                    with tracer.start_as_current_span(
                        otel_span["name"],
                        start_time=otel_span["start_time"],
                        attributes=otel_span["attributes"],
                    ):
                        pass
            except Exception:  # pragma: no cover — OTel SDK not configured
                pass
            return otel_spans
        except Exception:  # pragma: no cover
            return None

    def export_langfuse_spans(self, trace_id: str) -> dict[str, Any] | None:
        """Export spans in Langfuse-compatible format.

        Gates on ``REOS_LANGFUSE_ENABLED=1`` (default off). Gracefully
        degrades if the langfuse package is not installed. Returns a dict
        with ``trace`` and ``observations`` keys."""
        if not (_TRACE_ENABLED and _LANGFUSE_ENABLED):
            return None
        tree = self.export_trace_tree(trace_id)
        if not tree:
            return None
        try:
            flattened = tree.get("flattened", []) or []
            observations: list[dict[str, Any]] = []
            for s in flattened:
                meta = s.get("metadata", {}) or {}
                obs: dict[str, Any] = {
                    "id": s["span_id"],
                    "traceId": trace_id,
                    "parentObservationId": s.get("parent_id"),
                    "name": s["name"],
                    "startTime": s["started_at"],
                    "endTime": s["ended_at"] or s["started_at"],
                    "level": "ERROR" if s["status"] == "error" else "DEFAULT",
                    "metadata": meta,
                }
                # Map known LLM fields to Langfuse usage / model keys.
                if "model" in meta:
                    obs["model"] = meta["model"]
                if "input_tokens" in meta or "output_tokens" in meta:
                    obs["usage"] = {
                        "input": meta.get("input_tokens", 0),
                        "output": meta.get("output_tokens", 0),
                    }
                if "cost_usd" in meta:
                    obs["costDetails"] = {"total": meta["cost_usd"]}
                observations.append(obs)

            # Try to send via langfuse SDK if installed.
            try:
                import langfuse  # type: ignore

                client = langfuse.Langfuse()
                lf_trace = client.trace(
                    id=trace_id,
                    name=f"trace-{trace_id[:8]}",
                    metadata={"span_count": tree["span_count"]},
                )
                for obs in observations:
                    parent_id = obs.pop("parentObservationId", None)
                    client.span(
                        id=obs["id"],
                        trace_id=lf_trace.id,
                        parent_observation_id=parent_id,
                        name=obs["name"],
                        start_time=obs["startTime"],
                        end_time=obs["endTime"],
                        metadata=obs.get("metadata", {}),
                    )
            except Exception:  # pragma: no cover — langfuse not installed
                pass

            return {
                "trace": {
                    "id": trace_id,
                    "name": f"trace-{trace_id[:8]}",
                    "metadata": {"span_count": tree["span_count"]},
                },
                "observations": observations,
            }
        except Exception:  # pragma: no cover
            return None


# ── Singleton accessor ─────────────────────────────────────────────────────
_COLLECTOR: TraceCollector | None = None
_COLLECTOR_LOCK = threading.Lock()


def get_trace_collector() -> TraceCollector:
    """Return the module-level singleton TraceCollector."""
    global _COLLECTOR
    if _COLLECTOR is None:
        with _COLLECTOR_LOCK:
            if _COLLECTOR is None:
                _COLLECTOR = TraceCollector()
    return _COLLECTOR


# ── Convenience module-level functions (call-through to collector) ─────────


def recent_traces(limit: int = 20) -> list[dict[str, Any]]:
    """Module-level convenience for collector.recent_traces."""
    return get_trace_collector().recent_traces(limit=limit)


def export_trace_tree(trace_id: str) -> dict[str, Any] | None:
    """Module-level convenience for collector.export_trace_tree."""
    return get_trace_collector().export_trace_tree(trace_id)


def export_otel_spans(trace_id: str) -> list[dict[str, Any]] | None:
    """Module-level convenience for collector.export_otel_spans."""
    return get_trace_collector().export_otel_spans(trace_id)


def export_langfuse_spans(trace_id: str) -> dict[str, Any] | None:
    """Module-level convenience for collector.export_langfuse_spans."""
    return get_trace_collector().export_langfuse_spans(trace_id)
