"""Robust, observable verdict-marker extraction (Phase 3 — D-012).

The binding CFO/Risk investment verdict (PROCEED/HALT) and the Chemistry status
were each parsed by an ad-hoc ``if "[proceed]" in content.lower()`` chain that
**silently** falls back to a default when the model omits the marker — so a
mis-formatted, decision-critical verdict became an invisible CONDITIONAL.

This centralizes the parse with the **exact same precedence** (zero behavior
change) and records the missing-marker case so a silently-defaulted verdict is
observable (counter + log + OTel). Schema-constrained verdicts
(`with_structured_output`) are a later, cassette-validated step.
"""
from __future__ import annotations

import logging
import threading

logger = logging.getLogger(__name__)

_LOCK = threading.Lock()
_MISSING: dict[str, int] = {}


def _otel_counter():
    try:
        from opentelemetry import metrics

        return metrics.get_meter("arx.agents").create_counter("agent.verdict_marker_missing")
    except Exception:  # pragma: no cover
        return None


_OTEL = _otel_counter()


def extract_labeled_verdict(
    content: object,
    markers: list[tuple[str, str]],
    default: str,
    *,
    context: str = "",
    record_default: bool = False,
) -> str:
    """Return the first matching marker's verdict, else `default`.

    `markers` is an **ordered** list of ``(lowercased_marker, verdict)`` — the
    first marker found in `content` wins (preserving each agent's existing
    precedence). When the default is taken and ``record_default`` is True, the
    missing-marker event is recorded (used for the binding CFO/Risk verdict;
    not for Chemistry, whose "ok" default is the normal healthy case).
    """
    text = str(content or "").lower()
    for marker, verdict in markers:
        if marker in text:
            return verdict
    if record_default:
        with _LOCK:
            _MISSING[context] = _MISSING.get(context, 0) + 1
        logger.warning(
            "Verdict marker missing (context=%s) — defaulting to %r", context or "unknown", default
        )
        if _OTEL is not None:
            try:
                _OTEL.add(1, {"context": context or "unknown"})
            except Exception:  # pragma: no cover
                pass
    return default


def get_missing_verdict_counts() -> dict[str, int]:
    with _LOCK:
        return dict(_MISSING)


def reset_missing_verdict_counts() -> None:
    with _LOCK:
        _MISSING.clear()
