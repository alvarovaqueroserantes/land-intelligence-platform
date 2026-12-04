"""Robust, observable JSON extraction from LLM output (Phase 2 — D-022).

The agentic layer parses raw model text into JSON in many places via ad-hoc
``json.loads(content[content.find("{"):...])`` / regex, returning an empty
result **silently** on failure — a silent recall-killer (dropped candidates,
empty verifier verdicts) that never shows in logs. This module centralizes a
robust extractor (direct → fenced ```json``` → balanced-brace span) and makes
every parse failure a **counted, logged, OTel-exported** event so it is visible.

Behavior at call sites is unchanged on success and on the empty-fallback; the
only difference is that failures are now observable and the extraction is more
tolerant of fences / prose-wrapped JSON.
"""
from __future__ import annotations

import json
import logging
import threading
from typing import Any

logger = logging.getLogger(__name__)

_LOCK = threading.Lock()
_PARSE_FAILURES: dict[str, int] = {}


def _otel_counter():
    try:
        from opentelemetry import metrics

        return metrics.get_meter("arx.llm").create_counter("llm.json_parse_error")
    except Exception:  # pragma: no cover - OTel absent/not configured
        return None


_OTEL = _otel_counter()


def coerce_text(response: Any) -> str:
    """Normalize an LLM response to text: handles `.content`, list-of-parts, str."""
    if response is None:
        return ""
    text = getattr(response, "content", None)
    if text is None:
        text = response
    if isinstance(text, list):
        text = "".join(
            str(part.get("text", "") if isinstance(part, dict) else part) for part in text
        )
    return str(text).strip()


def _strip_fences(text: str) -> str:
    t = text.strip()
    if t.startswith("```"):
        newline = t.find("\n")
        t = t[newline + 1 :] if newline != -1 else t
        t = t.strip()
        if t.endswith("```"):
            t = t[:-3].strip()
    return t


def _balanced_span(text: str, open_ch: str, close_ch: str) -> str | None:
    start = text.find(open_ch)
    if start == -1:
        return None
    depth = 0
    for i in range(start, len(text)):
        ch = text[i]
        if ch == open_ch:
            depth += 1
        elif ch == close_ch:
            depth -= 1
            if depth == 0:
                return text[start : i + 1]
    end = text.rfind(close_ch)  # unbalanced (truncated) → best-effort
    return text[start : end + 1] if end > start else None


def _type_ok(value: Any, expect: type | None) -> bool:
    return expect is None or isinstance(value, expect)


def extract_json(text: Any, *, expect: type | None = None) -> Any | None:
    """Extract JSON from `text`. Returns None if nothing of `expect` type parses.

    Strategies, in order: direct json.loads → strip ```fences``` → balanced
    `[...]`/`{...}` span (matched to `expect` when given, else both).
    """
    if not isinstance(text, str):
        text = str(text)
    stripped = _strip_fences(text)
    if not stripped:
        return None

    try:
        value = json.loads(stripped)
        if _type_ok(value, expect):
            return value
    except Exception:
        pass

    # Choose delimiter(s): the requested type, else the earliest top-level
    # structure in the text (so a nested [...] inside an object isn't grabbed).
    if expect is list:
        delimiters = [("[", "]")]
    elif expect is dict:
        delimiters = [("{", "}")]
    else:
        positions = []
        for open_ch, close_ch in (("{", "}"), ("[", "]")):
            idx = stripped.find(open_ch)
            if idx != -1:
                positions.append((idx, open_ch, close_ch))
        positions.sort(key=lambda p: p[0])
        delimiters = [(o, c) for _, o, c in positions]

    for open_ch, close_ch in delimiters:
        span = _balanced_span(stripped, open_ch, close_ch)
        if not span:
            continue
        try:
            value = json.loads(span)
            if _type_ok(value, expect):
                return value
        except Exception:
            continue
    return None


def _record_parse_failure(context: str) -> None:
    with _LOCK:
        _PARSE_FAILURES[context] = _PARSE_FAILURES.get(context, 0) + 1
    logger.warning("LLM JSON parse failed (context=%s)", context or "unknown")
    if _OTEL is not None:
        try:
            _OTEL.add(1, {"context": context or "unknown"})
        except Exception:  # pragma: no cover
            pass


def loud_extract_json(response: Any, *, expect: type | None = None, context: str = "") -> Any | None:
    """Coerce an LLM response to text, extract JSON, and RECORD failures (D-022).

    Returns the parsed value or None. On None, increments an observable parse-
    failure counter (and OTel metric) so silent recall loss becomes visible.
    """
    value = extract_json(coerce_text(response), expect=expect)
    if value is None:
        _record_parse_failure(context)
    return value


def get_parse_failures() -> dict[str, int]:
    with _LOCK:
        return dict(_PARSE_FAILURES)


def reset_parse_failures() -> None:
    with _LOCK:
        _PARSE_FAILURES.clear()
