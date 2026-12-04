"""Record/replay cassettes at the LLM-factory seam (Phase 3 unlock).

Lets the full discovery→qualify→tribunal agent path run **deterministically
offline** so the god-file decomposition (and the deferred typed-verdict /
structured-output changes) can be validated by behavior, not source text, and
without a live API.

Every model is built through ``claude_provider.build_claude_chat_model``; that
return value is wrapped with :func:`maybe_wrap`, which is a no-op unless cassette
mode is enabled (so production/dev behavior is unchanged by default):

    REOS_LLM_CASSETTE_MODE = off (default) | record | replay
    REOS_LLM_CASSETTE      = path to the cassette JSON

Record once against the live providers, then replay in CI:

    REOS_LLM_CASSETTE_MODE=record REOS_LLM_CASSETTE=cassettes/agent.json  <run>
    REOS_LLM_CASSETTE_MODE=replay REOS_LLM_CASSETTE=cassettes/agent.json  pytest ...
"""
from __future__ import annotations

import hashlib
import json
import os
import threading
from pathlib import Path
from types import SimpleNamespace
from typing import Any

_LOCK = threading.Lock()
_STORE: dict[str, Any] | None = None


class CassetteMiss(RuntimeError):
    """Raised in replay mode when no recording matches the request."""


def cassette_mode() -> str:
    return os.getenv("REOS_LLM_CASSETTE_MODE", "off").strip().lower()


def cassette_enabled() -> bool:
    return cassette_mode() in {"record", "replay"}


def _path() -> Path | None:
    raw = os.getenv("REOS_LLM_CASSETTE", "").strip()
    return Path(raw) if raw else None


def _load() -> dict[str, Any]:
    global _STORE
    if _STORE is None:
        path = _path()
        if path and path.exists():
            try:
                _STORE = json.loads(path.read_text(encoding="utf-8"))
            except Exception:
                _STORE = {}
        else:
            _STORE = {}
    return _STORE


def _save() -> None:
    path = _path()
    if path is not None and _STORE is not None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(_STORE, indent=2, sort_keys=True), encoding="utf-8")


def reset_cassette() -> None:
    """Drop the in-memory cassette so the next access reloads from disk (tests)."""
    global _STORE
    with _LOCK:
        _STORE = None


def _serialize_messages(messages: Any) -> str:
    def part(m: Any) -> dict[str, Any]:
        return {"type": type(m).__name__, "content": getattr(m, "content", m)}

    try:
        seq = list(messages) if isinstance(messages, (list, tuple)) else [messages]
        return json.dumps([part(m) for m in seq], sort_keys=True, default=str)
    except Exception:
        return str(messages)


def _key(role: str, messages: Any, *, structured: str | None = None) -> str:
    raw = json.dumps(
        {"role": role, "structured": structured, "messages": _serialize_messages(messages)},
        sort_keys=True,
        default=str,
    )
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def _to_jsonable(obj: Any) -> Any:
    if hasattr(obj, "model_dump"):
        try:
            return obj.model_dump(mode="json")
        except Exception:
            return obj.model_dump()
    return obj


class _CassetteModel:
    def __init__(self, inner: Any, role: str) -> None:
        self.inner = inner
        self.role = role

    def invoke(self, messages: Any) -> Any:
        mode = cassette_mode()
        key = _key(self.role, messages)
        if mode == "replay":
            with _LOCK:
                rec = _load().get(key)
            if rec is None:
                raise CassetteMiss(f"no cassette entry (role={self.role}, key={key[:12]})")
            msg = SimpleNamespace(content=rec.get("content", ""))
            if rec.get("usage"):
                msg.usage_metadata = rec["usage"]
            return msg
        result = self.inner.invoke(messages)
        if mode == "record":
            with _LOCK:
                _load()[key] = {
                    "role": self.role,
                    "content": str(getattr(result, "content", "")),
                    "usage": getattr(result, "usage_metadata", {}) or {},
                }
                _save()
        return result

    def with_structured_output(self, schema: Any, **kwargs: Any) -> "_CassetteStructured":
        inner_s = self.inner.with_structured_output(schema, **kwargs) if self.inner is not None else None
        return _CassetteStructured(inner_s, self.role, schema)


class _CassetteStructured:
    def __init__(self, inner: Any, role: str, schema: Any) -> None:
        self.inner = inner
        self.role = role
        self.schema = schema

    def invoke(self, messages: Any) -> Any:
        mode = cassette_mode()
        schema_name = getattr(self.schema, "__name__", str(self.schema))
        key = _key(self.role, messages, structured=schema_name)
        if mode == "replay":
            with _LOCK:
                rec = _load().get(key)
            if rec is None:
                raise CassetteMiss(f"no structured cassette (role={self.role}, schema={schema_name})")
            data = rec.get("structured")
            try:
                return self.schema.model_validate(data)
            except Exception:
                return data
        result = self.inner.invoke(messages)
        if mode == "record":
            with _LOCK:
                _load()[key] = {"role": self.role, "schema": schema_name, "structured": _to_jsonable(result)}
                _save()
        return result


def maybe_wrap(model: Any, role: str) -> Any:
    """Wrap `model` for cassette record/replay when enabled; else return it as-is."""
    if model is None or not cassette_enabled():
        return model
    return _CassetteModel(model, role)
