"""Behavioral-test harness for the agentic layer (Phase 3 — D-051 foundation).

The graph agents acquire their model through factory seams
(`graph.tools.llm_factory.get_*_llm`, `services.landintel_llm_clients`). Tests
monkeypatch those seams with a `FakeLLM` so agent *behavior* (parsing, routing,
fallback) can be asserted offline — replacing the brittle source-text "wiring"
assertions that pin implementation spelling.

Example:
    fake = FakeLLM("Strong thesis. [PROCEED]")
    monkeypatch.setattr(cfo_agent, "get_debate_llm", lambda **_: fake)
    out = cfo_argue(projection, master_plan, sensitivity)
    assert out["recommendation"] == "PROCEED"
"""
from __future__ import annotations

from types import SimpleNamespace
from typing import Any


class FakeLLM:
    """Minimal stand-in for a LangChain chat model.

    `invoke()` returns an object with a `.content` attribute (str or the given
    structured value). Pass `raises=` to simulate a provider failure, or
    `structured=` to back `with_structured_output().invoke()`.
    """

    def __init__(
        self,
        content: Any = "",
        *,
        raises: BaseException | None = None,
        structured: Any = None,
        usage: dict[str, int] | None = None,
    ) -> None:
        self._content = content
        self._raises = raises
        self._structured = structured
        self._usage = usage or {}
        self.calls: list[Any] = []

    def invoke(self, messages: Any) -> Any:
        self.calls.append(messages)
        if self._raises is not None:
            raise self._raises
        msg = SimpleNamespace(content=self._content)
        if self._usage:
            msg.usage_metadata = dict(self._usage)
        return msg

    def with_structured_output(self, _schema: Any, **_kw: Any) -> Any:
        # Structured contract: invoke() returns the structured value DIRECTLY
        # (a Pydantic instance / dict), not a message wrapper.
        parent = self

        class _Structured:
            def invoke(self, messages: Any) -> Any:
                parent.calls.append(messages)
                if parent._raises is not None:
                    raise parent._raises
                return parent._structured

        return _Structured()

    @property
    def call_count(self) -> int:
        return len(self.calls)


def patch_factory(monkeypatch, module: Any, attr: str, fake: Any) -> None:
    """Patch a `get_*_llm`-style factory name imported into an agent module."""
    monkeypatch.setattr(module, attr, lambda *a, **k: fake)
