"""``AIProvider`` — the provider-agnostic ABC + the ONE middleware envelope.

Phase 1A. Every concrete provider (Anthropic / OpenAI / DeepSeek) implements the
raw hooks (:meth:`AIProvider._run_tools_raw`, :meth:`AIProvider._stream_raw`,
:meth:`AIProvider.available`); the PUBLIC :meth:`AIProvider.run_tools` /
:meth:`AIProvider.stream` are **final** and wrap every call in the single shared
envelope so no provider re-implements resiliency:

    breaker.allow()                        (src.runtime.llm_circuit_breaker)
      → RoleRateLimiter.acquire()          (src.agentic_layer.model_router — reused)
        → async_retry_with_jitter(raw)     (src.agentic_layer.providers.tooling)
          → record_llm_call(...) in finally (src.runtime.llm_telemetry)
            → breaker success / failure

This module is torch-free: it never imports ``claude_provider`` or
``langchain_anthropic``. The SDKs are lazy-imported inside the concrete providers.
"""

from __future__ import annotations

import asyncio
import threading
import time
from abc import ABC, abstractmethod
from collections.abc import AsyncIterator
from typing import TYPE_CHECKING

from src.agentic_layer.model_router import RoleRateLimiter
from src.agentic_layer.providers.tooling import (
    AssistantTurn,
    ToolSpec,
    Transcript,
    async_retry_with_jitter,
)
from src.runtime.llm_circuit_breaker import get_llm_breaker
from src.runtime.llm_telemetry import record_llm_call

if TYPE_CHECKING:  # avoid an import cycle (compat imports base under TYPE_CHECKING)
    from src.agentic_layer.providers.compat import LangChainCompat


class ProviderUnavailable(Exception):
    """Raised when a provider cannot serve a call (missing key, breaker open,
    SDK not installed). The factory catches it to degrade to the next candidate."""


# Per-(provider,model,role) rate limiters, reusing the model_router limiter.
_LIMITERS: dict[str, RoleRateLimiter] = {}
_LIMITER_LOCK = threading.Lock()


def _limiter_for(key: str, rpm: int = 0) -> RoleRateLimiter:
    with _LIMITER_LOCK:
        limiter = _LIMITERS.get(key)
        if limiter is None:
            limiter = RoleRateLimiter(rpm)
            _LIMITERS[key] = limiter
        return limiter


class AIProvider(ABC):
    """Provider-agnostic chat/tool-use interface.

    Subclasses set ``name`` / ``supports_tools`` and implement the raw hooks. The
    envelope (breaker → limiter → retry → telemetry) is implemented once here.
    """

    name: str = "base"
    supports_tools: bool = False

    def __init__(
        self,
        *,
        model: str,
        role: str,
        max_tokens: int | None = None,
        temperature: float | None = 0.0,
        rpm: int = 0,
    ) -> None:
        self.model = model
        self.role = role
        self.max_tokens = max_tokens
        self.temperature = temperature
        self.rpm = rpm

    # ── Raw hooks (implemented per provider) ─────────────────────────────
    @abstractmethod
    async def _run_tools_raw(
        self,
        *,
        system: str,
        transcript: Transcript,
        tools: list[ToolSpec],
        tool_choice: str = "auto",
    ) -> AssistantTurn:
        """Do the actual provider call and return a parsed :class:`AssistantTurn`."""

    @abstractmethod
    def _stream_raw(
        self,
        *,
        system: str,
        transcript: Transcript,
        tools: list[ToolSpec] | None = None,
    ) -> AsyncIterator[str]:
        """Yield text deltas for a streaming completion."""

    @abstractmethod
    def available(self) -> bool:
        """True if the provider is configured (key present). Never makes a call."""

    # ── Public, final middleware envelope ────────────────────────────────
    async def run_tools(
        self,
        *,
        system: str = "",
        transcript: Transcript,
        tools: list[ToolSpec] | None = None,
        tool_choice: str = "auto",
    ) -> AssistantTurn:
        """Run one tool-use turn through the shared resiliency envelope."""
        tools = tools or []
        breaker = get_llm_breaker(self.role)
        if not breaker.allow():
            raise ProviderUnavailable(
                f"{self.name} circuit breaker is OPEN for role={self.role!r}."
            )
        limiter = _limiter_for(f"{self.name}:{self.model}:{self.role}", self.rpm)
        await asyncio.to_thread(limiter.acquire)

        t0 = time.perf_counter()
        ok = False
        in_tok = out_tok = 0
        try:

            async def _call() -> AssistantTurn:
                return await self._run_tools_raw(
                    system=system,
                    transcript=transcript,
                    tools=tools,
                    tool_choice=tool_choice,
                )

            turn = await async_retry_with_jitter(_call)
            ok = True
            if turn.usage:
                in_tok, out_tok = turn.usage
            breaker.record_success()
            return turn
        except Exception:
            breaker.record_failure()
            raise
        finally:
            record_llm_call(
                provider=self.name,
                model=self.model,
                role=self.role,
                input_tokens=in_tok,
                output_tokens=out_tok,
                latency_ms=(time.perf_counter() - t0) * 1000.0,
                ok=ok,
            )

    async def stream(
        self,
        *,
        system: str = "",
        transcript: Transcript,
        tools: list[ToolSpec] | None = None,
    ) -> AsyncIterator[str]:
        """Stream text deltas through the envelope (breaker + limiter + telemetry).

        No retry is applied to streaming (re-running a partially-emitted stream
        would duplicate output) — this mirrors the legacy ``FallbackChatModel``.
        """
        breaker = get_llm_breaker(self.role)
        if not breaker.allow():
            raise ProviderUnavailable(
                f"{self.name} circuit breaker is OPEN for role={self.role!r}."
            )
        limiter = _limiter_for(f"{self.name}:{self.model}:{self.role}", self.rpm)
        await asyncio.to_thread(limiter.acquire)

        t0 = time.perf_counter()
        ok = False
        try:
            async for chunk in self._stream_raw(
                system=system, transcript=transcript, tools=tools
            ):
                yield chunk
            ok = True
            breaker.record_success()
        except Exception:
            breaker.record_failure()
            raise
        finally:
            record_llm_call(
                provider=self.name,
                model=self.model,
                role=self.role,
                input_tokens=0,
                output_tokens=0,
                latency_ms=(time.perf_counter() - t0) * 1000.0,
                ok=ok,
            )

    # ── LangChain-compat shim ────────────────────────────────────────────
    def as_chat_model(self) -> LangChainCompat:
        """Return a ``.invoke``/``.with_structured_output``/``.stream`` shim so
        existing LangChain-style call-sites can consume this provider unchanged."""
        from src.agentic_layer.providers.compat import LangChainCompat

        return LangChainCompat(self)

    def __repr__(self) -> str:  # pragma: no cover - debug aid
        return (
            f"{type(self).__name__}(name={self.name!r}, model={self.model!r}, "
            f"role={self.role!r}, supports_tools={self.supports_tools})"
        )


def reset_rate_limiters() -> None:
    """Drop the process-wide limiter registry (tests)."""
    with _LIMITER_LOCK:
        _LIMITERS.clear()


__all__ = ["AIProvider", "ProviderUnavailable", "reset_rate_limiters"]
