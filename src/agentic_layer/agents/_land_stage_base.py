"""Shared base for the LandIntel 5-step Discovery DAG stage agents.

Each discovery stage (CatalystScout, TopologyVoid, MarketSweep, GeoAuditVision,
RelationalKGGraft) is a *specialist with its own token isolation* — its own
rate-limiter and its own per-run budget envelope, so a noisy stage cannot
starve the others' API quota (the doc's "Maintain Token Isolation" rule).

This base deliberately does NOT subclass
``src.agentic_layer.specialists._base.SpecialistAgent``: that class is the
*land-valuation* contract (``estimate_land_value`` → GDV verdict) bound to a desk,
whereas a discovery stage implements ``execute(state) -> dict``. Mixing the two
would force every stage to carry a meaningless ``estimate_land_value`` /
``optimizer_category``. Keeping them separate preserves the specialist contract
and gives the stages a single, honest base.

The ``execute`` contract every stage follows::

    async def execute(self, state: dict[str, Any]) -> dict[str, Any]:
        # reads/writes keys on the orchestrator state dict; returns a dict that
        # always carries an ``agent_reports`` entry keyed by ``self._agent_name``.

Graceful degradation is mandatory: with no API keys configured every stage
must return an empty-but-valid result (status ``ok`` / ``degraded``) and never
raise — the orchestrator chains 1→5 over a single state dict and a missing key
must not abort the run.
"""
from __future__ import annotations

import asyncio
import os
import time
from collections.abc import Awaitable, Callable
from typing import Any, TypeVar

from src.config.logger import get_logger

logger = get_logger("LandStageAgent")

_T = TypeVar("_T")


def _float_env(name: str, default: float) -> float:
    raw = os.getenv(name)
    if raw is None or not str(raw).strip():
        return default
    try:
        return float(raw)
    except ValueError:
        return default


def _int_env(name: str, default: int) -> int:
    raw = os.getenv(name)
    if raw is None or not str(raw).strip():
        return default
    try:
        return int(raw)
    except ValueError:
        return default


class CallBudgetExceeded(Exception):
    """Raised when :meth:`LandStageAgent.call_with_budget` exhausts every retry.

    Carries the underlying cause so the stage's try/except can log it and degrade
    to an empty-but-valid result (the DAG never aborts on a single provider call).
    """

    def __init__(self, provider: str, attempts: int, cause: BaseException | None) -> None:
        self.provider = provider
        self.attempts = attempts
        self.cause = cause
        super().__init__(
            f"{provider}: all {attempts} attempt(s) failed"
            + (f" (last error: {cause})" if cause is not None else "")
        )


class TokenBucketRateLimiter:
    """In-memory token bucket — per-stage API rate limiting (token isolation).

    One instance per stage agent, never shared, so each stage governs only its
    own external calls.
    """

    def __init__(self, rpm: int = 60) -> None:
        self._rate = max(1.0, float(rpm)) / 60.0  # tokens per second
        self._capacity = max(1.0, float(rpm))
        self._tokens = self._capacity
        self._last_refill = time.monotonic()

    def _refill(self) -> None:
        now = time.monotonic()
        elapsed = now - self._last_refill
        self._tokens = min(self._capacity, self._tokens + elapsed * self._rate)
        self._last_refill = now

    async def acquire(self) -> None:
        while True:
            self._refill()
            if self._tokens >= 1.0:
                self._tokens -= 1.0
                return
            await asyncio.sleep(0.05)


def _record_llm_to_telemetry(*, ok: bool) -> None:
    """Best-effort record of an LLM call to the global telemetry sink.

    Called from ``call_with_budget(provider=\"llm\")`` so every LandIntel
    LLM call (MarketSweep filter, deep extraction, valuation) increments the
    cockpit Monitor tab's LLM call counter. Never raises."""
    try:
        from src.runtime.llm_telemetry import record_llm_call

        record_llm_call(
            provider="deepseek",
            model=os.environ.get("REOS_DEEPSEEK_MODEL", "deepseek-chat"),
            input_tokens=0,
            output_tokens=0,
            cost_usd=0.0001,
            status="ok" if ok else "failed",
        )
    except Exception:
        pass


class LandStageAgent:
    """Base for a LandIntel discovery stage with its own token isolation.

    Subclasses set ``_agent_name`` and implement ``execute``. The base owns the
    per-stage rate-limiter and a simple USD budget counter so a stage can stop
    spending before it overruns its envelope (the doc's per-agent budget).
    """

    #: stable stage key used in ``agent_reports`` and orchestrator routing.
    _agent_name: str = "land_stage"

    #: default hard per-call timeout (seconds) for ``call_with_budget``; an
    #: operator can widen/narrow it via ``REOS_LAND_STAGE_CALL_TIMEOUT_SECONDS``.
    _DEFAULT_CALL_TIMEOUT_S: float = 30.0
    #: default retry count (total attempts = retries + 1); env-tunable via
    #: ``REOS_LAND_STAGE_CALL_RETRIES``.
    _DEFAULT_CALL_RETRIES: int = 2
    #: default initial backoff (seconds), doubled each retry (capped); env-tunable
    #: via ``REOS_LAND_STAGE_CALL_BACKOFF_SECONDS``.
    _DEFAULT_CALL_BACKOFF_S: float = 0.5

    def __init__(self, *, rpm: int = 60, daily_budget_usd: float | None = None) -> None:
        self._rate_limiter = TokenBucketRateLimiter(rpm=rpm)
        self._budget_usd_spent = 0.0
        self._daily_budget_usd = (
            float(daily_budget_usd) if daily_budget_usd is not None else 0.0
        )
        # Phase 2 — flag-gated catalog governance (injected by the orchestrator).
        # None until injected; flag OFF ⇒ never injected ⇒ every helper below is a
        # byte-identical no-op that defers to the stage's legacy builder/prompt.
        self._catalog_tier: str | None = None
        self._catalog_role: str = ""
        self._catalog_system_prompt: str | None = None

    # ── catalog governance (Phase 2; REOS_CATALOG_GOVERNS_DISCOVERY) ──────────

    @staticmethod
    def _catalog_governs_discovery() -> bool:
        from src.runtime.backbone_flags import backbone_flag_enabled

        return backbone_flag_enabled("REOS_CATALOG_GOVERNS_DISCOVERY")

    def apply_catalog_definition(
        self, tier: str | None, role: str = "", system_prompt: str | None = None
    ) -> None:
        """Inject this stage's catalog definition (called by the orchestrator when
        the flag is on). Purely additive — it only feeds :meth:`_resolve_llm` and
        :meth:`_with_role`; it never touches topology or ordering."""
        self._catalog_tier = (tier or "").strip() or None
        self._catalog_role = role or ""
        self._catalog_system_prompt = system_prompt

    def _resolve_llm(self, legacy_builder: Callable[[], _T]) -> _T | None:
        """Return a chat model for this stage.

        Flag OFF (or no injected definition) → ``legacy_builder()`` unchanged
        (byte-identical). Flag ON → build via the catalog tier through the unified
        provider layer, degrading to ``legacy_builder()`` on any error so a
        routing hiccup never disables a stage."""
        if self._catalog_governs_discovery() and self._catalog_tier:
            try:
                from src.agentic_layer.catalog.tier_map import resolve_provider_for_tier

                # Honour the operator's explicit discovery LLM family
                # (REOS_LANDINTEL_LLM_PROVIDER) even under catalog governance —
                # otherwise the provider layer's auto order (anthropic→openai→
                # deepseek) silently overrides a deliberate DeepSeek choice and can
                # route to a present-but-invalid Claude key.
                from src.agentic_layer.services.landintel_llm_clients import (
                    landintel_llm_provider,
                )

                family = landintel_llm_provider()  # "deepseek" | "claude"
                provider_pref = "deepseek" if family == "deepseek" else "anthropic"
                provider = resolve_provider_for_tier(
                    self._catalog_tier,
                    role=f"discovery_{self._agent_name}",
                    provider=provider_pref,
                )
                return provider.as_chat_model()  # type: ignore[return-value]
            except Exception as exc:  # noqa: BLE001 — degrade to the legacy builder
                logger.info(
                    "%s catalog LLM resolve failed (%s); using legacy builder.",
                    self._agent_name, exc,
                )
        return legacy_builder()

    def _with_role(self, base_prompt: str) -> str:
        """Return this stage's system prompt.

        Flag OFF (or no injected definition) → ``base_prompt`` unchanged. Flag ON
        → a full ``system_prompt`` override replaces it, and the additive ``role``
        is prepended. The seed carries ``role=""`` + ``system_prompt=null`` so
        flag-ON is byte-identical until an operator edits the definition."""
        if not self._catalog_governs_discovery():
            return base_prompt
        if not self._catalog_role and self._catalog_system_prompt is None:
            return base_prompt
        base = (
            self._catalog_system_prompt
            if self._catalog_system_prompt is not None
            else base_prompt
        )
        return f"{self._catalog_role}\n\n{base}" if self._catalog_role else base

    # ── budget helpers ────────────────────────────────────────────────────

    def _budget_exhausted(self) -> bool:
        """True when a positive daily budget has been fully consumed.

        A zero/negative ``_daily_budget_usd`` means *uncapped* (the planning
        default for offline/dry runs), so this returns False there."""
        return self._daily_budget_usd > 0.0 and self._budget_usd_spent >= self._daily_budget_usd

    def _charge(self, usd: float) -> None:
        self._budget_usd_spent += max(0.0, float(usd))

    # ── resilience: retry + hard timeout, with provider-health recording ──

    async def call_with_budget(
        self,
        fn: Callable[[], Awaitable[_T]],
        *,
        provider: str,
        timeout: float | None = None,
        retries: int | None = None,
        backoff: float | None = None,
        record_health: bool = True,
    ) -> _T:
        """Run an awaitable provider/LLM call with a hard timeout + bounded
        exponential-backoff retry, recording the outcome to the rolling
        :class:`ProviderHealthEmitter` so the live discovery breaker can read it.

        This is the single place LandIntel discovery calls are made resilient
        (the spec's "centralise resilience"): a hung HTTP call is cut off by
        ``asyncio.wait_for`` rather than stalling the whole cell, and transient
        5xx/timeouts get a couple of backed-off retries before the call is
        declared a failure.

        Contract:
          * ``fn`` is a zero-arg coroutine factory (use a ``lambda`` / closure so
            each retry issues a *fresh* call).
          * On the first success the result is returned and a single
            ``record_success(provider)`` is emitted.
          * On exhausting all attempts a single ``record_failure(provider)`` is
            emitted and :class:`CallBudgetExceeded` is raised — the caller's
            existing per-stage try/except degrades to an empty-but-valid result,
            so the DAG never aborts on one provider call.

        Defaults are env-tunable (``REOS_LAND_STAGE_CALL_{TIMEOUT_SECONDS,
        RETRIES,BACKOFF_SECONDS}``) and conservative enough that the offline /
        keyless dry run (which never calls this) is unaffected.
        """
        eff_timeout = (
            float(timeout)
            if timeout is not None
            else _float_env("REOS_LAND_STAGE_CALL_TIMEOUT_SECONDS", self._DEFAULT_CALL_TIMEOUT_S)
        )
        eff_retries = max(
            0,
            int(retries)
            if retries is not None
            else _int_env("REOS_LAND_STAGE_CALL_RETRIES", self._DEFAULT_CALL_RETRIES),
        )
        eff_backoff = max(
            0.0,
            float(backoff)
            if backoff is not None
            else _float_env("REOS_LAND_STAGE_CALL_BACKOFF_SECONDS", self._DEFAULT_CALL_BACKOFF_S),
        )
        attempts = eff_retries + 1
        last_exc: BaseException | None = None

        for attempt in range(attempts):
            try:
                if eff_timeout > 0:
                    result = await asyncio.wait_for(fn(), timeout=eff_timeout)
                else:
                    result = await fn()
            except asyncio.CancelledError:  # never swallow cancellation
                raise
            except (TimeoutError, Exception) as exc:  # noqa: BLE001 — bounded retry
                last_exc = exc
                if attempt < attempts - 1:
                    sleep_s = eff_backoff * (2**attempt)
                    logger.warning(
                        "%s call failed (attempt %d/%d): %s — retrying in %.2fs",
                        provider, attempt + 1, attempts, exc, sleep_s,
                    )
                    if sleep_s > 0:
                        await asyncio.sleep(sleep_s)
                    continue
                break
            else:
                if record_health:
                    self._record_provider_outcome(provider, ok=True)
                # Record LLM calls to global telemetry so the cockpit Monitor
                # tab shows real call counts + spend (was always 0 because
                # only claude_provider.py called record_llm_call, not DeepSeek).
                if provider == "llm":
                    _record_llm_to_telemetry(ok=True)
                return result

        if record_health:
            self._record_provider_outcome(provider, ok=False)
        if provider == "llm":
            _record_llm_to_telemetry(ok=False)
        raise CallBudgetExceeded(provider, attempts, last_exc)

    @staticmethod
    def _record_provider_outcome(provider: str, *, ok: bool) -> None:
        """Best-effort rolling-health emit. Never raises (telemetry is optional)."""
        try:
            from src.runtime.provider_health_emitter import get_provider_health_emitter

            emitter = get_provider_health_emitter()
            if ok:
                emitter.record_success(provider)
            else:
                emitter.record_failure(provider)
        except Exception:  # noqa: BLE001 — health recording must never break a call
            pass

    # ── small env helper (kept here so stages don't each re-implement it) ──

    @staticmethod
    def _env(name: str, default: str = "") -> str:
        return os.getenv(name, default)


    async def execute(self, state: dict[str, Any]) -> dict[str, Any]:  # pragma: no cover
        raise NotImplementedError(
            f"{type(self).__name__} must implement async execute(state)"
        )

    # ── shared report builder ──────────────────────────────────────────────

    def _report(
        self,
        *,
        status: str,
        summary: str,
        findings: list[Any] | None = None,
        tool_calls: int = 0,
        data: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        return {
            self._agent_name: {
                "agent_name": type(self).__name__,
                "status": status,
                "summary": summary,
                "findings": findings or [],
                "recommendations": [],
                "tool_calls_made": int(tool_calls),
                "data": data or {},
            }
        }


__all__ = ["LandStageAgent", "TokenBucketRateLimiter", "CallBudgetExceeded"]
