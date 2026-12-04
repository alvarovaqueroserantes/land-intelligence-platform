"""TD-006 — LandIntel LLM client factory.

The legacy `LandIntelAgent` carried five different LLM-client lifecycle
methods (``_ensure_llm``, ``_ensure_triage_llm``, ``_ensure_qualify_llm``,
``_ensure_graphrag_llm``, ``_ensure_polyglot_llm``) inside the 2,900-LOC
monolith. They are now consolidated here as a single cohesive service so:

  1. The build/fallback logic can be tested without instantiating the
     full agent + all of its provider clients.
  2. New LLM-bound stages (e.g. SAR verifier prompts, tribunal critics)
     can reuse the same model/fallback envelope without copy-pasting
     env-var lookups.
  3. Future migrations (e.g. swapping to AWS Bedrock or per-tenant key
     routing) touch one file, not the agent.

Each factory method returns a *fresh* LLM client; the agent owns the
caching. This intentionally keeps backwards-compat with the existing
test suite that does:

    agent.qualify_llm = None
    _ = agent._ensure_qualify_llm()
    assert agent.qualify_llm is not None

The agent's `_ensure_*` methods now delegate the actual build to this
factory and assign the result to `self.qualify_llm` (etc.) so that
caching contract is unchanged.

Future migration targets (Phase 2 of TD-006, follow-up PRs):
  • Provider selection (``_select_maps_provider`` + chain logic) →
    fold into the existing ``MapsProviderRouter``.
  • Web search retry/fallback (``_search_web_with_*``) → fold into
    ``WebEvidenceCollector``.
  • Triage/qualification batching (``_triage_candidates``,
    ``_batch_qualify_candidates``, ``_qualify_all_candidates_concurrent``)
    → fold into ``CandidateQualifier``.
"""
from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from typing import Any, Callable

logger = logging.getLogger("LandIntelLLMClients")


def _use_landintel_provider_layer() -> bool:
    """Route LandIntel per-role LLM builders through the unified provider layer.

    Default-ON (agent-backbone): the provider layer honours REOS_AI_PROVIDER
    (DeepSeek by default). Set REOS_LANDINTEL_PROVIDER_LAYER=0 to fall back to
    the legacy per-role builders. An injected ``builder`` (the historical
    test-patch surface) or a concrete reasoning-model pin always stays on the
    legacy path regardless of this flag."""
    from src.runtime.backbone_flags import backbone_flag_enabled

    return backbone_flag_enabled("REOS_LANDINTEL_PROVIDER_LAYER")


def _provider_layer_chat(role: str, temperature: float) -> Any | None:
    """Build a compat chat model for a role via the unified provider layer, or
    ``None`` to signal the caller to fall back to the legacy builder. Honours the
    per-build ``REOS_LLM_MAX_TOKENS`` ceiling (set by the qualify/scout knobs)."""
    try:
        from src.agentic_layer.providers.factory import build_provider

        max_tokens: int | None = None
        raw = (os.getenv("REOS_LLM_MAX_TOKENS", "") or "").strip()
        if raw:
            try:
                max_tokens = int(raw)
            except ValueError:
                max_tokens = None
        provider = build_provider(role=role, temperature=temperature, max_tokens=max_tokens)
        logger.info("LandIntel %s LLM via provider layer: %s", role, provider.model)
        return provider.as_chat_model()
    except Exception as exc:  # noqa: BLE001 — never break a sweep on a routing error
        logger.warning(
            "LandIntel %s provider-layer build failed (%s) — using legacy builder.", role, exc
        )
        return None


def landintel_llm_provider() -> str:
    """Which LLM family LandIntel discovery uses: ``deepseek`` (default,
    platform-wide) or ``claude``. Read fresh each call so a per-run env override
    (``REOS_LANDINTEL_LLM_PROVIDER``, or the platform default ``REOS_AI_PROVIDER``)
    takes effect without a restart. Google Places / Brave are unaffected — this
    only routes the discovery LLM tiers (triage/qualify/graphrag/polyglot/
    specialist/scout/reasoning).

    Precedence: the discovery-specific ``REOS_LANDINTEL_LLM_PROVIDER`` wins when
    set; otherwise it inherits the platform default provider (``REOS_AI_PROVIDER``
    → DeepSeek). Anything that isn't ``claude``/``anthropic`` maps to ``deepseek``
    so DeepSeek is the default and most-used family."""
    from src.agentic_layer.providers.factory import default_provider

    raw = os.getenv("REOS_LANDINTEL_LLM_PROVIDER")
    value = (raw if raw not in (None, "") else default_provider()).strip().lower()
    return "claude" if value in {"claude", "anthropic"} else "deepseek"


def _deepseek_model_for(config: "LLMClientConfig") -> str:
    """The DeepSeek model id for a role.

    An explicit ``REOS_LANDINTEL_<ROLE>_MODEL`` that already names a DeepSeek
    model is honoured; otherwise the role's reasoning weight decides — the
    reasoning-class tiers (scout / reasoning) map to ``deepseek-reasoner`` and
    everything else (triage/qualify/graphrag/polyglot/specialist) to the
    cheaper ``deepseek-chat``. A Claude default left on the role env is ignored
    here (you can't run a Claude model on the DeepSeek endpoint)."""
    if config.primary_model.strip().lower().startswith("deepseek"):
        return config.primary_model.strip()
    if config.role in {"scout", "reasoning", "specialist_reasoning"}:
        return os.getenv("REOS_LANDINTEL_DEEPSEEK_REASONER_MODEL", "deepseek-v4-pro")
    return os.getenv("REOS_LANDINTEL_DEEPSEEK_CHAT_MODEL", "deepseek-v4-flash")


@dataclass(frozen=True)
class LLMClientConfig:
    """Frozen snapshot of the env-driven LLM config for one role.

    Keeping this immutable lets tests assert against a deterministic
    config without monkey-patching env vars between the read and the
    build step.
    """

    role: str
    primary_model: str
    fallback_model: str
    temperature: float = 0.1
    timeout_seconds: float | None = None


class LandIntelLLMClientFactory:
    """Builds the LLM clients the LandIntel agent needs.

    The factory is intentionally stateless — every call constructs a new
    client. The agent caches the result on its own attributes so the
    existing public contract (``self.llm``, ``self.triage_llm``, etc.) is
    preserved. Tests that monkeypatch ``build_reasoning_model`` or
    ``build_claude_chat_model`` at the import site still work because
    the factory imports them lazily, exactly as the original methods did.
    """

    # ------------------------------------------------------------------
    # Config readers — each returns an immutable LLMClientConfig
    # ------------------------------------------------------------------

    @staticmethod
    def triage_config() -> LLMClientConfig:
        return LLMClientConfig(
            role="triage",
            primary_model=os.getenv(
                "REOS_LANDINTEL_TRIAGE_MODEL", "claude-haiku-4-5-20251001"
            ),
            fallback_model=os.getenv(
                "REOS_LANDINTEL_TRIAGE_FALLBACK_MODEL", "gpt-4.1-nano"
            ),
            temperature=0.0,
        )

    @staticmethod
    def qualify_config() -> LLMClientConfig:
        timeout = float(
            os.getenv("REOS_LANDINTEL_QUALIFY_TIMEOUT_SECONDS", "120") or "120"
        )
        return LLMClientConfig(
            role="qualify",
            primary_model=os.getenv(
                "REOS_LANDINTEL_QUALIFY_MODEL", "claude-haiku-4-5-20251001"
            ),
            fallback_model=os.getenv(
                "REOS_LANDINTEL_QUALIFY_FALLBACK_MODEL", "gpt-4.1-mini"
            ),
            temperature=0.1,
            timeout_seconds=timeout,
        )

    @staticmethod
    def graphrag_config() -> LLMClientConfig:
        return LLMClientConfig(
            role="graphrag",
            primary_model=os.getenv(
                "REOS_LANDINTEL_GRAPHRAG_MODEL", "claude-haiku-4-5-20251001"
            ),
            fallback_model=os.getenv(
                "REOS_LANDINTEL_GRAPHRAG_FALLBACK_MODEL", "gpt-4.1-nano"
            ),
            temperature=0.1,
        )

    @staticmethod
    def polyglot_config() -> LLMClientConfig:
        return LLMClientConfig(
            role="polyglot",
            primary_model=os.getenv(
                "REOS_LANDINTEL_POLYGLOT_MODEL", "claude-haiku-4-5-20251001"
            ),
            fallback_model=os.getenv(
                "REOS_LANDINTEL_POLYGLOT_FALLBACK_MODEL", "gpt-4.1-nano"
            ),
            temperature=0.0,
        )

    # ------------------------------------------------------------------
    # Builders — each returns an LLM or None on failure
    # ------------------------------------------------------------------

    @staticmethod
    def build_reasoning_llm() -> Any:
        """Build the main reasoning LLM (drives the per-region market-intel
        extraction — the run's heaviest LLM consumer).

        Two knobs layer on top of the original ``LandIntelAgent._ensure_llm``:

          * **Lever 5** — ``REOS_LANDINTEL_REASONING_MODEL`` overrides the model
            (default keeps the Sonnet-class reasoning model). Set it to a Haiku
            id to push savings further; Lever 1's per-region cache already cuts
            this call's frequency ~6×.
          * **Lever 6** — when ``REOS_LANDINTEL_LLM_PROVIDER=deepseek`` the
            reasoning tier is served by DeepSeek, falling back to Claude if the
            DeepSeek key/endpoint is unavailable (so a run never breaks).
        """
        from src.agentic_layer.claude_provider import (
            build_claude_chat_model,
            build_reasoning_model,
            require_llm_api_key,
        )

        reasoning_model = (os.getenv("REOS_LANDINTEL_REASONING_MODEL", "") or "").strip() or None

        # Phase 1C: route the reasoning role through the unified provider layer
        # (default OFF). A concrete reasoning-model pin stays on the legacy path.
        if _use_landintel_provider_layer() and not reasoning_model:
            pl = _provider_layer_chat("reasoning", 0.1)
            if pl is not None:
                return pl

        if landintel_llm_provider() == "deepseek":
            ds_model = (
                reasoning_model
                if (reasoning_model and reasoning_model.lower().startswith("deepseek"))
                else os.getenv("REOS_LANDINTEL_DEEPSEEK_REASONER_MODEL", "deepseek-v4-pro")
            )
            try:
                from src.agentic_layer.claude_provider import build_deepseek_model

                llm = build_deepseek_model(model=ds_model, temperature=0.1, role="reasoning")
                logger.info("LandIntel reasoning LLM via DeepSeek: %s", ds_model)
                return llm
            except Exception as exc:  # noqa: BLE001 — no key → fall back to Claude below
                logger.warning(
                    "LandIntel reasoning DeepSeek init failed (%s) — falling back to Claude.",
                    exc,
                )

        require_llm_api_key()
        if reasoning_model:
            return build_claude_chat_model(model=reasoning_model, temperature=0.1)
        return build_reasoning_model(temperature=0.1)

    @staticmethod
    def build_haiku_chat_llm(
        config: LLMClientConfig,
        *,
        builder: Callable[..., Any] | None = None,
    ) -> Any | None:
        """Build a Haiku-class chat LLM with the configured fallback.

        Returns ``None`` if construction fails so the caller can fall
        back to the main reasoning LLM (the existing pattern preserved
        from the agent).

        ``builder`` lets the agent pass through the module-level
        ``build_claude_chat_model`` binding so the historical patch
        surface (``patch.object("src.agentic_layer.land_intel_agent.
        build_claude_chat_model", ...)``) keeps working in the existing
        Phase-17 regression tests. When ``builder`` is omitted, the
        factory imports the canonical entry from ``claude_provider`` —
        unless ``REOS_LANDINTEL_LLM_PROVIDER=deepseek``, in which case it
        builds a DeepSeek model and (on a missing key) returns ``None`` so
        the caller falls back to the Claude reasoning LLM. An injected
        ``builder`` always wins, so tests are unaffected by the switch.
        """
        # Phase 1C: an injected ``builder`` always stays legacy (preserves the
        # historical test-patch surface); otherwise the flag routes this role
        # through the unified provider layer (default OFF).
        if builder is None and _use_landintel_provider_layer():
            pl = _provider_layer_chat(config.role, config.temperature)
            if pl is not None:
                return pl
        if builder is None and landintel_llm_provider() == "deepseek":
            return LandIntelLLMClientFactory._build_deepseek_chat(config)
        if builder is None:
            from src.agentic_layer.claude_provider import (
                build_claude_chat_model as builder,
            )

        try:
            kwargs: dict[str, Any] = {
                "model": config.primary_model,
                "fallback_model": config.fallback_model,
                "temperature": config.temperature,
            }
            if config.timeout_seconds is not None:
                kwargs["timeout_seconds"] = config.timeout_seconds
            llm = builder(**kwargs)
            logger.info(
                "LandIntel %s LLM: %s (fallback: %s%s)",
                config.role,
                config.primary_model,
                config.fallback_model,
                (
                    f", timeout: {config.timeout_seconds:.0f}s"
                    if config.timeout_seconds is not None
                    else ""
                ),
            )
            return llm
        except Exception as exc:  # noqa: BLE001 — surface to caller as None
            logger.warning(
                "LandIntel %s LLM init failed (%s) — caller should fall back.",
                config.role,
                exc,
            )
            return None

    @staticmethod
    def _build_deepseek_chat(config: LLMClientConfig) -> Any | None:
        """Build a DeepSeek chat model for a role (Lever 6).

        Returns ``None`` on any failure — most importantly a missing
        ``DEEPSEEK_API_KEY`` (``build_deepseek_model`` raises) — so the caller's
        existing ``or fallback()`` path quietly reverts to the Claude reasoning
        LLM. DeepSeek ignores the Claude ``fallback_model`` / per-call timeout
        knobs, so they are intentionally dropped here."""
        model = _deepseek_model_for(config)
        try:
            from src.agentic_layer.claude_provider import build_deepseek_model

            llm = build_deepseek_model(
                model=model, temperature=config.temperature, role=config.role
            )
            logger.info("LandIntel %s LLM via DeepSeek: %s", config.role, model)
            return llm
        except Exception as exc:  # noqa: BLE001 — no key / endpoint → caller falls back
            logger.warning(
                "LandIntel %s DeepSeek init failed (%s) — caller falls back to Claude.",
                config.role,
                exc,
            )
            return None

    # ------------------------------------------------------------------
    # Convenience facades the agent delegates to
    # ------------------------------------------------------------------

    @classmethod
    def build_triage_or_fallback(
        cls,
        fallback: Callable[[], Any],
        *,
        builder: Callable[..., Any] | None = None,
    ) -> Any:
        llm = cls.build_haiku_chat_llm(cls.triage_config(), builder=builder)
        return llm if llm is not None else fallback()

    @classmethod
    def build_qualify_or_fallback(
        cls,
        fallback: Callable[[], Any],
        *,
        builder: Callable[..., Any] | None = None,
    ) -> Any:
        """P9.B-fix · I1 — Build the qualify LLM with 16 384 output tokens.

        The qualify role consumes batches of up to ~25 candidate dossiers
        per call and the structured-output schema ``BatchQualificationResult``
        is verbose (per-candidate reasoning + tier + provenance). The
        Sonnet-4.6 / Haiku-4.5 default of ``REOS_LLM_MAX_TOKENS=4096``
        truncated every qualify batch in run ``20260603T063844Z`` (the
        Google-Places-primary Example Site sweep), raising a max_tokens stop-
        reason error and dropping the candidates to the deterministic
        floor. We mirror the G1 Scout pattern: temporarily bump the env
        ceiling for the duration of the build, then restore the
        operator's value. Operators can override the ceiling via
        ``REOS_LANDINTEL_QUALIFY_MAX_TOKENS``.
        """
        qualify_max_tokens = int(
            os.getenv("REOS_LANDINTEL_QUALIFY_MAX_TOKENS", "16384") or "16384"
        )
        previous = os.environ.get("REOS_LLM_MAX_TOKENS")
        os.environ["REOS_LLM_MAX_TOKENS"] = str(qualify_max_tokens)
        try:
            llm = cls.build_haiku_chat_llm(cls.qualify_config(), builder=builder)
        finally:
            if previous is None:
                os.environ.pop("REOS_LLM_MAX_TOKENS", None)
            else:
                os.environ["REOS_LLM_MAX_TOKENS"] = previous
        return llm if llm is not None else fallback()

    @classmethod
    def build_graphrag_or_fallback(
        cls,
        fallback: Callable[[], Any],
        *,
        builder: Callable[..., Any] | None = None,
    ) -> Any:
        llm = cls.build_haiku_chat_llm(cls.graphrag_config(), builder=builder)
        return llm if llm is not None else fallback()

    @classmethod
    def build_polyglot_or_none(
        cls,
        *,
        builder: Callable[..., Any] | None = None,
    ) -> Any | None:
        """Polyglot is best-effort — the agent uses ``None`` to skip
        translation rather than fail the whole sweep."""
        return cls.build_haiku_chat_llm(cls.polyglot_config(), builder=builder)

    @staticmethod
    def scout_config() -> "LLMClientConfig":
        """P9.B-fix · G1 — Dedicated config for the discovery-plan Scout.

        The Scout emits a structured plan with 6 targets × 10-15 queries
        each (~10 KB of JSON), plus a long system prompt that includes
        the per-category query lexicon. The qualify-class default of
        ``REOS_LLM_MAX_TOKENS=4096`` truncated this in run
        ``20260602T115015Z`` and the output-parser raised a
        max_tokens stop-reason error; the silent fallback then shipped
        14 candidates all tagged with a single fallback category.

        This config gives the Scout 16 384 output tokens and a 120-
        second timeout. Operators can override either via env.
        """
        timeout = float(
            os.getenv("REOS_LANDINTEL_SCOUT_TIMEOUT_SECONDS", "120") or "120"
        )
        return LLMClientConfig(
            role="scout",
            primary_model=os.getenv(
                "REOS_LANDINTEL_SCOUT_MODEL", "claude-sonnet-4-6"
            ),
            fallback_model=os.getenv(
                "REOS_LANDINTEL_SCOUT_FALLBACK_MODEL", "gpt-4o"
            ),
            temperature=0.1,
            timeout_seconds=timeout,
        )

    @classmethod
    def build_scout_llm(
        cls,
        *,
        builder: Callable[..., Any] | None = None,
    ) -> Any | None:
        """P9.B-fix · G1 — Build the Scout LLM with 16 384 output tokens.

        Temporarily sets ``REOS_LLM_MAX_TOKENS=16384`` for the duration
        of the build so the underlying ``build_claude_chat_model`` picks
        up the higher ceiling. We restore the operator's value after
        the build so other roles keep their defaults.
        """
        scout_max_tokens = int(
            os.getenv("REOS_LANDINTEL_SCOUT_MAX_TOKENS", "16384") or "16384"
        )
        previous = os.environ.get("REOS_LLM_MAX_TOKENS")
        os.environ["REOS_LLM_MAX_TOKENS"] = str(scout_max_tokens)
        try:
            return cls.build_haiku_chat_llm(cls.scout_config(), builder=builder)
        finally:
            if previous is None:
                os.environ.pop("REOS_LLM_MAX_TOKENS", None)
            else:
                os.environ["REOS_LLM_MAX_TOKENS"] = previous

    @staticmethod
    def specialist_reasoning_config() -> "LLMClientConfig":
        """P8 — Dedicated LLM config for the multi-agent specialist
        ecosystem's reasoning step. Defaults to the qualify-class
        primary (Haiku) with a slightly higher temperature for narrative
        fluency, and the qualify fallback (gpt-4.1-mini) so the brief
        actually reads like a McKinsey memo on the OpenAI degraded path
        instead of falling all the way down to nano."""
        timeout = float(
            os.getenv("REOS_LANDINTEL_SPECIALIST_TIMEOUT_SECONDS", "60") or "60"
        )
        return LLMClientConfig(
            role="specialist_reasoning",
            primary_model=os.getenv(
                "REOS_LANDINTEL_SPECIALIST_MODEL", "claude-haiku-4-5-20251001"
            ),
            fallback_model=os.getenv(
                "REOS_LANDINTEL_SPECIALIST_FALLBACK_MODEL", "gpt-4.1-mini"
            ),
            temperature=0.25,
            timeout_seconds=timeout,
        )

    @classmethod
    def build_specialist_reasoning_llm(
        cls,
        *,
        builder: Callable[..., Any] | None = None,
    ) -> Any | None:
        """Build the specialist-reasoning LLM. Returns ``None`` so
        IntelligentSpecialistAgent can fall through to the deterministic
        floor without raising when no key is configured."""
        return cls.build_haiku_chat_llm(cls.specialist_reasoning_config(), builder=builder)


def get_scout_llm(builder: Callable[..., Any] | None = None) -> Any | None:
    """P9.B-fix · G1 — Module-level convenience for the Scout LLM. Used
    by ``LandIntelAgent._resolve_coordinate_discovery_plan`` so the
    discovery-plan generation gets 16 384 output tokens regardless of
    the qualify-class default."""
    return LandIntelLLMClientFactory.build_scout_llm(builder=builder)


def get_specialist_reasoning_llm(builder: Callable[..., Any] | None = None) -> Any | None:
    """Module-level convenience for IntelligentSpecialistAgent."""
    return LandIntelLLMClientFactory.build_specialist_reasoning_llm(builder=builder)
