"""``build_provider`` — one entry point over the unified provider config.

Phase 1A. Resolution order:

  * an explicit ``provider=`` argument, else ``REOS_AI_PROVIDER``, wins and is
    tried first (then the rest, so a missing key still degrades gracefully);
  * when nothing is set the platform default is **DeepSeek** (``DEFAULT_PROVIDER``
    below) — and ``auto`` prefers ``deepseek → anthropic → openai → gemini`` by
    key presence, so a swap to Claude is a single ``REOS_AI_PROVIDER=anthropic``;
  * ``role`` → tier → model comes from :mod:`config`.

The built provider is wrapped with ``llm_cassette.maybe_wrap`` (a no-op unless
``REOS_LLM_CASSETTE_MODE`` is set). See the module note below about cassette
coverage for the provider-layer tool path.
"""

from __future__ import annotations

import os

from src.agentic_layer.providers.anthropic_provider import AnthropicProvider
from src.agentic_layer.providers.base import AIProvider, ProviderUnavailable
from src.agentic_layer.providers.config import (
    default_tier,
    models_for,
    resolve_role_to_tier,
)
from src.agentic_layer.providers.deepseek_provider import DeepSeekProvider
from src.agentic_layer.providers.gemini_provider import GeminiProvider
from src.agentic_layer.providers.openai_provider import OpenAIProvider

# The platform-wide default LLM provider. DeepSeek is the default and most-used
# family across the whole platform; Claude/OpenAI/Gemini are swapped in by
# setting REOS_AI_PROVIDER (or an explicit per-call provider=). This is the
# single source of truth for "which provider when nothing is chosen".
DEFAULT_PROVIDER = "deepseek"

# Auto preference order (by key presence) — DeepSeek first to match the default.
_AUTO_ORDER: tuple[str, ...] = ("deepseek", "anthropic", "openai", "gemini")
_SUPPORTED: frozenset[str] = frozenset({"anthropic", "openai", "deepseek", "gemini"})


def default_provider() -> str:
    """The platform default provider family: ``REOS_AI_PROVIDER`` when set, else
    ``DEFAULT_PROVIDER`` (deepseek). ``auto`` is honoured as-is by the factory."""
    return (os.getenv("REOS_AI_PROVIDER") or DEFAULT_PROVIDER).strip().lower()


def _candidate_order(explicit: str | None) -> list[str]:
    if explicit:
        chosen = explicit.strip().lower()
        if chosen and chosen != "auto":
            rest = [p for p in _AUTO_ORDER if p != chosen]
            return [chosen, *rest]
    return list(_AUTO_ORDER)


def _instantiate(
    provider: str,
    *,
    role: str,
    tier: str,
    max_tokens: int | None,
    temperature: float | None,
) -> AIProvider:
    if provider not in _SUPPORTED:
        raise ProviderUnavailable(
            f"provider {provider!r} is not supported "
            f"(supported: {sorted(_SUPPORTED)})."
        )
    model = models_for(provider, tier)
    common = dict(model=model, role=role, max_tokens=max_tokens, temperature=temperature)
    if provider == "anthropic":
        return AnthropicProvider(**common)
    if provider == "openai":
        return OpenAIProvider(**common)
    if provider == "gemini":
        return GeminiProvider(**common)
    return DeepSeekProvider(**common)


def build_provider(
    *,
    role: str | None = None,
    tier: str | None = None,
    provider: str | None = None,
    max_tokens: int | None = None,
    temperature: float | None = 0.0,
) -> AIProvider:
    """Build the best available :class:`AIProvider` for a role / tier.

    Raises :class:`ProviderUnavailable` when no candidate is configured.
    """
    resolved_tier = (
        tier.strip().lower() if tier else (resolve_role_to_tier(role) if role else default_tier())
    )
    resolved_role = role or resolved_tier

    explicit = provider or default_provider()
    order = _candidate_order(explicit)

    errors: list[str] = []
    for prov in order:
        try:
            candidate = _instantiate(
                prov,
                role=resolved_role,
                tier=resolved_tier,
                max_tokens=max_tokens,
                temperature=temperature,
            )
        except Exception as exc:  # noqa: BLE001 — degrade to the next candidate
            errors.append(f"{prov}: {exc}")
            continue
        if candidate.available():
            # Cassette record/replay seam (no-op unless REOS_LLM_CASSETTE_MODE
            # is set). NOTE: the legacy _CassetteModel intercepts the `.invoke`
            # surface, not the provider-layer `run_tools`; full cassette coverage
            # for native tool loops is a documented Phase-1B follow-up.
            from src.runtime.llm_cassette import maybe_wrap

            return maybe_wrap(candidate, resolved_role)
        errors.append(f"{prov}: unavailable (no API key)")

    raise ProviderUnavailable(
        f"No available AI provider for role={role!r} tier={resolved_tier!r}. "
        f"Tried: {errors}"
    )


__all__ = ["build_provider", "default_provider", "DEFAULT_PROVIDER"]
