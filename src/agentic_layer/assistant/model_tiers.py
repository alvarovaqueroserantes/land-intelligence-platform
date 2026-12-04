"""Model tiers for the Agent Platform — the single place that maps an agent role
to a concrete LLM, with the best models researched + verified against the live
API keys (2026-06):

| Tier        | Default model        | Why                                                    |
|-------------|----------------------|--------------------------------------------------------|
| `planner`   | `claude-opus-4-8`    | reliable structured-output planning/routing (premium)  |
| `reason`    | `deepseek-v4-pro`    | 1.6T MoE, 1M ctx, strong agentic reasoning, low cost   |
| `fast`      | `deepseek-v4-flash`  | cheap/quick focused subagent tasks                     |
| `synthesis` | `claude-fable-5`     | Anthropic's most capable model — the final answer writer|

Every tier is env-overridable (`REOS_ASSISTANT_{PLANNER,REASON,FAST,SYNTHESIS}_MODEL`).
`build_tier_model` picks the provider from the model id (`claude-*` → Anthropic,
`deepseek-*` → DeepSeek) and **degrades gracefully to Claude** when a DeepSeek key
is missing — so a missing key never breaks the swarm.
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from typing import Any

logger = logging.getLogger(__name__)

# Researched + live-verified defaults. NO Fable (operator: not usable). DeepSeek
# V4 Pro is the default reasoning model everywhere; Claude Opus 4.8 is reserved for
# highly-detailed work (the `high`/`synthesis` tiers + complexity escalation).
_DEFAULTS: dict[str, str] = {
    "planner": "deepseek-v4-pro",     # routing (master + sub-planners) — structured, cheap
    "reason": "deepseek-v4-pro",      # worker default
    "fast": "deepseek-v4-flash",      # cheap/quick subagent + memory tasks
    "high": "claude-opus-4-8",        # complexity escalation (highly-detailed steps)
    "synthesis": "claude-opus-4-8",   # final answer writer
}
_ENV_KEYS: dict[str, str] = {
    "planner": "REOS_ASSISTANT_PLANNER_MODEL",
    "reason": "REOS_ASSISTANT_REASON_MODEL",
    "fast": "REOS_ASSISTANT_FAST_MODEL",
    "high": "REOS_ASSISTANT_HIGH_MODEL",
    "synthesis": "REOS_ASSISTANT_SYNTHESIS_MODEL",
}
# Graceful Claude fallback when a DeepSeek model can't be built (missing key).
_CLAUDE_FALLBACK = "claude-opus-4-8"


@dataclass(frozen=True)
class TierModel:
    model: Any
    model_id: str
    label: str


def tier_model_id(tier: str) -> str:
    """The configured model id for a tier (env override → researched default)."""
    return os.getenv(_ENV_KEYS.get(tier, ""), "").strip() or _DEFAULTS.get(tier, _DEFAULTS["reason"])


def _is_deepseek(model_id: str) -> bool:
    return model_id.lower().startswith("deepseek")


def build_model_by_id(model_id: str, *, temperature: float = 0.0, role: str = "assistant") -> TierModel:
    """Build a chat model from a concrete model id, choosing the provider by prefix
    (`deepseek-*` → DeepSeek, else Claude) with graceful Claude fallback when the
    DeepSeek key is missing. The one place model construction happens for tiers +
    the per-agent model policy."""
    from src.agentic_layer.claude_provider import build_claude_chat_model

    resolved = (model_id or "").strip() or _DEFAULTS["reason"]
    if _is_deepseek(resolved):
        try:
            from src.agentic_layer.claude_provider import build_deepseek_model

            return TierModel(
                model=build_deepseek_model(model=resolved, temperature=temperature, role=role),
                model_id=resolved,
                label=f"DeepSeek ({resolved})",
            )
        except Exception as exc:  # noqa: BLE001 — graceful fallback
            logger.warning("DeepSeek %s unavailable (%s); using %s.", resolved, exc, _CLAUDE_FALLBACK)
            resolved = _CLAUDE_FALLBACK

    return TierModel(
        model=build_claude_chat_model(model=resolved, temperature=temperature),
        model_id=resolved,
        label=_pretty_claude(resolved),
    )


def _use_swarm_provider_layer() -> bool:
    """Route ``build_tier_model``'s tier path through the unified provider layer.

    Default-ON (agent-backbone): the provider layer honours REOS_AI_PROVIDER
    (DeepSeek by default). Set REOS_SWARM_PROVIDER_LAYER=0 for legacy
    (`build_model_by_id`). A concrete ``REOS_ASSISTANT_<TIER>_MODEL`` pin always
    stays on the legacy id-centric path (the provider layer resolves by tier, not
    by a pinned id)."""
    from src.runtime.backbone_flags import backbone_flag_enabled

    return backbone_flag_enabled("REOS_SWARM_PROVIDER_LAYER")


def _provider_label(provider: Any, model_id: str) -> str:
    name = (getattr(provider, "name", "") or "").lower()
    if name == "anthropic":
        return _pretty_claude(model_id)
    if name == "deepseek":
        return f"DeepSeek ({model_id})"
    if name and model_id:
        return f"{name.capitalize()} ({model_id})"
    return model_id or (name or "provider")


def _provider_layer_tier_model(tier: str, *, temperature: float) -> TierModel | None:
    """Build a `TierModel` for a named tier via the unified provider layer, or
    ``None`` to signal the caller to fall back to the legacy builder.

    The `model_tiers` tier → canonical ``low|medium|high`` mapping comes from the
    provider-layer alias table (planner/reason→medium, fast→low,
    high/synthesis→high)."""
    try:
        from src.agentic_layer.providers.config import resolve_role_to_tier
        from src.agentic_layer.providers.factory import build_provider

        canonical = resolve_role_to_tier(tier)
        provider = build_provider(tier=canonical, temperature=temperature)
        model_id = str(getattr(provider, "model", "") or "")
        return TierModel(
            model=provider.as_chat_model(),
            model_id=model_id,
            label=_provider_label(provider, model_id),
        )
    except Exception as exc:  # noqa: BLE001 — never break the swarm on a routing error
        logger.warning("swarm provider-layer tier build failed for %s (%s); using legacy.", tier, exc)
        return None


def build_tier_model(tier: str, *, temperature: float = 0.0) -> TierModel:
    """Build the chat model for a named tier (delegates to `build_model_by_id`).

    When ``REOS_SWARM_PROVIDER_LAYER=1`` AND the tier has no concrete
    ``REOS_ASSISTANT_<TIER>_MODEL`` pin, the tier path routes through the unified
    provider layer; a provider-layer error falls back to the legacy builder."""
    env_pin = os.getenv(_ENV_KEYS.get(tier, ""), "").strip()
    if _use_swarm_provider_layer() and not env_pin:
        tm = _provider_layer_tier_model(tier, temperature=temperature)
        if tm is not None:
            return tm
    return build_model_by_id(tier_model_id(tier), temperature=temperature, role=f"assistant_{tier}")


def _pretty_claude(model_id: str) -> str:
    names = {
        "claude-fable-5": "Claude Fable 5",
        "claude-opus-4-8": "Claude Opus 4.8",
        "claude-opus-4-7": "Claude Opus 4.7",
        "claude-sonnet-4-6": "Claude Sonnet 4.6",
        "claude-haiku-4-5": "Claude Haiku 4.5",
    }
    return names.get(model_id, model_id)


def active_tiers() -> dict[str, str]:
    """Tier → configured model id, for status/observability (no models built)."""
    return {tier: tier_model_id(tier) for tier in _DEFAULTS}


__all__ = ["TierModel", "build_tier_model", "tier_model_id", "active_tiers"]
