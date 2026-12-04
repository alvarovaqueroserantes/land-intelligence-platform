"""Per-agent model policy — the dynamic model selection for the hierarchical swarm.

Precedence (RouteLLM-style threshold routing): **explicit override** (developer-
pinned, persisted) → **complexity escalation** (a step tagged `high`, or an agent
whose `complexity_default` is `high`, → the `high` tier = Claude Opus 4.8) →
**agent default model** (DeepSeek V4 Pro for normal agents). So DeepSeek V4 Pro is
used by default and Claude only for highly-detailed steps. No Fable.

Phase 2 (agent-backbone): when ``REOS_CATALOG_GOVERNS_ASSISTANT=1`` the model +
additive prompt are resolved from the unified catalog (seed + operator override)
instead of the static registry. Default OFF → byte-identical legacy behaviour.
The seed pins each assistant agent's current model, so even flag-ON resolves the
SAME model id + SAME system prompt until an operator edits a definition. Model
construction still flows through the assistant tier table (`model_tiers`) so the
DeepSeek-first assistant conventions and graceful Claude fallback are preserved.
"""

from __future__ import annotations

from src.agentic_layer.assistant.model_tiers import TierModel, build_model_by_id, tier_model_id
from src.agentic_layer.assistant.swarm.agent_overrides import get_override
from src.agentic_layer.assistant.swarm.registry import Agent

# Models a developer may pin to an agent from the Console (+ "auto" = dynamic).
AVAILABLE_MODELS: tuple[str, ...] = (
    "auto",
    "deepseek-v4-pro",
    "deepseek-v4-flash",
    "claude-opus-4-8",
    "claude-sonnet-4-6",
    "claude-haiku-4-5",
)

# Canonical tier → the assistant's concrete model id (preserves the DeepSeek-first
# convention: low=flash, medium=pro, high=opus). Keeps flag-ON byte-stable.
_TIER_TO_ASSISTANT_TIER = {"low": "fast", "medium": "reason", "high": "high"}


def catalog_governs_assistant() -> bool:
    """Whether the unified catalog governs assistant model + prompt resolution."""
    from src.runtime.backbone_flags import backbone_flag_enabled

    return backbone_flag_enabled("REOS_CATALOG_GOVERNS_ASSISTANT")


def _is_high(agent: Agent, complexity: str) -> bool:
    return (complexity or "").lower() == "high" or agent.complexity_default == "high"


def _assistant_model_for_tier(tier: str) -> str:
    """Concrete assistant model id for a canonical tier (via `model_tiers`)."""
    return tier_model_id(_TIER_TO_ASSISTANT_TIER.get(tier, "reason"))


def _catalog_effective_model_id(agent: Agent, complexity: str, *, override: str | None) -> str:
    """Catalog-governed model id (flag ON). Byte-stable with the seed."""
    from src.agentic_layer.assistant.swarm.registry import get_definition, resolved_definition

    seed = get_definition(agent.name)
    if seed is None:
        return _legacy_effective_model_id(agent, complexity, override=override)
    rd = resolved_definition(agent.name) or seed
    # 1) explicit model pin (param wins over persisted override).
    explicit = override if override is not None else (rd.model if rd.model != seed.model else None)
    ov = (explicit or "").strip()
    if ov and ov.lower() != "auto":
        return ov
    # 2) an operator tier edit, or complexity escalation, resolves via the tier.
    tier_edited = rd.tier != seed.tier
    if _is_high(agent, complexity):
        return _assistant_model_for_tier("high")
    if tier_edited:
        return _assistant_model_for_tier(rd.tier)
    # 3) the seed's pinned model (== the legacy default_model → byte-stable).
    return rd.model or agent.default_model


def _legacy_effective_model_id(agent: Agent, complexity: str, *, override: str | None) -> str:
    ov = (override if override is not None else get_override(agent.name)) or ""
    ov = ov.strip()
    if ov and ov.lower() != "auto":
        return ov
    return tier_model_id("high") if _is_high(agent, complexity) else agent.default_model


def effective_model_id(agent: Agent, complexity: str = "normal", *, override: str | None = None) -> str:
    """The model id that WOULD be used (no model built) — for the API/Console."""
    if catalog_governs_assistant():
        return _catalog_effective_model_id(agent, complexity, override=override)
    return _legacy_effective_model_id(agent, complexity, override=override)


def effective_system_prompt(agent: Agent, base_prompt: str | None = None) -> str:
    """The system prompt for an assistant agent — flag-gated catalog governance.

    Flag OFF → the registry prompt unchanged. Flag ON → the definition's full
    ``system_prompt`` override (if set) with the additive ``role`` prepended. The
    seed carries the registry prompt + an empty role, so flag-ON is byte-identical
    until an operator edits the definition."""
    base = base_prompt if base_prompt is not None else agent.system_prompt
    if not catalog_governs_assistant():
        return base
    from src.agentic_layer.assistant.swarm.registry import resolved_definition

    rd = resolved_definition(agent.name)
    if rd is None:
        return base
    if rd.system_prompt is not None:
        base = rd.system_prompt
    if rd.role:
        return f"{rd.role}\n\n{base}"
    return base


def resolve_model(
    agent: Agent, complexity: str = "normal", *, override: str | None = None, temperature: float = 0.0
) -> TierModel:
    """Build the chat model for an agent at a given step complexity, honouring a
    persisted/explicit override. Returns a `TierModel` (model + id + label)."""
    return build_model_by_id(
        effective_model_id(agent, complexity, override=override),
        temperature=temperature,
        role=f"agent_{agent.name}",
    )


__all__ = [
    "AVAILABLE_MODELS",
    "effective_model_id",
    "effective_system_prompt",
    "resolve_model",
    "catalog_governs_assistant",
]
