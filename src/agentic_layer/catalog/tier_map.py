"""``tier_map`` — reconcile the three legacy tier vocabularies to ``low|medium|high``.

The platform grew three overlapping tier vocabularies:

1. ``config/model_router.yaml`` — ``t1_extract`` / ``t2_reason`` / ``t3_premium``
2. ``assistant/model_tiers.py`` — ``planner`` / ``reason`` / ``fast`` / ``high`` /
   ``synthesis``
3. the assistant complexity flag — ``normal`` / ``high``

The unified catalog speaks a single canonical vocabulary — ``low`` / ``medium`` /
``high`` — matching the provider layer (``providers/config.py``). This module is
the one place that maps any of the three into the canonical set, then delegates
model construction to :func:`providers.build_provider` (so there is still exactly
one place a model is built, per the provider-layer contract).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from src.agentic_layer.providers.config import (
    CANONICAL_TIERS,
    resolve_role_to_tier,
)

if TYPE_CHECKING:
    from src.agentic_layer.providers.base import AIProvider

# Explicit reconciliation table (the three vocabularies → canonical). The
# provider-layer alias table (`providers/config._BUILTIN_ROLE_TIERS`) already
# covers vocabularies (1) and (2); this table adds the assistant complexity
# vocabulary + a few passthroughs so a lone `normal`/`high` resolves without a
# YAML round-trip.
_COMPLEXITY_TIERS: dict[str, str] = {
    "normal": "medium",
    "high": "high",
    # canonical passthrough (defensive)
    "low": "low",
    "medium": "medium",
}


def canonical_tier(value: str | None) -> str:
    """Map any legacy tier / role / complexity token → ``low|medium|high``.

    Order: canonical passthrough → assistant complexity → provider-layer alias
    table (router t1/t2/t3 + model_tiers planner/reason/… + roles). Unknown
    tokens fall back to the provider layer's default tier (``medium``)."""
    token = str(value or "").strip().lower()
    if not token:
        return resolve_role_to_tier(None)
    if token in CANONICAL_TIERS:
        return token
    if token in _COMPLEXITY_TIERS:
        return _COMPLEXITY_TIERS[token]
    return resolve_role_to_tier(token)


def resolve_provider_for_tier(
    tier: str | None,
    *,
    role: str | None = None,
    provider: str | None = None,
    temperature: float | None = 0.0,
    max_tokens: int | None = None,
) -> AIProvider:
    """Build the best-available provider for a (canonicalised) tier.

    Delegates to :func:`providers.build_provider` — the single model-construction
    seam — so provider selection, cassette wrapping and graceful key-fallback are
    all inherited. ``provider`` pins the preferred family (else build_provider's
    auto order applies); the caller passes it to honour an operator's explicit
    choice (e.g. ``REOS_LANDINTEL_LLM_PROVIDER``). Raises ``ProviderUnavailable``
    when no candidate is configured (the caller decides on a legacy fallback)."""
    from src.agentic_layer.providers.factory import build_provider

    return build_provider(
        tier=canonical_tier(tier),
        role=role,
        provider=provider,
        temperature=temperature,
        max_tokens=max_tokens,
    )


__all__ = ["CANONICAL_TIERS", "canonical_tier", "resolve_provider_for_tier"]
