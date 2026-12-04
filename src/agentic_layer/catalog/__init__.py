"""Unified Agent-Definitions Library (Phase 2 — additive, flag-gated).

One typed catalog for EVERY agent the platform runs — the conversational
assistant swarm, the deterministic land-discovery stages, and the tribunal
cognitive board — so an operator can inspect and (behind a flag) tune each
agent's model tier and additive prompt from one place.

This package is **purely additive**: nothing here changes runtime behaviour
until an operator flips one of the ``REOS_CATALOG_GOVERNS_*`` flags. The seed
(``config/agent_catalog.yaml``) captures today's values with an empty additive
``role`` and a ``null`` ``system_prompt`` so that, flag-off, resolution is
byte-identical to the legacy code paths.

Public surface::

    from src.agentic_layer.catalog import (
        AgentDefinition, canonical_tier, resolve_provider_for_tier,
    )
"""

from __future__ import annotations

from src.agentic_layer.catalog.definitions import (
    AgentDefinition,
    AgentAutonomy,
    AgentKind,
    AgentSystem,
    AgentTier,
)
from src.agentic_layer.catalog.tier_map import (
    CANONICAL_TIERS,
    canonical_tier,
    resolve_provider_for_tier,
)

__all__ = [
    "AgentDefinition",
    "AgentSystem",
    "AgentKind",
    "AgentAutonomy",
    "AgentTier",
    "CANONICAL_TIERS",
    "canonical_tier",
    "resolve_provider_for_tier",
]
