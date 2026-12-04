"""Canonical registry of the **agent-backbone** feature flags.

The backbone (provider layer + native tool-use, agent-definitions catalog,
change-set/undo engine, observability) is governed by a handful of env flags.
Historically each was read inline with its own ``os.getenv(name, "0")`` default.
This module is the *single source of truth* for those flags' metadata **and**
their default state, so:

- the cockpit **Backbone** flag matrix (`GET /api/v1/system/flags`) reports the
  same effective value the code actually uses, and
- flipping a flag's default (per the operator's "Safe ON, LLM-path gated"
  decision) is a one-line change here that both the gate call-sites and the
  matrix pick up — no drift.

Groups
------
- ``governance``    — the catalog governs model/prompt/tools/stage for a system.
- ``safe-mutation`` — the change-set engine + agent-action kill switch.
- ``provider-layer``— routes the *real LLM call path* through the provider layer
  (needs provider keys + keyed cassette parity before enabling).
- ``native-tools``  — native tool-use SSE shape (needs the correlation fix + parity).
- ``observability`` — tracing / diagnostics.

``needs_keys=True`` flags change the live LLM path and must not be flipped blind;
the matrix cross-references ``/providers/status`` to show a "needs keys" state.
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any

_TRUTHY = {"1", "true", "yes", "on", "enabled"}


@dataclass(frozen=True)
class BackboneFlag:
    key: str
    label: str
    description: str
    group: str
    default: bool
    needs_keys: bool = False
    # ``env`` = read from the process environment (set via .env / deployment).
    scope: str = "env"

    def to_dict(self, *, value: bool) -> dict[str, Any]:
        return {
            "key": self.key,
            "label": self.label,
            "description": self.description,
            "group": self.group,
            "default": self.default,
            "value": value,
            "needsKeys": self.needs_keys,
            "scope": self.scope,
            # env-scoped flags are set out-of-band (deployment / .env), not
            # runtime-toggled from the cockpit — the matrix is a visibility surface.
            "toggleable": self.scope != "env",
        }


# Ordered so the matrix renders group-by-group cheap→sensitive.
GROUPS: tuple[str, ...] = (
    "governance",
    "safe-mutation",
    "provider-layer",
    "native-tools",
    "observability",
)

_FLAGS: tuple[BackboneFlag, ...] = (
    # ── governance (default-ON per operator decision; flipped in Phase D) ──────
    BackboneFlag(
        "REOS_CATALOG_GOVERNS_ASSISTANT",
        "Catalog governs — Assistant",
        "The agent-definitions catalog governs the assistant swarm's model + additive role + prompt.",
        "governance",
        default=True,
    ),
    BackboneFlag(
        "REOS_CATALOG_GOVERNS_TRIBUNAL",
        "Catalog governs — Tribunal",
        "The catalog governs the Tribunal cognitive-board nodes' tier + additive role.",
        "governance",
        default=True,
    ),
    BackboneFlag(
        "REOS_CATALOG_GOVERNS_DISCOVERY",
        "Catalog governs — Discovery",
        "The catalog governs the land-discovery DAG stages' tier + additive role.",
        "governance",
        default=True,
    ),
    # ── safe-mutation (default-ON per operator decision; flipped in Phase E) ───
    BackboneFlag(
        "REOS_CHANGESET_ENGINE",
        "Change-set engine",
        "Dry-run → diff → confirm → atomic apply with snapshot-undo + audit for agent state writes.",
        "safe-mutation",
        default=True,
    ),
    BackboneFlag(
        "REOS_AGENT_ACTIONS_ENABLED",
        "Agent actions (kill switch)",
        "Master switch for agent-initiated actions (propose/apply). RBAC + confirm + undo still gate each action.",
        "safe-mutation",
        default=True,
    ),
    # ── provider-layer (real LLM path — stays operator-gated; needs keys) ──────
    BackboneFlag(
        "REOS_TRIBUNAL_PROVIDER_LAYER",
        "Provider layer — Tribunal",
        "Route the Tribunal LLM builders through the unified provider layer (breaker/retry/telemetry/cassette).",
        "provider-layer",
        default=True,
        needs_keys=True,
    ),
    BackboneFlag(
        "REOS_SWARM_PROVIDER_LAYER",
        "Provider layer — Swarm",
        "Route the discovery-swarm tier resolution through the provider layer.",
        "provider-layer",
        default=True,
        needs_keys=True,
    ),
    BackboneFlag(
        "REOS_LANDINTEL_PROVIDER_LAYER",
        "Provider layer — LandIntel",
        "Route the LandIntel per-role clients through the provider layer.",
        "provider-layer",
        default=True,
        needs_keys=True,
    ),
    BackboneFlag(
        "REOS_ASSISTANT_SSE_PROVIDER_LAYER",
        "Provider layer — Assistant SSE",
        "Route the /api/v1/chat SSE bypass through the provider layer (breaker/telemetry/fallback/cassette).",
        "provider-layer",
        default=True,
        needs_keys=True,
    ),
    BackboneFlag(
        "REOS_MODEL_ROUTER_CASCADE",
        "Model-router cascade",
        "Escalate cheap→premium on a rejected response instead of single-shot primary per role.",
        "provider-layer",
        default=False,
        needs_keys=True,
    ),
    # ── native-tools (SSE shape change — stays operator-gated) ─────────────────
    BackboneFlag(
        "REOS_ASSISTANT_NATIVE_TOOLS",
        "Assistant native tool-use",
        "Use provider-native tool-calling for the assistant instead of structured-output ReAct.",
        "native-tools",
        default=False,
        needs_keys=True,
    ),
    # ── observability ─────────────────────────────────────────────────────────
    BackboneFlag(
        "REOS_TRACE_ENABLED",
        "Agent tracing",
        "Emit verbose per-step agent traces (perf-sensitive; operator discretion).",
        "observability",
        default=False,
    ),
)

_BY_KEY: dict[str, BackboneFlag] = {f.key: f for f in _FLAGS}


def backbone_flag_enabled(key: str) -> bool:
    """Resolve a backbone flag honouring its canonical default.

    Unset / blank env → the registered default. Any set value is parsed truthily.
    Unknown keys default to ``False`` (conservative)."""
    raw = os.getenv(key)
    if raw is None or raw.strip() == "":
        flag = _BY_KEY.get(key)
        return bool(flag.default) if flag else False
    return raw.strip().lower() in _TRUTHY


def all_flags() -> list[dict[str, Any]]:
    """Every backbone flag with its metadata + current effective value."""
    return [f.to_dict(value=backbone_flag_enabled(f.key)) for f in _FLAGS]


__all__ = [
    "BackboneFlag",
    "GROUPS",
    "backbone_flag_enabled",
    "all_flags",
]
