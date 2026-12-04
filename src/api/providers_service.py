"""Service layer for the cockpit **Backbone** observability surfaces.

Two read-only views over the already-shipped provider layer:

- :func:`routing_matrix` — the tiered ``config/model_router.yaml`` route as the
  cockpit "who runs what, and at what price" table: for every role, its tier and
  the ordered model candidates (provider · id · $/Mtok · rpm · key-presence),
  plus the additive ``provider_layer:`` v2 block and the resolved cascade flag.
- :func:`provider_health_live` — a snapshot of the per-provider rolling-window
  health emitter (successes / failures / failure_rate) for the health pills.

Both are pure reads — no LLM call, no mutation, no keys required — so they are
safe to ship default-ON. Prices/ids come straight from the YAML (code never
hardcodes a model id); "no AI calculates money" is not in play here.
"""
from __future__ import annotations

import os
from typing import Any

from src.agentic_layer.model_router import get_model_router
from src.runtime.provider_health_emitter import (
    GOOGLE_GEO_PROVIDERS,
    LANDINTEL_PROVIDERS,
    TRACKED_PROVIDERS,
    get_provider_health_emitter,
)

# Provider token → the env var(s) whose presence means "this provider can run".
# ``ollama`` is local-only (no key). Mirrors the checks in
# ``claude_provider.get_all_provider_status``.
_PROVIDER_KEY_ENV: dict[str, tuple[str, ...]] = {
    "claude": ("CLAUDE_API_KEY", "ANTHROPIC_API_KEY"),
    "anthropic": ("CLAUDE_API_KEY", "ANTHROPIC_API_KEY"),
    "deepseek": ("DEEPSEEK_API_KEY",),
    "openai": ("OPENAI_API_KEY",),
    "gemini": ("GEMINI_API_KEY", "GOOGLE_API_KEY"),
}


def _key_present(provider: str) -> bool:
    """True when a provider has a configured key (or is a local provider)."""
    token = (provider or "").strip().lower()
    if token == "ollama":
        return True  # local runtime, no key
    envs = _PROVIDER_KEY_ENV.get(token)
    if not envs:
        return False
    return any((os.getenv(e, "") or "").strip() for e in envs)


def routing_matrix() -> dict[str, Any]:
    """The tiered model route as a cockpit table.

    Fail-soft per-role: a mis-configured tier is reported with an ``error`` field
    instead of aborting the whole matrix."""
    router = get_model_router()
    roles_map = router.roles  # role → tier
    rows: list[dict[str, Any]] = []
    for role in sorted(roles_map):
        tier = roles_map[role]
        candidates: list[dict[str, Any]] = []
        error: str | None = None
        try:
            for order, spec in enumerate(router.chain_for_role(role)):
                candidates.append(
                    {
                        "provider": spec.provider,
                        "id": spec.id,
                        "inPerMtok": spec.in_per_mtok,
                        "outPerMtok": spec.out_per_mtok,
                        "rpm": spec.rpm,
                        "keyPresent": _key_present(spec.provider),
                        "order": order,
                    }
                )
        except KeyError as exc:  # tier missing / empty → surface, don't crash
            error = str(exc)
        row: dict[str, Any] = {"role": role, "tier": tier, "candidates": candidates}
        if error:
            row["error"] = error
        rows.append(row)

    return {
        "cascadeEnabled": router.resolve_cascade(None),
        "defaultTier": router.default_tier,
        "roles": rows,
        "providerLayer": router.provider_layer,
    }


def provider_health_live() -> dict[str, Any]:
    """Rolling-window health snapshot for every tracked provider token."""
    emitter = get_provider_health_emitter()
    # De-dupe while preserving order (brave/sentinel appear in >1 group).
    providers: list[str] = []
    seen: set[str] = set()
    for token in (*TRACKED_PROVIDERS, *LANDINTEL_PROVIDERS, *GOOGLE_GEO_PROVIDERS):
        if token not in seen:
            seen.add(token)
            providers.append(token)
    snapshots = [s.to_dict() for s in emitter.snapshots(providers)]
    # camelCase the failure_rate for the FE contract (rest of the dict is already
    # snake-free scalars).
    for snap in snapshots:
        snap["failureRate"] = snap.pop("failure_rate")
    return {"windowSize": emitter.window, "providers": snapshots}


__all__ = ["routing_matrix", "provider_health_live"]
