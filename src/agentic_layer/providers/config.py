"""Unified provider config — canonical ``low|medium|high`` tiers over one YAML.

Phase 1A. Reads ``config/model_router.yaml`` and exposes a small, provider-
agnostic surface:

  * :func:`resolve_role_to_tier` — every legacy role vocabulary → ``low|medium|high``
  * :func:`models_for` — ``(provider, tier)`` → concrete model id
  * :func:`default_tier` / :func:`available_providers`

**Additive + tolerant.** The v1 keys the existing ``ModelRouter`` reads
(``tiers`` / ``roles`` / ``default_tier`` / ``cascade_enabled``) are left
untouched. This module reads a NEW, non-colliding v2 block nested under
``provider_layer:`` (``version: 2`` + ``providers`` + ``tiers`` + ``roles``). If
that block is absent, built-in defaults make the module fully standalone — so a
minimal or v1-only YAML still resolves.

The **alias table** (`_BUILTIN_ROLE_TIERS`) maps all four legacy vocabularies to
the canonical tiers:

  1. router     — ``t1_extract`` / ``t2_reason`` / ``t3_premium`` + their roles
  2. model_tiers— ``planner`` / ``reason`` / ``fast`` / ``high`` / ``synthesis``
  3. claude     — ``reasoning`` / ``supervisor`` / ``debate`` / ``narrative`` /
                  ``vlm`` / ``utility`` (+ ``model``)
  4. landintel — ``triage`` / ``qualify`` / ``graphrag`` / ``polyglot`` /
                  ``scout`` / ``specialist_reasoning`` / ``reasoning``
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

_CONFIG_PATH = Path(__file__).resolve().parents[3] / "config" / "model_router.yaml"

CANONICAL_TIERS: tuple[str, ...] = ("low", "medium", "high")
_DEFAULT_TIER = "medium"

# ── Built-in per-provider model ids per canonical tier ────────────────────────
# Mirror today's defaults (claude_provider.py + assistant/model_tiers.py +
# model_router.yaml). Code never hardcodes an id at a call-site — it flows through
# here; the YAML v2 block (when present) overrides these.
_BUILTIN_PROVIDERS: dict[str, dict[str, str]] = {
    "anthropic": {
        "low": "claude-haiku-4-5",
        "medium": "claude-sonnet-4-6",
        "high": "claude-opus-4-8",
    },
    "openai": {
        "low": "gpt-4.1-nano",
        "medium": "gpt-4.1-mini",
        "high": "gpt-4.1",
    },
    "deepseek": {
        "low": "deepseek-v4-flash",
        "medium": "deepseek-v4-pro",
        "high": "deepseek-v4-pro",
    },
    "gemini": {
        "low": "gemini-2.5-flash-lite",
        "medium": "gemini-2.5-flash",
        "high": "gemini-2.5-pro",
    },
    "ollama": {
        "low": "llama3.1",
        "medium": "llama3.1",
        "high": "llama3.1",
    },
}

# ── Alias table: every legacy role vocabulary → canonical tier ────────────────
_BUILTIN_ROLE_TIERS: dict[str, str] = {
    # canonical passthrough
    "low": "low",
    "medium": "medium",
    "high": "high",
    # (1) model_router.yaml v1 — tier names
    "t1_extract": "low",
    "t2_reason": "medium",
    "t3_premium": "high",
    # (1) model_router.yaml v1 — role names
    "type_detection": "low",
    "qualify": "low",
    "evidence_parse": "low",
    "enrich": "low",
    "discover": "low",
    "resolve": "medium",
    "estimate": "medium",
    "expert_draft": "medium",
    "narrative": "medium",
    "debate": "high",
    "critic": "high",
    # (2) assistant/model_tiers.py
    "planner": "medium",
    "reason": "medium",
    "fast": "low",
    "synthesis": "high",
    # (3) claude_provider.py — the 7 Claude roles
    "model": "medium",
    "reasoning": "medium",
    "supervisor": "medium",
    "vlm": "medium",
    "utility": "low",
    # (4) services/landintel_llm_clients.py
    "triage": "low",
    "graphrag": "low",
    "polyglot": "low",
    "scout": "medium",
    "specialist_reasoning": "medium",
}

# v1 → canonical tier coercion (for YAML values / raw tier args).
_V1_TIER_ALIASES = {"t1_extract": "low", "t2_reason": "medium", "t3_premium": "high"}


def _load_yaml(path: str | Path | None = None) -> dict[str, Any]:
    p = Path(path) if path else _CONFIG_PATH
    if not p.exists():
        return {}
    try:
        return yaml.safe_load(p.read_text(encoding="utf-8")) or {}
    except Exception:  # noqa: BLE001 - a broken YAML must not break resolution
        return {}


def _v2_block(cfg: dict[str, Any]) -> dict[str, Any]:
    """Return the v2 provider-layer block, or ``{}`` when only v1 is present.

    Prefers the nested ``provider_layer:`` namespace (which never collides with
    the v1 ``tiers``/``roles``). Falls back to a top-level v2 block only when
    ``version >= 2`` AND a top-level ``providers`` map is present.
    """
    block = cfg.get("provider_layer")
    if isinstance(block, dict):
        return block
    try:
        version = int(cfg.get("version", 1) or 1)
    except (TypeError, ValueError):
        version = 1
    if version >= 2 and isinstance(cfg.get("providers"), dict):
        return cfg
    return {}


def _canonical_tier(tier: Any) -> str:
    t = str(tier or "").strip().lower()
    if t in CANONICAL_TIERS:
        return t
    return _V1_TIER_ALIASES.get(t, _DEFAULT_TIER)


def _providers_map(cfg: dict[str, Any] | None = None) -> dict[str, dict[str, str]]:
    cfg = cfg if cfg is not None else _load_yaml()
    block = _v2_block(cfg)
    providers: dict[str, dict[str, str]] = {
        prov: dict(tiers) for prov, tiers in _BUILTIN_PROVIDERS.items()
    }
    yaml_providers = block.get("providers")
    if isinstance(yaml_providers, dict):
        for prov, tiers in yaml_providers.items():
            if not isinstance(tiers, dict):
                continue
            merged = dict(providers.get(str(prov), {}))
            merged.update({_canonical_tier(k): str(v) for k, v in tiers.items()})
            providers[str(prov)] = merged
    return providers


def _role_tiers(cfg: dict[str, Any] | None = None) -> dict[str, str]:
    cfg = cfg if cfg is not None else _load_yaml()
    block = _v2_block(cfg)
    roles = dict(_BUILTIN_ROLE_TIERS)
    yaml_roles = block.get("roles")
    if isinstance(yaml_roles, dict):
        for role, tier in yaml_roles.items():
            roles[str(role)] = _canonical_tier(tier)
    return roles


# ══════════════════════════════════════════════════════════════════════════════
# Public surface
# ══════════════════════════════════════════════════════════════════════════════
def resolve_role_to_tier(role: str | None) -> str:
    """Map any legacy role (or canonical/v1 tier) → ``low|medium|high``.

    Unmapped roles fall back to :func:`default_tier`."""
    if not role:
        return default_tier()
    roles = _role_tiers()
    key = str(role).strip()
    if key in roles:
        return roles[key]
    lowered = key.lower()
    if lowered in roles:
        return roles[lowered]
    if lowered in CANONICAL_TIERS or lowered in _V1_TIER_ALIASES:
        return _canonical_tier(lowered)
    return default_tier()


def models_for(provider: str, tier: str) -> str:
    """Concrete model id for ``(provider, tier)`` (tier coerced to canonical)."""
    providers = _providers_map()
    prov = providers.get(str(provider).strip().lower())
    if not prov:
        raise KeyError(
            f"provider {provider!r} not configured (known: {sorted(providers)})."
        )
    canonical = _canonical_tier(tier)
    model = prov.get(canonical) or prov.get("medium")
    if not model:
        raise KeyError(f"no model for provider={provider!r} tier={tier!r}.")
    return model


def default_tier() -> str:
    block = _v2_block(_load_yaml())
    return _canonical_tier(block.get("default_tier", _DEFAULT_TIER))


def available_providers() -> list[str]:
    return list(_providers_map().keys())


def role_tier_table() -> dict[str, str]:
    """The full alias table (built-ins merged with any YAML overrides)."""
    return _role_tiers()


__all__ = [
    "CANONICAL_TIERS",
    "resolve_role_to_tier",
    "models_for",
    "default_tier",
    "available_providers",
    "role_tier_table",
]
