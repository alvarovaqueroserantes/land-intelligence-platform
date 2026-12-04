"""Per-agent MODEL overrides — a thin back-compat shim over the unified
:mod:`src.agentic_layer.catalog.catalog_overrides` store.

Phase 2 generalised model-only pins into full per-agent override *patches*
(``model`` / ``tier`` / ``role`` / ``system_prompt`` / ``tools`` / ``stage``).
This module keeps the historical model-only surface (`get_override(name) ->
model_id | None`, `get_overrides() -> {name: model}`, `set_override`,
`clear_override`, `overrides_path`) so existing call-sites
(`model_policy.resolve_model`, the Agent Console service, tests) keep working
unchanged, while delegating storage to the catalog store (which also folds in the
legacy ``agent_model_overrides.json`` on read).
"""

from __future__ import annotations

from pathlib import Path

from src.agentic_layer.catalog import catalog_overrides


def overrides_path() -> Path:
    """The legacy model-only override file path (still honoured on read)."""
    return catalog_overrides.legacy_overrides_path()


def get_overrides() -> dict[str, str]:
    """agent_name → model_id (only agents with an explicit model pin)."""
    out: dict[str, str] = {}
    for name, patch in catalog_overrides.get_all_overrides().items():
        model = patch.get("model")
        if isinstance(model, str) and model:
            out[name] = model
    return out


def get_override(agent_name: str) -> str | None:
    """The pinned model id for one agent, or None."""
    patch = catalog_overrides.get_override(agent_name)
    model = (patch or {}).get("model") if patch else None
    return model if isinstance(model, str) and model else None


def set_override(agent_name: str, model_id: str) -> bool:
    """Pin an agent's model (delegates to the catalog store)."""
    return catalog_overrides.set_model(agent_name, model_id)


def clear_override(agent_name: str) -> bool:
    """Clear only the model pin for an agent (leaves other override fields)."""
    return catalog_overrides.clear_field(agent_name, "model")


__all__ = ["overrides_path", "get_overrides", "get_override", "set_override", "clear_override"]
