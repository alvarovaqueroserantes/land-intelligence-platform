"""Service layer for the developer Agent Console (`/api/v1/assistant/agents`).

Exposes the unified agent catalog — the assistant swarm (Planner Master →
Workflows → Agents + orchestrator specialists), the land-discovery stages, and
the tribunal cognitive board — with each agent's prompt, tools, tier, additive
role and effective model, and lets the developer tune the operator-editable
fields (``model`` / ``tier`` / ``role`` / ``system_prompt`` / ``tools`` /
``stage``). Edits are validated (enum + membership) and prompt-injection-guarded,
persisted to the catalog override store, and audit-logged. Read paths are
fail-soft.

Phase 2 keeps full back-compat: ``set_agent_model`` / ``clear_agent_model`` are
now thin wrappers over :func:`update_agent`, and ``agents_overview`` still returns
``master`` / ``workflows`` / ``availableModels`` unchanged (with the new
``discoveryStages`` / ``tribunalBoard`` / ``tiers`` sections added).
"""

from __future__ import annotations

import re
from typing import Any

from src.agentic_layer.assistant.swarm import agent_overrides, registry
from src.agentic_layer.assistant.swarm.model_policy import AVAILABLE_MODELS, effective_model_id
from src.agentic_layer.catalog import catalog_overrides

# ── validation vocabularies ───────────────────────────────────────────────────
_TIERS: tuple[str, ...] = ("low", "medium", "high")
_KINDS: tuple[str, ...] = ("orchestrator", "subagent")
_AUTONOMY: tuple[str, ...] = ("deterministic", "hybrid", "goal")
_MAX_PROMPT_LEN = 8192
# control chars except tab / newline / carriage-return are stripped as an
# anti-prompt-injection hygiene step.
_CONTROL_CHARS_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")


def _allowed_stages() -> set[str]:
    from src.agentic_layer.land_discovery_orchestrator import _STAGES

    return set(_STAGES)


def _valid_tool_names() -> set[str]:
    """The tool allow-list: AssistantTools' public tool methods ∪ any tool already
    declared in the catalog (advisory for discovery/tribunal)."""
    names: set[str] = set()
    try:
        from src.agentic_layer.assistant.tools import AssistantTools

        names = {
            n
            for n in dir(AssistantTools)
            if not n.startswith("_") and callable(getattr(AssistantTools, n, None))
        }
    except Exception:  # noqa: BLE001 — never break validation on an import hiccup
        pass
    for d in registry.get_catalog():
        names.update(d.tools)
    return names


def _sanitize_prompt(value: Any) -> tuple[bool, str, str | None]:
    """Guard an operator-supplied role / system_prompt.

    Strips control characters, enforces an ~8KB cap, and rejects empties handled
    by the caller. Returns ``(ok, cleaned, error)``."""
    text = str(value or "")
    cleaned = _CONTROL_CHARS_RE.sub("", text).strip()
    if len(cleaned) > _MAX_PROMPT_LEN:
        return False, "", f"prompt exceeds the {_MAX_PROMPT_LEN}-character cap."
    return True, cleaned, None


# ── views ─────────────────────────────────────────────────────────────────────
def _agent_view(agent: registry.Agent, patch: dict[str, Any] | None) -> dict[str, Any]:
    """Assistant swarm agent row (back-compat keys + Phase-2 catalog fields)."""
    patch = patch or {}
    model_pin = patch.get("model")
    rd = registry.resolved_definition(agent.name)
    return {
        "name": agent.name,
        "label": agent.label,
        "system": "assistant",
        "workflow": agent.workflow,
        "description": agent.description,
        "systemPrompt": agent.system_prompt,
        "tools": list(agent.tools),
        "defaultModel": agent.default_model,
        "complexityDefault": agent.complexity_default,
        "kind": rd.kind if rd else "subagent",
        "autonomy": rd.autonomy if rd else "hybrid",
        "tier": rd.tier if rd else "medium",
        "role": rd.role if rd else "",
        "stage": rd.stage if rd else None,
        "override": model_pin if isinstance(model_pin, str) and model_pin else None,
        "overridePatch": patch,
        "effectiveModel": effective_model_id(
            agent, agent.complexity_default, override=model_pin if model_pin else None
        ),
    }


def _definition_view(name: str) -> dict[str, Any]:
    """A resolved catalog-definition row (discovery / tribunal / specialist)."""
    seed = registry.get_definition(name)
    rd = registry.resolved_definition(name) or seed
    patch = catalog_overrides.get_override(name) or {}
    assert seed is not None and rd is not None  # callers pass known names
    return {
        "name": rd.name,
        "label": rd.label,
        "system": rd.system,
        "workflow": rd.workflow,
        "description": rd.description,
        # For code-prompt agents the seed system_prompt is null → the code default
        # is used; surface the OVERRIDE (if any), not the (unshown) code default.
        "systemPrompt": rd.system_prompt,
        "systemPromptIsOverride": rd.system_prompt is not None,
        "tools": list(rd.tools),
        "kind": rd.kind,
        "autonomy": rd.autonomy,
        "tier": rd.tier,
        "seedTier": seed.tier,
        "role": rd.role,
        "stage": rd.stage,
        "model": rd.model,
        "overridePatch": patch,
    }


def _view_for(name: str) -> dict[str, Any]:
    """The right view for any catalogued agent (assistant Agent or definition)."""
    agent = registry.get_registry().agent(name)
    if agent is not None:
        return _agent_view(agent, catalog_overrides.get_override(name))
    return _definition_view(name)


def agents_overview() -> dict[str, Any]:
    """The full unified catalog for the Agent Console."""
    reg = registry.get_registry()
    workflows = [
        {
            "name": w.name,
            "label": w.label,
            "description": w.description,
            "systemPrompt": w.system_prompt,
            "model": w.model,
            "agents": [_agent_view(a, catalog_overrides.get_override(a.name)) for a in w.agents],
        }
        for w in reg.workflows
    ]
    return {
        "master": {
            "label": reg.master.label,
            "description": reg.master.description,
            "systemPrompt": reg.master.system_prompt,
            "model": reg.master.model,
        },
        "workflows": workflows,
        "assistantSpecialists": [
            _definition_view(d.name)
            for d in registry.by_system("assistant")
            if d.workflow is None and d.name != "planner_master"
        ],
        "discoveryStages": [_definition_view(d.name) for d in registry.stage_definitions()],
        "discoverySpecialists": [
            _definition_view(d.name)
            for d in registry.by_system("discovery")
            if not d.stage
        ],
        "tribunalBoard": [_definition_view(d.name) for d in registry.by_system("tribunal")],
        "availableModels": list(AVAILABLE_MODELS),
        "tiers": list(_TIERS),
        # ── Phase-2 governance + editor vocabularies (Agent Console) ──────────
        # Whether catalog edits currently *take effect* per system (else the
        # cockpit shows the "edits inert until REOS_CATALOG_GOVERNS_*=1" banner);
        # the tool allow-list + discovery stages power the console editors.
        "governance": governance_state(),
        "availableTools": sorted(_valid_tool_names()),
        "stages": sorted(_allowed_stages()),
    }


def governance_state() -> dict[str, bool]:
    """Whether the catalog governs each system right now (backbone flag state)."""
    from src.runtime.backbone_flags import backbone_flag_enabled

    return {
        "assistant": backbone_flag_enabled("REOS_CATALOG_GOVERNS_ASSISTANT"),
        "tribunal": backbone_flag_enabled("REOS_CATALOG_GOVERNS_TRIBUNAL"),
        "discovery": backbone_flag_enabled("REOS_CATALOG_GOVERNS_DISCOVERY"),
    }


def available_models() -> dict[str, Any]:
    return {"models": list(AVAILABLE_MODELS)}


# ── mutation ──────────────────────────────────────────────────────────────────
def update_agent(agent_name: str, patch: dict[str, Any]) -> dict[str, Any]:
    """Validate + persist an operator override patch for any catalogued agent.

    Honours only the overridable fields (``model`` / ``tier`` / ``role`` /
    ``system_prompt`` / ``tools`` / ``stage``); identity + topology are immutable.
    An empty/``auto`` value clears that field. Audit-logged. Returns
    ``{"ok": bool, ...}``."""
    seed = registry.get_definition(agent_name)
    if seed is None:
        return {"ok": False, "error": f"Unknown agent {agent_name!r}."}
    if not isinstance(patch, dict):
        return {"ok": False, "error": "patch must be an object."}

    to_set: dict[str, Any] = {}
    to_clear: list[str] = []

    for key, value in patch.items():
        if key not in catalog_overrides.OVERRIDABLE_FIELDS:
            return {"ok": False, "error": f"Field {key!r} is not editable."}
        if key == "model":
            model = str(value or "").strip()
            if model in ("", "auto"):
                to_clear.append("model")
            elif model in AVAILABLE_MODELS:
                to_set["model"] = model
            else:
                return {
                    "ok": False,
                    "error": f"Model {model!r} is not selectable.",
                    "available": list(AVAILABLE_MODELS),
                }
        elif key == "tier":
            tier = str(value or "").strip().lower()
            if tier == "":
                to_clear.append("tier")
            elif tier in _TIERS:
                to_set["tier"] = tier
            else:
                return {"ok": False, "error": f"Tier {tier!r} must be one of {list(_TIERS)}."}
        elif key == "stage":
            stage = str(value or "").strip()
            if stage == "":
                to_clear.append("stage")
            elif stage in _allowed_stages():
                to_set["stage"] = stage
            else:
                return {"ok": False, "error": f"Stage {stage!r} is not a known discovery stage."}
        elif key == "tools":
            tools = tuple(str(t).strip() for t in (value or []) if str(t).strip())
            valid = _valid_tool_names()
            invalid = [t for t in tools if t not in valid]
            if invalid:
                return {"ok": False, "error": f"Unknown tool(s): {invalid}."}
            to_set["tools"] = list(tools)
        else:  # role | system_prompt
            if value is None or str(value).strip() == "":
                to_clear.append(key)
                continue
            ok, cleaned, err = _sanitize_prompt(value)
            if not ok:
                return {"ok": False, "error": err or "invalid prompt."}
            to_set[key] = cleaned

    for field in to_clear:
        catalog_overrides.clear_field(agent_name, field)
    if to_set:
        catalog_overrides.set_override(agent_name, to_set)

    _audit(agent_name, seed.system, set_fields=sorted(to_set), cleared=sorted(to_clear))
    return {"ok": True, "agent": _view_for(agent_name)}


def _audit(agent_name: str, system: str, *, set_fields: list[str], cleared: list[str]) -> None:
    try:
        from src.runtime.swarm.audit_log import record_audit_event

        record_audit_event(
            "agent.update",
            agent=agent_name,
            system=system,
            set_fields=set_fields,
            cleared=cleared,
        )
    except Exception:  # noqa: BLE001 — audit must never break the edit
        pass


def set_agent_model(agent_name: str, model: str) -> dict[str, Any]:
    """Pin (or, with `auto`, clear) an agent's model — thin wrapper over update."""
    return update_agent(agent_name, {"model": model})


def clear_agent_model(agent_name: str) -> dict[str, Any]:
    """Clear an agent's model pin — thin wrapper over update."""
    seed = registry.get_definition(agent_name)
    if seed is None:
        return {"ok": False, "error": f"Unknown agent {agent_name!r}."}
    agent_overrides.clear_override(agent_name)  # clears only the model field
    _audit(agent_name, seed.system, set_fields=[], cleared=["model"])
    return {"ok": True, "agent": _view_for(agent_name)}


def swarm_summary() -> dict[str, Any]:
    """Compact summary for `agent_status.capabilities.swarm`."""
    reg = registry.get_registry()
    return {
        "workflows": [{"name": w.name, "label": w.label, "agents": len(w.agents)} for w in reg.workflows],
        "agentCount": len(reg.all_agents()),
        "catalogCount": len(registry.get_catalog()),
        "overrides": agent_overrides.get_overrides(),
    }


__all__ = [
    "agents_overview",
    "available_models",
    "governance_state",
    "update_agent",
    "set_agent_model",
    "clear_agent_model",
    "swarm_summary",
]
