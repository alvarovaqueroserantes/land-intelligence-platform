"""Hierarchical swarm registry — loads `config/agent_registry.yaml` into typed,
frozen dataclasses: the Planner Master, the Workflows (sub-planners) and the Agents
under each. This is the single source of truth the Planner Master + Sub-Planners
route over, and the developer Agent Console reads. Persisted per-agent model
overrides are applied separately (`agent_overrides.py` + `model_policy.py`); the
registry itself stays the static declaration.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Any

from src.agentic_layer.catalog.definitions import AgentDefinition
from src.agentic_layer.catalog.tier_map import canonical_tier
from src.config.settings import config

logger = logging.getLogger(__name__)

# Phase 2: the unified catalog (`agent_catalog.yaml`) is the source of truth and
# absorbs the assistant spine from `agent_registry.yaml`. When the catalog is
# absent we fall back to the legacy registry file, so nothing breaks pre-seed.
_CATALOG_PATH = config.Paths.CONFIG_DIR / "agent_catalog.yaml"
_REGISTRY_PATH = config.Paths.CONFIG_DIR / "agent_registry.yaml"


@dataclass(frozen=True)
class Agent:
    name: str
    label: str
    description: str
    system_prompt: str
    tools: tuple[str, ...]
    default_model: str
    complexity_default: str  # "normal" | "high"
    workflow: str            # parent workflow name


@dataclass(frozen=True)
class Workflow:
    name: str
    label: str
    description: str
    system_prompt: str
    model: str               # the sub-planner routing model
    agents: tuple[Agent, ...]


@dataclass(frozen=True)
class PlannerMaster:
    label: str
    description: str
    system_prompt: str
    model: str


@dataclass(frozen=True)
class Registry:
    master: PlannerMaster
    workflows: tuple[Workflow, ...]
    _agents: dict[str, Agent] = field(default_factory=dict)
    _workflows: dict[str, Workflow] = field(default_factory=dict)

    def workflow(self, name: str) -> Workflow | None:
        return self._workflows.get(name)

    def agent(self, name: str) -> Agent | None:
        return self._agents.get(name)

    def all_agents(self) -> list[Agent]:
        return list(self._agents.values())


def _str(value: Any) -> str:
    return str(value or "").strip()


def _load_yaml() -> dict[str, Any]:
    """Load the unified catalog (preferred) or the legacy registry (fallback).

    The catalog's ``planner_master`` + ``workflows`` spine is a verbatim copy of
    the registry, so ``get_registry()`` is byte-identical whichever loads."""
    import yaml

    path = _CATALOG_PATH if _CATALOG_PATH.exists() else _REGISTRY_PATH
    if not path.exists():
        raise FileNotFoundError(f"agent catalog/registry not found: {path}")
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if not isinstance(data, dict):
        raise ValueError("agent catalog/registry must be a mapping")
    return data


@lru_cache(maxsize=1)
def get_registry() -> Registry:
    """Load + cache the registry. `reload_registry()` clears the cache."""
    data = _load_yaml()
    pm = data.get("planner_master") or {}
    master = PlannerMaster(
        label=_str(pm.get("label")) or "Planner Master",
        description=_str(pm.get("description")),
        system_prompt=_str(pm.get("system_prompt")),
        model=_str(pm.get("model")) or "deepseek-v4-pro",
    )

    workflows: list[Workflow] = []
    agents_index: dict[str, Agent] = {}
    workflows_index: dict[str, Workflow] = {}
    for wf in data.get("workflows") or []:
        wf_name = _str(wf.get("name"))
        agents: list[Agent] = []
        for ag in wf.get("agents") or []:
            agent = Agent(
                name=_str(ag.get("name")),
                label=_str(ag.get("label")) or _str(ag.get("name")),
                description=_str(ag.get("description")),
                system_prompt=_str(ag.get("system_prompt")),
                tools=tuple(str(t).strip() for t in (ag.get("tools") or []) if str(t).strip()),
                default_model=_str(ag.get("model")) or "deepseek-v4-pro",
                complexity_default=(_str(ag.get("complexity_default")) or "normal").lower(),
                workflow=wf_name,
            )
            if agent.name:
                agents.append(agent)
                agents_index[agent.name] = agent
        workflow = Workflow(
            name=wf_name,
            label=_str(wf.get("label")) or wf_name,
            description=_str(wf.get("description")),
            system_prompt=_str(wf.get("system_prompt")),
            model=_str(wf.get("model")) or "deepseek-v4-pro",
            agents=tuple(agents),
        )
        if workflow.name:
            workflows.append(workflow)
            workflows_index[workflow.name] = workflow

    if not workflows:
        raise ValueError("agent registry declares no workflows")

    return Registry(
        master=master,
        workflows=tuple(workflows),
        _agents=agents_index,
        _workflows=workflows_index,
    )


def reload_registry() -> Registry:
    get_registry.cache_clear()
    get_catalog.cache_clear()
    _catalog_index.cache_clear()
    return get_registry()


# ══════════════════════════════════════════════════════════════════════════════
# Unified catalog (Phase 2) — assistant + discovery + tribunal definitions.
#
# lru_cache discipline: `get_catalog()` / `_catalog_index()` cache the SEED only.
# Operator overrides are NEVER baked into that cache — they are read FRESH (via
# `catalog_overrides`, itself a 5s TTL + write-bust cache) at each resolution
# site through `resolved_definition()`.
# ══════════════════════════════════════════════════════════════════════════════


def _assistant_defs_from_spine(data: dict[str, Any]) -> list[AgentDefinition]:
    defs: list[AgentDefinition] = []
    pm = data.get("planner_master") or {}
    if pm:
        defs.append(
            AgentDefinition(
                name="planner_master",
                system="assistant",
                label=_str(pm.get("label")) or "Planner Master",
                description=_str(pm.get("description")),
                kind="orchestrator",
                autonomy="goal",
                tier=canonical_tier(_str(pm.get("model")) or "planner"),
                system_prompt=_str(pm.get("system_prompt")) or None,
                model=_str(pm.get("model")) or None,
            )
        )
    for wf in data.get("workflows") or []:
        wf_name = _str(wf.get("name"))
        for ag in wf.get("agents") or []:
            name = _str(ag.get("name"))
            if not name:
                continue
            complexity = (_str(ag.get("complexity_default")) or "normal").lower()
            model = _str(ag.get("model")) or "deepseek-v4-pro"
            defs.append(
                AgentDefinition(
                    name=name,
                    system="assistant",
                    label=_str(ag.get("label")) or name,
                    description=_str(ag.get("description")),
                    kind="subagent",
                    autonomy="hybrid",
                    tools=tuple(str(t).strip() for t in (ag.get("tools") or []) if str(t).strip()),
                    tier=canonical_tier(complexity if complexity == "high" else model),
                    system_prompt=_str(ag.get("system_prompt")) or None,
                    model=model,
                    complexity_default=complexity,
                    workflow=wf_name,
                )
            )
    return defs


def _defs_from_section(
    data: dict[str, Any], key: str, system: str
) -> list[AgentDefinition]:
    out: list[AgentDefinition] = []
    for raw in data.get(key) or []:
        if not isinstance(raw, dict) or not _str(raw.get("name")):
            continue
        payload = {**raw, "system": system}
        try:
            out.append(AgentDefinition(**payload))
        except Exception as exc:  # noqa: BLE001 — a bad row must not break the catalog
            logger.warning("skipping malformed %s definition %r: %s", key, raw.get("name"), exc)
    return out


@lru_cache(maxsize=1)
def get_catalog() -> tuple[AgentDefinition, ...]:
    """All catalogued agents across every system (SEED only — no overrides)."""
    data = _load_yaml()
    defs: list[AgentDefinition] = []
    defs.extend(_assistant_defs_from_spine(data))
    defs.extend(_defs_from_section(data, "assistant_specialists", "assistant"))
    defs.extend(_defs_from_section(data, "discovery_stages", "discovery"))
    defs.extend(_defs_from_section(data, "discovery_specialists", "discovery"))
    defs.extend(_defs_from_section(data, "tribunal_board", "tribunal"))
    return tuple(defs)


@lru_cache(maxsize=1)
def _catalog_index() -> dict[str, AgentDefinition]:
    return {d.name: d for d in get_catalog()}


def get_definition(name: str) -> AgentDefinition | None:
    """The SEED definition for ``name`` (no overrides applied)."""
    return _catalog_index().get((name or "").strip())


def resolved_definition(name: str) -> AgentDefinition | None:
    """The definition for ``name`` with the operator override applied FRESH.

    This is the resolution-site entry point: it reads the override store (5s TTL
    + write-bust) on every call so a cockpit edit lands within seconds without
    ever mutating the seed cache."""
    base = get_definition(name)
    if base is None:
        return None
    from src.agentic_layer.catalog import catalog_overrides

    return base.with_overrides(catalog_overrides.get_override(name))


def by_system(system: str) -> list[AgentDefinition]:
    """All SEED definitions belonging to one system (assistant/discovery/tribunal)."""
    key = (system or "").strip().lower()
    return [d for d in get_catalog() if d.system == key]


def stage_definitions() -> list[AgentDefinition]:
    """The discovery definitions that map to a pipeline stage (``stage`` set)."""
    return [d for d in get_catalog() if d.system == "discovery" and d.stage]


def load_stage_agents() -> dict[str, tuple[str, str, str | None]]:
    """``stage → (tier, role, system_prompt|None)`` with overrides applied FRESH.

    Consumed by the discovery orchestrator to inject per-stage governance into
    the stage agents. Only definitions with a non-null ``stage`` are returned."""
    out: dict[str, tuple[str, str, str | None]] = {}
    for d in stage_definitions():
        rd = resolved_definition(d.name) or d
        out[d.stage] = (rd.tier, rd.role, rd.system_prompt)  # type: ignore[index]
    return out


def workflow_catalog() -> list[dict[str, Any]]:
    """Serialisable summary for the Planner Master prompt / API."""
    reg = get_registry()
    return [
        {"name": w.name, "label": w.label, "description": w.description,
         "agents": [a.name for a in w.agents]}
        for w in reg.workflows
    ]


def agent_catalog() -> list[dict[str, Any]]:
    """Serialisable agent summary (static fields only) for the API / Console."""
    reg = get_registry()
    return [
        {"name": a.name, "label": a.label, "workflow": a.workflow,
         "description": a.description, "system_prompt": a.system_prompt,
         "tools": list(a.tools), "default_model": a.default_model,
         "complexity_default": a.complexity_default}
        for a in reg.all_agents()
    ]


__all__ = [
    "Agent", "Workflow", "PlannerMaster", "Registry",
    "get_registry", "reload_registry", "workflow_catalog", "agent_catalog",
    # Phase 2 — unified catalog surface
    "AgentDefinition", "get_catalog", "get_definition", "resolved_definition",
    "by_system", "stage_definitions", "load_stage_agents",
]
