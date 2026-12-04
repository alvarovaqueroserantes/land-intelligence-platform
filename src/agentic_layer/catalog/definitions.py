"""``AgentDefinition`` — the frozen, validated schema for one catalogued agent.

Every agent across the three systems (``assistant`` swarm, ``discovery`` stages,
``tribunal`` board) is described by one :class:`AgentDefinition`. The schema is
deliberately a superset of the three legacy shapes so the seed can round-trip
today's values losslessly:

* the assistant ``registry.Agent`` (``system_prompt`` / ``tools`` /
  ``model`` / ``complexity_default`` / ``workflow``),
* a discovery ``LandStageAgent`` (``stage`` + a ``tier``),
* a tribunal ``graph/agents`` node (a module-constant ``system_prompt``).

Two prompt fields, by design:

* ``role`` — an **additive** instruction prepended to the code/legacy prompt.
  Empty in the seed → byte-identical resolution.
* ``system_prompt`` — a **full override** of the code prompt. ``None`` in the
  seed → the code/legacy prompt is used unchanged.

Frozen + hashable so definitions can live in ``lru_cache``-d indexes.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, field_validator

AgentSystem = Literal["assistant", "discovery", "tribunal"]
AgentKind = Literal["orchestrator", "subagent"]
AgentAutonomy = Literal["deterministic", "hybrid", "goal"]
AgentTier = Literal["low", "medium", "high"]


class AgentDefinition(BaseModel):
    """One catalogued agent. Immutable + hashable (safe inside cached indexes)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    name: str
    system: AgentSystem
    label: str = ""
    description: str = ""
    #: ADDITIVE prompt — prepended to the code/legacy prompt (empty ⇒ no-op).
    role: str = ""
    kind: AgentKind = "subagent"
    autonomy: AgentAutonomy = "hybrid"
    #: Tool allow-list (advisory for discovery/tribunal; authoritative for the
    #: assistant swarm agents where it already gates the ReAct loop).
    tools: tuple[str, ...] = ()
    tier: AgentTier = "medium"
    #: Discovery stage key (must be in ``_STAGES``) — ``None`` for non-discovery.
    stage: str | None = None
    #: Full system-prompt override — ``None`` ⇒ use the code/legacy default.
    system_prompt: str | None = None
    #: Explicit model pin — ``None`` ⇒ resolve via ``tier``.
    model: str | None = None
    #: Assistant complexity default (``normal`` | ``high``); inert elsewhere.
    complexity_default: str = "normal"
    #: Parent workflow (assistant swarm only) — ``None`` elsewhere.
    workflow: str | None = None

    @field_validator("tools", mode="before")
    @classmethod
    def _coerce_tools(cls, value: object) -> tuple[str, ...]:
        if value is None:
            return ()
        if isinstance(value, (list, tuple)):
            return tuple(str(t).strip() for t in value if str(t).strip())
        return (str(value).strip(),) if str(value).strip() else ()

    @field_validator("name", mode="before")
    @classmethod
    def _coerce_name(cls, value: object) -> str:
        name = str(value or "").strip()
        if not name:
            raise ValueError("AgentDefinition.name must be non-empty")
        return name

    @field_validator("complexity_default", mode="before")
    @classmethod
    def _coerce_complexity(cls, value: object) -> str:
        v = str(value or "normal").strip().lower()
        return v if v in {"normal", "high"} else "normal"

    def with_overrides(self, patch: dict[str, object] | None) -> "AgentDefinition":
        """Return a copy with a validated override ``patch`` applied.

        Only the operator-tunable fields are honoured
        (``model`` / ``tier`` / ``role`` / ``system_prompt`` / ``tools`` /
        ``stage``); everything else (identity + topology) is immutable. Unknown
        keys are ignored so a forward-compatible override file never raises.
        """
        if not patch:
            return self
        allowed = {"model", "tier", "role", "system_prompt", "tools", "stage"}
        clean = {k: v for k, v in patch.items() if k in allowed and v is not None}
        if not clean:
            return self
        return self.model_copy(update=clean)


__all__ = [
    "AgentDefinition",
    "AgentSystem",
    "AgentKind",
    "AgentAutonomy",
    "AgentTier",
]
