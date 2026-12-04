"""Neutral **write** tools — they ONLY stage a :class:`ChangeOp`.

These are the write half of the agent tool surface. Unlike read tools (which stay
live), a write tool never touches a store: it validates its args against a
Pydantic subset of ``KGEntity`` and returns a staged :class:`ChangeOp`. A
:class:`ChangeStagingSession` collects the ops under a hard ``max_changes``
budget (the change-set spirit of ``guardrails.budget_remaining``). The staged
set is later handed to the :class:`ChangeSetEngine` for dry-run / apply.

Exposed as ToolSpec-shaped handlers (``name`` / ``description`` /
``input_schema`` / ``handler``) so they slot into the provider tool-loop when it
is wired up — without importing the (parallel-work) providers package.
"""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from pydantic import BaseModel, ConfigDict

from src.agentic_layer.changeset.flags import max_changes
from src.agentic_layer.changeset.ops import ChangeOp, ChangeSet


class ChangeBudgetExceeded(RuntimeError):
    """Raised when a staging session exceeds its ``max_changes`` budget."""


# ── Pydantic subset of KGEntity accepted by the KG write tool ────────────────
class KGEntityUpsertArgs(BaseModel):
    """The writable slice of ``KGEntity`` a change-op may set (extra keys dropped)."""

    model_config = ConfigDict(extra="ignore", str_strip_whitespace=True)

    entity_id: str | None = None
    canonical_name: str
    entity_type: str = "company"
    country_iso2: str | None = None
    asset_class: str | None = None
    latitude: float | None = None
    longitude: float | None = None
    address_line: str | None = None
    locality: str | None = None
    region: str | None = None
    area_sqm: float | None = None
    price_per_sqm: float | None = None
    rezoning_probability: float | None = None
    land_relevance_score: float | None = None
    investment_score: float | None = None
    gdv: float | None = None


@dataclass(frozen=True)
class ChangeToolSpec:
    """A ToolSpec-shaped write tool that stages (never executes) a change-op."""

    name: str
    description: str
    input_schema: dict[str, Any]
    handler: Callable[[dict[str, Any]], ChangeOp]


# ── tool handlers (pure: build + validate a ChangeOp) ────────────────────────
def _kg_upsert_entity(args: dict[str, Any]) -> ChangeOp:
    parsed = KGEntityUpsertArgs.model_validate(args or {})
    payload = parsed.model_dump(exclude_none=True)
    return ChangeOp(
        verb="create",  # create = insert-or-overwrite (idempotent upsert)
        entity="kg_entity",
        args=payload,
        target_id=payload.get("entity_id"),
        summary=f"Upsert KG entity '{parsed.canonical_name}'"
        + (f" ({parsed.country_iso2})" if parsed.country_iso2 else ""),
    )


def _kg_delete_entity(args: dict[str, Any]) -> ChangeOp:
    entity_id = str((args or {}).get("entity_id") or (args or {}).get("target_id") or "").strip()
    if not entity_id:
        raise ValueError("kg_delete_entity requires entity_id")
    return ChangeOp(
        verb="delete", entity="kg_entity", target_id=entity_id,
        summary=f"Delete KG entity {entity_id}",
    )


def _candidate_update(args: dict[str, Any]) -> ChangeOp:
    a = args or {}
    cid = str(a.get("candidate_id") or a.get("target_id") or "").strip()
    if not cid:
        raise ValueError("candidate_update requires candidate_id")
    patch = dict(a.get("patch") or {k: v for k, v in a.items() if k not in ("candidate_id", "target_id")})
    return ChangeOp(
        verb="update", entity="candidate", target_id=cid, args=patch,
        summary=f"Update candidate {cid}",
    )


def _candidate_reject(args: dict[str, Any]) -> ChangeOp:
    a = args or {}
    cid = str(a.get("candidate_id") or a.get("target_id") or "").strip()
    if not cid:
        raise ValueError("candidate_reject requires candidate_id")
    reason = str(a.get("reason") or "").strip()
    return ChangeOp(
        verb="update", entity="candidate", target_id=cid,
        args={"approval_state": "rejected", "promote_to_optimizer": False, **({"reason": reason} if reason else {})},
        summary=f"Reject candidate {cid}",
    )


WRITE_TOOLS: dict[str, ChangeToolSpec] = {
    "kg_upsert_entity": ChangeToolSpec(
        name="kg_upsert_entity",
        description="Stage an insert-or-update of one KG entity (curation). Does not write until the change-set is applied.",
        input_schema={
            "type": "object",
            "properties": {
                "canonical_name": {"type": "string"},
                "country_iso2": {"type": "string"},
                "entity_type": {"type": "string"},
                "asset_class": {"type": "string"},
                "land_relevance_score": {"type": "number"},
            },
            "required": ["canonical_name"],
        },
        handler=_kg_upsert_entity,
    ),
    "kg_delete_entity": ChangeToolSpec(
        name="kg_delete_entity",
        description="Stage deletion of one KG entity by entity_id.",
        input_schema={
            "type": "object",
            "properties": {"entity_id": {"type": "string"}},
            "required": ["entity_id"],
        },
        handler=_kg_delete_entity,
    ),
    "candidate_update": ChangeToolSpec(
        name="candidate_update",
        description="Stage a field patch on one discovered candidate (writes the ApprovalGate schema).",
        input_schema={
            "type": "object",
            "properties": {"candidate_id": {"type": "string"}, "patch": {"type": "object"}},
            "required": ["candidate_id"],
        },
        handler=_candidate_update,
    ),
    "candidate_reject": ChangeToolSpec(
        name="candidate_reject",
        description="Stage a rejection of one candidate (approval_state=rejected; promote_to_optimizer=false).",
        input_schema={
            "type": "object",
            "properties": {"candidate_id": {"type": "string"}, "reason": {"type": "string"}},
            "required": ["candidate_id"],
        },
        handler=_candidate_reject,
    ),
}


class ChangeStagingSession:
    """Collects staged change-ops under a hard ``max_changes`` budget."""

    def __init__(self, *, budget: int | None = None) -> None:
        self._ops: list[ChangeOp] = []
        self._budget = budget if budget is not None else max_changes()

    @property
    def ops(self) -> list[ChangeOp]:
        return list(self._ops)

    @property
    def remaining(self) -> int:
        return max(0, self._budget - len(self._ops))

    def call(self, tool_name: str, args: dict[str, Any]) -> ChangeOp:
        tool = WRITE_TOOLS.get(tool_name)
        if tool is None:
            raise KeyError(f"unknown write tool {tool_name!r}")
        if self.remaining <= 0:
            raise ChangeBudgetExceeded(
                f"change budget of {self._budget} ops exhausted for this change-set"
            )
        op = tool.handler(args)
        self._ops.append(op)
        return op

    def build(self, *, run_ref: str | None = None) -> ChangeSet:
        return ChangeSet(ops=tuple(self._ops), run_ref=run_ref)


def write_tool_specs() -> list[ChangeToolSpec]:
    return list(WRITE_TOOLS.values())


__all__ = [
    "ChangeToolSpec",
    "ChangeStagingSession",
    "ChangeBudgetExceeded",
    "KGEntityUpsertArgs",
    "WRITE_TOOLS",
    "write_tool_specs",
]
