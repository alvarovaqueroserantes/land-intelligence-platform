"""Tier-3 P2.1 — Temporal Knowledge Graph layer.

Append-only fact store that versions every property change on a KG entity:
price changes, zoning changes, ownership changes, catalyst announcements.
Enables queries like: "Show me parcels where price_per_sqm dropped >10%
in the last 90 days" and "Which zones were rezoned from agricultural to
industrial in 2025?"
"""
from __future__ import annotations

import json
import logging
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

logger = logging.getLogger(__name__)

# ── Schemas ──────────────────────────────────────────────────────────────────


class TemporalKGFact(BaseModel):
    """A single versioned observation of an entity property."""

    entity_id: str = Field(min_length=1)
    property: str = Field(min_length=1, description="e.g. 'price_per_sqm', 'zoning_type', 'owner_name'")
    value: Any
    observed_at: str = Field(default_factory=lambda: datetime.now(UTC).isoformat())
    run_ref: str = ""
    source: str = "market_sweep"  # market_sweep | geo_audit | manual_correction | catalyst_scout
    confidence: float = 1.0
    previous_value: Any = None  # the value it replaced (if known)


class TemporalChange(BaseModel):
    """A detected change between two temporal observations."""

    entity_id: str
    property: str
    from_value: Any
    to_value: Any
    from_observed_at: str
    to_observed_at: str
    change_type: str = "update"  # update | create | delete
    delta_pct: float | None = None  # for numeric properties


# ── Store ────────────────────────────────────────────────────────────────────


class TemporalKGStore:
    """Append-only JSONL temporal fact store.

    ``current_value(entity_id, property)`` returns the latest observation.
    ``history(entity_id, property)`` returns the full timeline.
    ``detect_changes(since)`` finds properties that changed in a time window.
    """

    def __init__(self, store_path: Path | None = None) -> None:
        self._path = store_path or self._default_path()
        self._index: dict[str, list[int]] = {}  # entity_id → byte offsets
        self._facts: list[TemporalKGFact] = []
        self._load()

    @staticmethod
    def _default_path() -> Path:
        try:
            from src.config.settings import config as _cfg

            return _cfg.Paths.BASE_DIR / "data" / "runtime" / "swarm" / "temporal_kg.jsonl"
        except Exception:
            return Path("data/runtime/swarm/temporal_kg.jsonl")

    # ── persistence ───────────────────────────────────────────────────────

    def _load(self) -> None:
        if not self._path.exists():
            return
        try:
            with self._path.open("r", encoding="utf-8") as f:
                for offset, line in enumerate(f):
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        fact = TemporalKGFact.model_validate_json(line)
                        self._facts.append(fact)
                        self._index.setdefault(fact.entity_id, []).append(len(self._facts) - 1)
                    except Exception:
                        continue
        except OSError:
            pass

    def _append(self, fact: TemporalKGFact) -> None:
        self._path.parent.mkdir(parents=True, exist_ok=True)
        try:
            with self._path.open("a", encoding="utf-8") as f:
                f.write(fact.model_dump_json() + "\n")
            self._facts.append(fact)
            self._index.setdefault(fact.entity_id, []).append(len(self._facts) - 1)
        except OSError as exc:
            logger.warning("Temporal KG append failed: %s", exc)

    # ── public API ────────────────────────────────────────────────────────

    def record_fact(
        self,
        entity_id: str,
        property: str,
        value: Any,
        *,
        run_ref: str = "",
        source: str = "market_sweep",
        confidence: float = 1.0,
    ) -> TemporalKGFact:
        """Record a new temporal observation. Auto-detects the previous value."""
        prev = self.current_value(entity_id, property)
        fact = TemporalKGFact(
            entity_id=entity_id,
            property=property,
            value=value,
            run_ref=run_ref,
            source=source,
            confidence=confidence,
            previous_value=prev,
        )
        self._append(fact)
        return fact

    def current_value(self, entity_id: str, property: str) -> Any:
        """Latest known value for (entity_id, property), or None."""
        offsets = self._index.get(entity_id, [])
        for idx in reversed(offsets):
            fact = self._facts[idx]
            if fact.property == property:
                return fact.value
        return None

    def history(self, entity_id: str, property: str) -> list[TemporalKGFact]:
        """Full timeline for (entity_id, property), oldest first."""
        offsets = self._index.get(entity_id, [])
        return [self._facts[i] for i in offsets if self._facts[i].property == property]

    def detect_changes(
        self,
        since: str | None = None,
        *,
        property: str | None = None,
        change_type: str | None = None,
        limit: int = 100,
    ) -> list[TemporalChange]:
        """Find entities whose properties changed within a time window."""
        changes: list[TemporalChange] = []
        cutoff = since
        by_entity_prop: dict[tuple[str, str], list[TemporalKGFact]] = {}
        for fact in self._facts:
            if cutoff and fact.observed_at < cutoff:
                continue
            if property and fact.property != property:
                continue
            key = (fact.entity_id, fact.property)
            by_entity_prop.setdefault(key, []).append(fact)
        for (eid, prop), facts in by_entity_prop.items():
            if len(facts) < 2:
                continue
            latest = facts[-1]
            previous = facts[-2]
            delta = None
            try:
                new_v = float(latest.value)
                old_v = float(previous.value)
                if old_v != 0:
                    delta = round((new_v - old_v) / abs(old_v) * 100, 2)
            except (TypeError, ValueError):
                pass
            changes.append(TemporalChange(
                entity_id=eid,
                property=prop,
                from_value=previous.value,
                to_value=latest.value,
                from_observed_at=previous.observed_at,
                to_observed_at=latest.observed_at,
                change_type="update",
                delta_pct=delta,
            ))
        changes.sort(key=lambda c: c.to_observed_at, reverse=True)
        return changes[:limit]

    @property
    def fact_count(self) -> int:
        return len(self._facts)


__all__ = ["TemporalKGFact", "TemporalChange", "TemporalKGStore"]
