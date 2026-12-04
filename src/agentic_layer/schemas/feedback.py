"""Feedback + posterior schemas — Phase 8 (G-13 / G-18).

Typed records for the RLAIF feedback loop and the active-learning posteriors.
The schemas are deliberately minimal — they model the existing SQLite columns
plus the Phase-8 active-learning addition.

Reference: docs-vault:docs/08-knowledge/wtb/improvement-plan/2026-05-09_sitescout-improvement-plan.md §8 G-13 / G-18.
"""
from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator


# ---------------------------------------------------------------------------
# FieldFeedbackRecord — typed surface over the existing SQLite row shape
# ---------------------------------------------------------------------------


class FieldFeedbackRecord(BaseModel):
    """One row of the documented `field_feedback` table.

    Shape matches `cache/agentic_memory.db.field_feedback` columns so the
    Phase-8 Postgres adapter can mirror the schema 1:1. Optional fields
    cover the difference between the SQLite row and the in-memory dict the
    existing `AgenticMemoryManager` consumes.
    """

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    feedback_id: int | None = None
    timestamp: datetime | None = None
    run_ref: str = Field(min_length=1)
    task_index: int = 0
    target: str = ""
    coordinates: str = ""
    verified: bool
    actual_gdv_local: float | None = None
    notes: str = ""
    reward_signal: float = 0.0
    submitted_by: str = "analyst"

    @field_validator("reward_signal")
    @classmethod
    def _validate_reward(cls, value: float) -> float:
        # Documented signals are +1.0, -0.8, -0.4. Validate we're in [-1, 1].
        if not (-1.0 <= value <= 1.0):
            raise ValueError(f"reward_signal must be in [-1.0, 1.0]; got {value}")
        return float(value)

    def to_serializable(self) -> dict[str, Any]:
        return self.model_dump(mode="json")


# ---------------------------------------------------------------------------
# QueryPosterior — Beta-Bernoulli posterior per
# `(geography, asset_class, provider, query_pattern)` tuple
# ---------------------------------------------------------------------------


class QueryPosterior(BaseModel):
    """Beta(α, β) posterior over the success probability of one query pattern.

    Updated by the meta-tool job: every time a candidate produced by
    `(geography, asset_class, provider, query_pattern)` is
    field-verified, `successes` and `total` are incremented.

    Thompson Sampling draws a sample from `Beta(successes + 1, total - successes + 1)`.
    With `successes = total = 0`, the prior is Uniform(0, 1) — neutral cold start.
    """

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    geography: str = "GLOBAL"
    asset_class: str = "any"
    provider: str = "any"
    query_pattern: str = Field(min_length=1)
    successes: int = 0
    total: int = 0
    last_updated_at: datetime | None = None

    @field_validator("successes", "total")
    @classmethod
    def _validate_non_negative(cls, value: int) -> int:
        if value < 0:
            raise ValueError(f"counter must be non-negative; got {value}")
        return int(value)

    def beta_alpha(self) -> float:
        return float(self.successes + 1)

    def beta_beta(self) -> float:
        return float(max(0, self.total - self.successes) + 1)

    def posterior_mean(self) -> float:
        """Posterior mean of `Beta(α, β)`. Used for ranking when a deterministic
        order is required (e.g. UI display); Thompson Sampling uses a draw."""
        a = self.beta_alpha()
        b = self.beta_beta()
        return round(a / (a + b), 4)

    def to_serializable(self) -> dict[str, Any]:
        return self.model_dump(mode="json")


def make_posterior_key(
    *,
    geography: str | None,
    asset_class: str | None,
    provider: str | None,
    query_pattern: str,
) -> tuple[str, str, str, str]:
    """The canonical key tuple. Phase-8 store uses this as the unique index."""
    return (
        (geography or "GLOBAL").strip().upper() or "GLOBAL",
        (asset_class or "any").strip().lower() or "any",
        (provider or "any").strip().lower() or "any",
        query_pattern.strip().lower(),
    )


def utc_now() -> datetime:
    return datetime.now(UTC)
