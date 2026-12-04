"""SweepTierController — Phase 4 (G-08) progressive radius sweep.

Iterates a documented tier schedule (default 25 km → 50 km → 75 km) and
evaluates four stop conditions per reference §8 G-08:

  • saturation       — cumulative qualified-candidate count ≥ K per asset class
  • marginal_rate    — new-candidate growth at the latest tier < ε
  • max_tier         — schedule exhausted
  • budget           — provider budget cap reached (Phase 12 plumbing; default off)

The controller is a *driver* — it does not fetch or qualify candidates
itself. Callers (the agent's `sweep()`) implement a per-tier callback that
returns the candidate list at that radius. The controller owns:
  • schedule resolution
  • per-tier accumulation and dedup-by-source-id
  • stop-condition evaluation
  • emission of the `sweep_tiers` telemetry block

Reference: docs-vault:docs/08-knowledge/wtb/improvement-plan/2026-05-09_sitescout-improvement-plan.md §8 G-08,
docs-vault:docs/08-knowledge/wtb/improvement-plan/2026-05-09_sitescout-implementation-phases.md §7 Phase 4.
"""
from __future__ import annotations

import logging
import os
from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Callable, Sequence

logger = logging.getLogger(__name__)


def _env_tier_schedule_km() -> tuple[float, ...] | None:
    """Read `REOS_LANDINTEL_TIER_SCHEDULE_KM` (comma-separated) if set.

    Returns the parsed tier schedule or `None` if unset/invalid so the
    documented default (25/50/75) remains the fallback. Sweet-spot
    target: ``"25,50,75,100"``.
    """
    raw = os.getenv("REOS_LANDINTEL_TIER_SCHEDULE_KM", "").strip()
    if not raw:
        return None
    parsed: list[float] = []
    for token in raw.split(","):
        token = token.strip()
        if not token:
            continue
        try:
            parsed.append(float(token))
        except ValueError:
            logger.warning(
                "Ignoring invalid REOS_LANDINTEL_TIER_SCHEDULE_KM token: %r", token
            )
    if not parsed:
        return None
    return tuple(sorted({round(r, 4) for r in parsed if r > 0}))


# ---------------------------------------------------------------------------
# Defaults — sourced from reference §8 G-08
# ---------------------------------------------------------------------------

DEFAULT_TIER_SCHEDULE_KM: tuple[float, ...] = (25.0, 50.0, 75.0)
DEFAULT_K_PER_CATEGORY: int = 10
DEFAULT_EPSILON_MARGINAL: float = 0.10  # 10% growth threshold
SCHEDULE_TOLERANCE_KM: float = 0.001  # treat near-equal radii as identical


@dataclass(frozen=True)
class TierStopCondition:
    """The four documented stop reasons. The string form is what gets persisted."""

    SATURATION: str = "saturation"
    MARGINAL_RATE: str = "marginal_rate_below_epsilon"
    MAX_TIER: str = "max_tier"
    BUDGET: str = "budget"
    QUOTA: str = "quota"
    NONE: str = "none"


STOP = TierStopCondition()


@dataclass
class TierResult:
    """One tier's outcome — the unit persisted into `sweep_tiers[*]`."""

    tier_index: int
    tier_radius_km: float
    raw_count: int
    qualified_count: int
    new_count: int  # net new candidates after dedup-by-source-id vs. prior tiers
    cumulative_count: int  # cumulative dedup-by-source-id across tiers
    by_category: dict[str, int]
    stop_reason: str  # one of TierStopCondition values
    elapsed_ms: float = 0.0
    notes: list[str] = field(default_factory=list)


@dataclass
class TierBatchResult:
    """Aggregate output of a full progressive sweep against ONE anchor."""

    candidates: list[dict[str, Any]]
    tiers: list[TierResult]
    target_id: str | None = None
    final_stop_reason: str = STOP.NONE
    total_elapsed_ms: float = 0.0


# ---------------------------------------------------------------------------
# Schedule resolution
# ---------------------------------------------------------------------------


def resolve_tier_schedule(
    *,
    explicit_schedule: Sequence[float] | None,
    radius_km_cap: float | None,
    default_schedule: Sequence[float] = DEFAULT_TIER_SCHEDULE_KM,
) -> tuple[float, ...]:
    """Return a strictly-increasing tier schedule capped at `radius_km_cap`.

    Behavior:
      • If `explicit_schedule` is provided, sort/dedup and cap at `radius_km_cap`.
      • Else, take the documented default `(25, 50, 75)` and:
          - filter to entries ≤ `radius_km_cap`
          - if `radius_km_cap` is not already present, append it as the final tier
          - if every default tier exceeds the cap, return `(radius_km_cap,)` as a
            single tier (preserves Phase-3 behaviour for short-radius runs)

    `radius_km_cap` of `None` means "no cap" — defaults to the largest tier.
    """
    cap = float(radius_km_cap) if radius_km_cap is not None else None

    # Sweet-spot envelope: when no explicit schedule is provided, prefer the
    # env override (`REOS_LANDINTEL_TIER_SCHEDULE_KM`) before the documented
    # default. Keeps tests and explicit callers untouched.
    if explicit_schedule:
        raw: list[float] = list(explicit_schedule)
    else:
        env_schedule = _env_tier_schedule_km()
        raw = list(env_schedule) if env_schedule else list(default_schedule)
    cleaned = sorted({round(float(r), 4) for r in raw if r and r > 0})
    if not cleaned:
        return (cap,) if cap else (DEFAULT_TIER_SCHEDULE_KM[-1],)

    if cap is None:
        return tuple(cleaned)

    cap_was_binding = cleaned[-1] > cap + SCHEDULE_TOLERANCE_KM
    capped = [r for r in cleaned if r <= cap + SCHEDULE_TOLERANCE_KM]
    if not capped:
        # Cap is below every entry — single-tier sweep at the cap.
        return (cap,)
    # Append the cap as the final tier only when it is *binding* (i.e. it
    # actually dropped at least one entry from the schedule). A non-binding
    # cap leaves the schedule alone.
    if cap_was_binding and abs(capped[-1] - cap) > SCHEDULE_TOLERANCE_KM:
        capped.append(cap)
    final = sorted({round(r, 4) for r in capped})
    return tuple(final)


# ---------------------------------------------------------------------------
# Stop-condition evaluation
# ---------------------------------------------------------------------------


def _candidate_id(candidate: dict[str, Any]) -> str:
    """Best-effort stable id used for dedup-by-source across tiers."""
    sid = candidate.get("source_id") or candidate.get("place_id") or candidate.get("candidate_id")
    if sid:
        return str(sid)
    name = str(candidate.get("name") or candidate.get("company_name") or "").strip().lower()
    lat = candidate.get("lat") or candidate.get("latitude") or ""
    lon = candidate.get("lon") or candidate.get("longitude") or ""
    return f"{name}::{lat}::{lon}"


def _category(candidate: dict[str, Any]) -> str:
    return str(
        candidate.get("category")
        or candidate.get("optimizer_category")
        or candidate.get("asset_class")
        or "other"
    ).strip().lower()


def evaluate_stop_condition(
    *,
    tier_index: int,
    schedule_length: int,
    by_category_so_far: Counter[str],
    new_count_this_tier: int,
    cumulative_count_before_tier: int,
    k_per_category: int = DEFAULT_K_PER_CATEGORY,
    epsilon_marginal: float = DEFAULT_EPSILON_MARGINAL,
    quota_exhausted: bool = False,
    budget_exhausted: bool = False,
) -> str:
    """Return the documented stop reason for the tier just completed.

    Order of precedence: budget > quota > saturation > marginal_rate > max_tier > none.
    """
    if budget_exhausted:
        return STOP.BUDGET
    if quota_exhausted:
        return STOP.QUOTA
    # Saturation: every covered category has hit K.
    if by_category_so_far and all(v >= k_per_category for v in by_category_so_far.values()):
        return STOP.SATURATION
    # Marginal-rate: new growth as fraction of prior cumulative count
    # (avoids div-by-zero for the first tier).
    if cumulative_count_before_tier > 0:
        rate = new_count_this_tier / cumulative_count_before_tier
        if rate < epsilon_marginal:
            return STOP.MARGINAL_RATE
    # Schedule exhausted.
    if tier_index >= schedule_length - 1:
        return STOP.MAX_TIER
    return STOP.NONE


# ---------------------------------------------------------------------------
# Main controller
# ---------------------------------------------------------------------------


class SweepTierController:
    """Progressive-tier driver. Caller-supplied per-tier callback returns
    that tier's raw candidate dicts; the controller handles dedup,
    accumulation, stop-condition evaluation, and telemetry."""

    def __init__(
        self,
        *,
        schedule: Sequence[float] = DEFAULT_TIER_SCHEDULE_KM,
        k_per_category: int = DEFAULT_K_PER_CATEGORY,
        epsilon_marginal: float = DEFAULT_EPSILON_MARGINAL,
    ) -> None:
        self._schedule = tuple(schedule)
        self._k_per_category = max(1, int(k_per_category))
        self._epsilon = max(0.0, float(epsilon_marginal))

    def run(
        self,
        *,
        target_id: str | None,
        per_tier_fn: Callable[[float], list[dict[str, Any]]],
        quota_check: Callable[[], bool] | None = None,
        budget_check: Callable[[], bool] | None = None,
        on_tier_start: Callable[[int, float], None] | None = None,
    ) -> TierBatchResult:
        """Walk the tier schedule. Stop on the first triggering condition.

        `per_tier_fn(radius_km)` returns the raw candidate dicts for that
        tier. Candidates already seen at a previous tier (same source id or
        coordinate fingerprint) are filtered out before the stop-condition
        check, so saturation reflects *new* facilities only.
        """
        import time as _time

        seen_ids: set[str] = set()
        accumulated: list[dict[str, Any]] = []
        by_category: Counter[str] = Counter()
        tiers: list[TierResult] = []
        final_reason = STOP.NONE
        t_total = _time.time()

        for index, radius_km in enumerate(self._schedule):
            t_tier = _time.time()
            if on_tier_start:
                try:
                    on_tier_start(index, float(radius_km))
                except Exception as exc:  # pragma: no cover — defensive
                    logger.warning("on_tier_start callback raised: %s", exc)

            try:
                raw = list(per_tier_fn(float(radius_km)))
            except Exception as exc:
                logger.warning(
                    "Tier %d (%.1f km) per_tier_fn failed: %s",
                    index, radius_km, exc,
                )
                raw = []

            new_this_tier: list[dict[str, Any]] = []
            for candidate in raw:
                if not isinstance(candidate, dict):
                    continue
                cid = _candidate_id(candidate)
                if cid in seen_ids:
                    continue
                seen_ids.add(cid)
                new_this_tier.append(candidate)

            cumulative_before = len(accumulated)
            accumulated.extend(new_this_tier)
            for c in new_this_tier:
                by_category[_category(c)] += 1

            quota_exhausted = bool(quota_check and quota_check())
            budget_exhausted = bool(budget_check and budget_check())

            stop_reason = evaluate_stop_condition(
                tier_index=index,
                schedule_length=len(self._schedule),
                by_category_so_far=by_category,
                new_count_this_tier=len(new_this_tier),
                cumulative_count_before_tier=cumulative_before,
                k_per_category=self._k_per_category,
                epsilon_marginal=self._epsilon,
                quota_exhausted=quota_exhausted,
                budget_exhausted=budget_exhausted,
            )
            tier_record = TierResult(
                tier_index=index,
                tier_radius_km=float(radius_km),
                raw_count=len(raw),
                qualified_count=len(new_this_tier),
                new_count=len(new_this_tier),
                cumulative_count=len(accumulated),
                by_category=dict(by_category),
                stop_reason=stop_reason,
                elapsed_ms=round((_time.time() - t_tier) * 1000.0, 2),
            )
            tiers.append(tier_record)
            if stop_reason != STOP.NONE:
                final_reason = stop_reason
                break

        if final_reason == STOP.NONE:
            # Schedule exhausted without an earlier trigger.
            final_reason = STOP.MAX_TIER

        return TierBatchResult(
            candidates=accumulated,
            tiers=tiers,
            target_id=target_id,
            final_stop_reason=final_reason,
            total_elapsed_ms=round((_time.time() - t_total) * 1000.0, 2),
        )

    @property
    def schedule(self) -> tuple[float, ...]:
        return self._schedule
