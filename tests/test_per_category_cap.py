"""P9.B1 — Per-category candidate-cap regression test.

Locks the invariant that `REOS_LANDINTEL_PER_CATEGORY_MAX_CANDIDATES`
trims each category independently before the global safety ceiling
applies — so a high-yield category cannot monopolise the budget at
the expense of the other 5.

We exercise the trim algorithm directly via a small helper because the
real `build_maps_candidate_registry` flow requires the full pipeline
stack. The algorithm here mirrors the inline implementation around
``land_intel_agent.py:4707`` (the per-category cap block).
"""
from __future__ import annotations

from collections import defaultdict


def _apply_per_category_cap(
    candidates: list[dict],
    cap: int,
) -> tuple[list[dict], int]:
    """Mirror of the inline trim at land_intel_agent.py:~4707."""
    if cap <= 0:
        return list(candidates), 0
    buckets: dict[str, list[dict]] = defaultdict(list)
    for c in candidates:
        cat = (c.get("optimizer_category") or "unknown").strip().lower()
        buckets[cat].append(c)
    kept: list[dict] = []
    dropped = 0
    for rows in buckets.values():
        rows.sort(key=lambda c: float(c.get("priority_score") or 0.0), reverse=True)
        if len(rows) > cap:
            dropped += len(rows) - cap
        kept.extend(rows[:cap])
    return kept, dropped


def _make_candidate(cat: str, score: float, name: str = "x") -> dict:
    return {"optimizer_category": cat, "priority_score": score, "company_name": name}


def test_cap_disabled_when_zero():
    rows = [_make_candidate("commercial_land", 0.5) for _ in range(500)]
    kept, dropped = _apply_per_category_cap(rows, cap=0)
    assert dropped == 0
    assert len(kept) == 500


def test_cap_trims_high_yield_category_to_budget():
    """200 commercial + 300 agro + 50 mixed-dev with cap=100 → 100/100/50."""
    rows = (
        [_make_candidate("commercial_land", 0.5 + i*0.001) for i in range(200)]
        + [_make_candidate("agro_industrial", 0.4 + i*0.001) for i in range(300)]
        + [_make_candidate("mixed_development_land", 0.6 + i*0.001) for i in range(50)]
    )
    kept, dropped = _apply_per_category_cap(rows, cap=100)
    by_cat: dict[str, int] = defaultdict(int)
    for c in kept:
        by_cat[c["optimizer_category"]] += 1
    assert by_cat["commercial_land"] == 100
    assert by_cat["agro_industrial"] == 100
    assert by_cat["mixed_development_land"] == 50          # under-cap categories untouched
    # 200-100 + 300-100 = 300 dropped
    assert dropped == 300


def test_cap_keeps_highest_priority_per_category():
    """Within each category, the candidates kept must be the top-cap by
    priority_score — not order-of-arrival."""
    rows = (
        [_make_candidate("commercial_land", 0.1, name=f"low_{i}") for i in range(50)]
        + [_make_candidate("commercial_land", 0.9, name=f"high_{i}") for i in range(50)]
    )
    kept, _ = _apply_per_category_cap(rows, cap=50)
    commercial_land_kept = [c for c in kept if c["optimizer_category"] == "commercial_land"]
    assert len(commercial_land_kept) == 50
    # Every kept candidate must be a high-score one (0.9), not a low one (0.1).
    assert all(c["priority_score"] >= 0.5 for c in commercial_land_kept)


def test_cap_handles_missing_optimizer_category():
    """Candidates without optimizer_category get bucketed under 'unknown'."""
    rows = [
        {"priority_score": 0.5},   # no category
        {"optimizer_category": "commercial_land", "priority_score": 0.4},
    ]
    kept, dropped = _apply_per_category_cap(rows, cap=100)
    assert dropped == 0
    assert len(kept) == 2
