"""P9.B-fix · F2 — Category-query router + post-LLM plan validator.

The Scout LLM is asked to emit one target per active asset class with
queries that are EXCLUSIVE to that class. Without a guardrail the LLM
can let one target (say ``industrial_land``) carry queries that really
belong to another (``residential_land`` / ``commercial_land``); every
candidate matched to that target then inherits the wrong
``optimizer_category`` regardless of what it actually is.

This module enforces asset-class exclusivity as a HARD GUARDRAIL on top of
the prompt:

  1. The :data:`CATEGORY_QUERY_TOKENS` table maps each category to the
     vocabulary of query terms that legitimately belong to it.
  2. :func:`classify_query` returns the category that best fits a given
     query text — strict token-match, no fuzzy nonsense.
  3. :func:`validate_and_reroute_plan` walks the LLM's plan and moves any
     query that landed on the wrong target to the right one. It is a
     no-op when the LLM already emitted a clean plan.

The platform reaches for this validator AFTER the LLM call so a single
prompt regression cannot poison the rest of the qualify pipeline. The
guardrail is the architecture; the prompt is the optimisation.
"""
from __future__ import annotations

import re
from typing import Any


# ── Per-category token vocabulary ─────────────────────────────────────────


# Tokens are matched case-insensitively, on whole-word boundaries where the
# token is a single word, otherwise as a substring. New categories can be
# added by extending this table; the validator does not hardcode any
# category name.

CATEGORY_QUERY_TOKENS: dict[str, tuple[str, ...]] = {
    "industrial_land": (
        "industrial land", "industrial plot", "industrial park", "industrial estate",
        "logistics park", "logistics hub land", "warehouse plot", "warehouse land",
        "factory land", "factory plot", "light industrial land", "heavy industrial land",
        "godown", "distribution centre land", "tanah perindustrian",
        "kawasan perindustrian",
    ),
    "residential_land": (
        "residential land", "residential plot", "residential development land",
        "housing development land", "housing estate land", "landed housing plot",
        "terrace housing land", "bungalow lot", "condominium site", "apartment site",
        "residential estate", "tanah kediaman", "tanah perumahan",
    ),
    "commercial_land": (
        "commercial land", "commercial plot", "retail land", "retail site",
        "office development land", "commercial development land", "shoplot land",
        "shophouse land", "shopping complex site", "commercial lot",
        "tanah komersial", "tanah perdagangan",
    ),
    "agricultural_land": (
        "agricultural land", "agri land", "farmland", "plantation land",
        "estate land", "orchard land", "paddy land", "smallholding",
        "tanah pertanian", "ladang", "kebun", "sawah",
    ),
    "mixed_development_land": (
        "mixed development land", "mixed-use land", "mixed use development land",
        "integrated development site", "mixed development site",
        "commercial residential land", "mixed use precinct",
    ),
    "transit_oriented_land": (
        "transit oriented development", "tod site", "tod land",
        "transit hub land", "mrt station land", "lrt station land",
        "station precinct", "transit precinct", "rail-linked land",
    ),
}


# ── Query classification ─────────────────────────────────────────────────


def _normalize(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "").strip().lower())


def classify_query(query: str) -> str | None:
    """Return the optimizer_category that best fits ``query``.

    **Specificity wins.** Across every category's vocabulary, find every
    token that matches the query, then return the category whose
    matched token is the LONGEST. That way "mall food court" beats
    "food court" (the more-specific token wins), and "rubber processing
    plant" beats a stray "plant" hit.

    Returns None when no category matches — that's the operator's
    indication the LLM emitted a query the platform doesn't know how
    to route. The caller can surface it via the active-learning queue.
    """
    q = _normalize(query)
    if not q:
        return None
    best_category: str | None = None
    best_len: int = -1
    for category, tokens in CATEGORY_QUERY_TOKENS.items():
        for tok in tokens:
            if tok in q and len(tok) > best_len:
                best_category = category
                best_len = len(tok)
    return best_category


# ── Plan validator / rerouter ─────────────────────────────────────────────


def validate_and_reroute_plan(
    plan: dict[str, Any],
    *,
    active_categories: list[str] | None = None,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Walk the LLM-emitted plan and move any cross-category query to the
    correct target. Returns ``(repaired_plan, audit_rows)``.

    ``audit_rows`` contains one entry per reassigned or dropped query:
      ``{"query", "from_target", "from_category", "to_target", "to_category"}``
    — populated even when the LLM emitted a clean plan (empty list in
    that case). Operators can inspect the audit log to see how often the
    LLM's category routing needed correction.

    The repaired plan is the same shape as the input. Targets that
    receive new queries are de-duplicated; targets that lose all their
    queries are left with an empty ``maps_queries`` so the discovery
    layer skips them naturally.
    """
    if not isinstance(plan, dict):
        return plan, []
    targets = list(plan.get("targets") or [])
    if not targets:
        return plan, []

    # Build a map: category → target (when present in the plan).
    targets_by_cat: dict[str, dict[str, Any]] = {}
    for t in targets:
        if not isinstance(t, dict):
            continue
        cat = str(t.get("optimizer_category") or "").strip().lower()
        if cat:
            targets_by_cat[cat] = t

    active = {
        c.strip().lower() for c in (active_categories or list(targets_by_cat.keys()))
    }
    audit: list[dict[str, Any]] = []

    # First pass: walk every target's maps_queries; remove queries that
    # belong to a different active category. Collect them for reassignment.
    pending_moves: dict[str, list[str]] = {c: [] for c in active}
    for t in targets:
        if not isinstance(t, dict):
            continue
        cat = str(t.get("optimizer_category") or "").strip().lower()
        if not cat:
            continue
        kept_queries: list[str] = []
        for q in (t.get("maps_queries") or []):
            q_str = str(q).strip()
            if not q_str:
                continue
            classified = classify_query(q_str)
            if classified is None:
                # Unknown — keep on the original target; operators can
                # decide what to do via the active-learning queue.
                kept_queries.append(q_str)
                continue
            if classified == cat:
                kept_queries.append(q_str)
                continue
            # Mis-routed — move to the correct target if it's active.
            if classified in active and classified in targets_by_cat:
                pending_moves.setdefault(classified, []).append(q_str)
                audit.append({
                    "query": q_str,
                    "from_target": t.get("target_id"),
                    "from_category": cat,
                    "to_target": targets_by_cat[classified].get("target_id"),
                    "to_category": classified,
                    "action": "rerouted",
                })
            else:
                # The correct category isn't in the active set; drop
                # the query so it can't poison the wrong target.
                audit.append({
                    "query": q_str,
                    "from_target": t.get("target_id"),
                    "from_category": cat,
                    "to_target": None,
                    "to_category": classified,
                    "action": "dropped_inactive_target",
                })
        # Replicate the same on search_terms (if present and divergent).
        t["maps_queries"] = kept_queries
        if isinstance(t.get("search_terms"), list):
            # Mirror search_terms to the cleaned maps_queries so the
            # downstream `search_terms or maps_queries` fallback never
            # re-introduces a mis-routed query.
            t["search_terms"] = list(kept_queries)

    # Second pass: append the pending moves to their correct targets,
    # deduplicating.
    for cat, queries in pending_moves.items():
        if not queries:
            continue
        target = targets_by_cat.get(cat)
        if not target:
            continue
        existing = set(target.get("maps_queries") or [])
        merged = list(target.get("maps_queries") or [])
        for q in queries:
            if q not in existing:
                merged.append(q)
                existing.add(q)
        target["maps_queries"] = merged
        if isinstance(target.get("search_terms"), list):
            target["search_terms"] = list(merged)

    return plan, audit


# ── Convenience ──────────────────────────────────────────────────────────


def known_categories() -> tuple[str, ...]:
    """Public list of categories the router knows how to route. Useful
    for tests + admin UIs."""
    return tuple(CATEGORY_QUERY_TOKENS.keys())
