"""W13 — Name-vs-asset-class sanity check (mislabel false-positive guard).

When a candidate's name strongly contradicts its predicted land asset
class (e.g. a bank or a condominium tower labelled as `industrial_land`),
the sanity checker flags it so the Constitutional Critic can downgrade
the confidence score and route the row to ``needs_review``.

Two-stage decision:
1. Static lexicon — per category, must-have / must-avoid name tokens.
2. (Optional) LLM secondary — when stage 1 flags a contradiction, a
   cheap Haiku call can confirm. Skipped by default to keep the check
   dependency-light; the LLM hook is left as a follow-on.

Public surface
==============
``NameCategorySanityChecker.check(name, predicted_category, evidence=None) -> SanityVerdict``
"""
from __future__ import annotations

from dataclasses import dataclass


# Per-asset-class lexicons (lowercased substring match).
# `must_avoid` — name tokens that strongly contradict the asset class.
# `must_have_any` — at least one of these should appear (informational).
# Non-land operators (banks, insurers, logistics firms) are never a land
# parcel, so those tokens sit in every class's `must_avoid`.
_NON_LAND_AVOID = ["bank", "insurance", "shipping", "freight", "logistics company"]

_LEXICON: dict[str, dict[str, list[str]]] = {
    "industrial_land": {
        "must_have_any": [
            "industrial", "logistics", "warehouse", "factory", "godown",
            "perindustrian", "industrial park", "industrial estate",
        ],
        "must_avoid": [*_NON_LAND_AVOID, "condominium", "apartment", "hospital", "school"],
    },
    "residential_land": {
        "must_have_any": [
            "residential", "housing", "kediaman", "perumahan", "terrace",
            "bungalow", "condominium", "apartment", "homes", "township",
        ],
        "must_avoid": [*_NON_LAND_AVOID, "factory", "refinery", "warehouse"],
    },
    "commercial_land": {
        "must_have_any": [
            "commercial", "retail", "office", "shoplot", "shophouse",
            "komersial", "mall", "plaza", "business park",
        ],
        "must_avoid": [*_NON_LAND_AVOID, "plantation", "farm", "refinery"],
    },
    "agricultural_land": {
        "must_have_any": [
            "agricultural", "farm", "plantation", "estate", "orchard",
            "paddy", "pertanian", "ladang", "kebun", "sawah",
        ],
        "must_avoid": [*_NON_LAND_AVOID, "condominium", "shopping mall", "office tower"],
    },
    "mixed_development_land": {
        "must_have_any": ["mixed", "integrated", "township", "mixed-use", "precinct"],
        "must_avoid": list(_NON_LAND_AVOID),
    },
    "transit_oriented_land": {
        "must_have_any": ["transit", "tod", "mrt", "lrt", "station", "rail"],
        "must_avoid": list(_NON_LAND_AVOID),
    },
}


@dataclass(frozen=True)
class SanityVerdict:
    passed: bool
    downgrade: float                 # 0.0–1.0; subtract from confidence_score
    suggested_category: str | None
    reason: str
    contradictory_tokens: tuple[str, ...] = ()


def _contains_any(haystack: str, needles: list[str]) -> list[str]:
    hits: list[str] = []
    for n in needles:
        if n and n in haystack:
            hits.append(n)
    return hits


def suggest_category(name_lower: str) -> str | None:
    """Best-effort category guess from name tokens alone."""
    for cat, lex in _LEXICON.items():
        for token in lex.get("must_have_any", []):
            if token and token in name_lower:
                return cat
    return None


class NameCategorySanityChecker:
    """Static-lexicon name-vs-category mismatch detector.

    Args:
        downgrade_amount: confidence to subtract on mismatch (default 0.30).
        require_must_have_any: when True (default False), absence of a
            must-have token also counts as a mismatch. Off by default so
            the checker only triggers on *explicit* contradictions.
    """

    def __init__(
        self,
        *,
        downgrade_amount: float = 0.30,
        require_must_have_any: bool = False,
    ):
        self.downgrade_amount = float(downgrade_amount)
        self.require_must_have_any = bool(require_must_have_any)

    def check(
        self,
        name: str | None,
        predicted_category: str | None,
        evidence: list[dict] | None = None,
    ) -> SanityVerdict:
        cat = (predicted_category or "").strip().lower()
        nm = (name or "").strip().lower()
        if not cat or not nm:
            return SanityVerdict(passed=True, downgrade=0.0, suggested_category=None, reason="empty_inputs")

        lex = _LEXICON.get(cat)
        if lex is None:
            return SanityVerdict(passed=True, downgrade=0.0, suggested_category=None, reason="unknown_category")

        contradictions = _contains_any(nm, lex.get("must_avoid", []))
        if contradictions:
            return SanityVerdict(
                passed=False,
                downgrade=self.downgrade_amount,
                suggested_category=suggest_category(nm),
                reason="name_category_mismatch",
                contradictory_tokens=tuple(contradictions),
            )

        if self.require_must_have_any:
            must_have = lex.get("must_have_any", [])
            if must_have and not _contains_any(nm, must_have):
                return SanityVerdict(
                    passed=False,
                    downgrade=self.downgrade_amount * 0.5,
                    suggested_category=suggest_category(nm),
                    reason="missing_expected_token",
                )

        return SanityVerdict(
            passed=True,
            downgrade=0.0,
            suggested_category=None,
            reason="ok",
        )
