"""Semantic audit scoring helpers."""
from __future__ import annotations

from typing import Any


def score_evidence_coverage(state: dict[str, Any]) -> float:
    artifacts = state.get("artifact_paths") or {}
    reports = state.get("agent_reports") or {}
    score = 0.25
    if artifacts:
        score += 0.35
    if reports:
        score += 0.25
    if state.get("investment_verdict"):
        score += 0.15
    return min(score, 1.0)


def score_financial_constraint_coverage(state: dict[str, Any]) -> float:
    transcript = state.get("debate_transcript") or []
    text = " ".join(str(item) for item in transcript).lower()
    hits = sum(1 for keyword in ("capex", "npv", "irr", "payback", "risk") if keyword in text)
    return min(1.0, hits / 5.0)

