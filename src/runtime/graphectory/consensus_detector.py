"""Consensus-quality checks for debate transcripts."""
from __future__ import annotations

from typing import Any


def detect_false_consensus(state: dict[str, Any]) -> dict[str, Any]:
    transcript = state.get("debate_transcript") or []
    verdict = state.get("investment_verdict") or {}
    consensus = bool(verdict.get("consensus_reached", False))
    has_objections = any("risk" in str(item).lower() or "objection" in str(item).lower() for item in transcript)
    return {
        "consensusReached": consensus,
        "hasRecordedObjections": has_objections,
        "falseConsensusRisk": bool(consensus and not has_objections and len(transcript) < 2),
    }

