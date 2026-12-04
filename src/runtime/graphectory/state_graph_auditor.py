"""Graphectory semantic auditor for LangGraph final states."""
from __future__ import annotations

from typing import Any

from src.config.settings import utc_now_iso
from src.runtime.graphectory.consensus_detector import detect_false_consensus
from src.runtime.graphectory.evidence_coverage import missing_required_sections
from src.runtime.graphectory.semantic_checks import score_evidence_coverage, score_financial_constraint_coverage


class GraphectoryAuditor:
    def audit(self, state: dict[str, Any], *, policy_decisions: list[dict[str, Any]] | None = None) -> dict[str, Any]:
        policy_decisions = list(policy_decisions or [])
        missing = missing_required_sections(state)
        consensus = detect_false_consensus(state)
        hard_policy_failures = [item for item in policy_decisions if item.get("decision") == "deny"]
        return {
            "generatedAt": utc_now_iso(),
            "scores": {
                "evidenceCoverage": score_evidence_coverage(state),
                "agentDisagreementHealth": 0.35 if consensus["falseConsensusRisk"] else 0.85,
                "financialConstraintCoverage": score_financial_constraint_coverage(state),
                "policyCompliance": 0.0 if hard_policy_failures else 1.0,
                "memoGrounding": 0.0 if "final_memo" in missing else 0.8,
            },
            "findings": {
                "missingSections": missing,
                "consensus": consensus,
                "hardPolicyFailures": hard_policy_failures,
            },
            "status": "blocked" if hard_policy_failures else "warning" if missing or consensus["falseConsensusRisk"] else "passed",
        }

