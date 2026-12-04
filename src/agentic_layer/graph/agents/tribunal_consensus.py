"""
Multi-Tribunal Consensus Voting (Roadmap 3.2).

Runs the adversarial Investment Tribunal multiple times with different
random seeds / temperature settings and aggregates the verdicts using
majority voting + ensemble-disagreement variance. High variance across
independent runs is itself a risk signal — it is surfaced as a
dedicated CONSENSUS_DISAGREEMENT_HIGH flag rather than collapsed into
the final recommendation.

References:
- Wan et al. 2024, "Knowledge Fusion of LLMs" (ensemble LLM reasoning).
- Du et al. 2023, "Improving Factuality and Reasoning in Language Models
  through Multiagent Debate".

Design notes:
- The function is deliberately a *pure aggregator* over a sequence of
  raw verdicts. It does not import or own the tribunal LLM stack so it
  is trivially testable in isolation. The caller (workflow integration)
  is responsible for re-running the tribunal with varied seeds.
- We never silently override a HALT — if any run produces HALT with
  P10_ROI_NEGATIVE, we keep that as the conservative outcome unless a
  strict super-majority disagrees. This matches the existing
  `_resolve_verdict` priority logic in `debate_orchestrator.py`.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from statistics import pstdev
from typing import Any, Sequence

from src.config.logger import get_logger

logger = get_logger("TribunalConsensus")


VALID_RECOMMENDATIONS = ("PROCEED", "CONDITIONAL", "HALT")

# When variance flag is raised:
#   ≥1 verdict divergence between modal and outlier verdicts when there
#   are ≥3 runs. Encoded as "more than 1 distinct recommendation observed
#   across ≥3 runs" — which is the roadmap definition.
HIGH_DISAGREEMENT_FLAG = "CONSENSUS_DISAGREEMENT_HIGH"


@dataclass(frozen=True)
class ConsensusInput:
    """Single tribunal run result feeding the ensemble."""

    recommendation: str
    consensus_reached: bool
    rounds_completed: int
    risk_flags: tuple[str, ...]
    seed_label: str = ""

    def normalized_recommendation(self) -> str:
        rec = str(self.recommendation or "").upper().strip()
        return rec if rec in VALID_RECOMMENDATIONS else "CONDITIONAL"


def _coerce_inputs(raw: Sequence[dict[str, Any]]) -> list[ConsensusInput]:
    coerced: list[ConsensusInput] = []
    for idx, item in enumerate(raw):
        flags = item.get("risk_flags") or []
        if not isinstance(flags, (list, tuple)):
            flags = []
        coerced.append(
            ConsensusInput(
                recommendation=str(item.get("recommendation", "CONDITIONAL")),
                consensus_reached=bool(item.get("consensus_reached", False)),
                rounds_completed=int(item.get("rounds_completed", 0) or 0),
                risk_flags=tuple(str(f) for f in flags),
                seed_label=str(item.get("seed_label", f"run_{idx}")),
            )
        )
    return coerced


def _weighted_majority(votes: list[ConsensusInput]) -> tuple[str, dict[str, float]]:
    """Compute weighted majority vote.

    Weighting policy:
      • Base weight = 1.0
      • +0.25 if the single-run tribunal already reached internal consensus
        (CFO + Risk agreed) — these runs carry more signal than coerced ones
      • Conservatism tie-break for HALT: ties resolve toward HALT when a HALT
        vote has any of {P10_ROI_NEGATIVE, P10_LOSS_POSSIBLE}.
    """
    weights: dict[str, float] = {rec: 0.0 for rec in VALID_RECOMMENDATIONS}
    halt_has_critical_flag = False
    for vote in votes:
        rec = vote.normalized_recommendation()
        weight = 1.0 + (0.25 if vote.consensus_reached else 0.0)
        weights[rec] = weights.get(rec, 0.0) + weight
        if rec == "HALT" and any(
            flag in vote.risk_flags
            for flag in ("P10_ROI_NEGATIVE", "P10_LOSS_POSSIBLE")
        ):
            halt_has_critical_flag = True

    top_weight = max(weights.values()) if weights else 0.0
    tied = [rec for rec, w in weights.items() if w == top_weight]

    if len(tied) == 1:
        winner = tied[0]
    elif "HALT" in tied and halt_has_critical_flag:
        winner = "HALT"
    elif "CONDITIONAL" in tied:
        winner = "CONDITIONAL"
    elif "HALT" in tied:
        winner = "HALT"
    else:
        winner = tied[0]
    return winner, weights


def _aggregate_risk_flags(votes: list[ConsensusInput]) -> dict[str, int]:
    """Count how often each risk flag appeared across runs."""
    counter: Counter[str] = Counter()
    for vote in votes:
        for flag in vote.risk_flags:
            counter[flag] += 1
    return dict(counter)


def compute_tribunal_consensus(
    runs: Sequence[dict[str, Any]],
) -> dict[str, Any]:
    """Aggregate a set of independent tribunal verdicts.

    Parameters
    ----------
    runs : Sequence[dict]
        Each element must look like an `investment_verdict` dict produced
        by `debate_tribunal()`. Minimum required keys:
          - recommendation       : "PROCEED" | "CONDITIONAL" | "HALT"
          - consensus_reached    : bool
          - rounds_completed     : int
          - risk_flags           : list[str]
        Optional:
          - seed_label : str — human-readable label for the run

    Returns
    -------
    dict
        Ensemble summary including the consensus recommendation, vote
        distribution, dispersion metrics, and the high-disagreement flag
        when applicable.
    """
    if not runs:
        return {
            "ensemble_recommendation": "CONDITIONAL",
            "run_count": 0,
            "vote_counts": {},
            "weighted_votes": {},
            "agreement_ratio": 0.0,
            "ensemble_consensus_reached": False,
            "high_disagreement": False,
            "consensus_flags": [],
            "aggregated_risk_flags": {},
            "per_run_recommendations": [],
            "rounds_completed_mean": 0.0,
            "rounds_completed_stddev": 0.0,
        }

    votes = _coerce_inputs(runs)
    vote_counter = Counter(v.normalized_recommendation() for v in votes)
    winner, weighted = _weighted_majority(votes)
    n_runs = len(votes)
    modal_count = vote_counter[winner]
    agreement_ratio = modal_count / n_runs if n_runs else 0.0

    distinct = len(vote_counter)
    high_disagreement = n_runs >= 3 and distinct > 1
    ensemble_consensus_reached = distinct == 1

    consensus_flags: list[str] = []
    if high_disagreement:
        consensus_flags.append(HIGH_DISAGREEMENT_FLAG)

    rounds = [v.rounds_completed for v in votes]
    rounds_mean = sum(rounds) / n_runs if n_runs else 0.0
    rounds_std = pstdev(rounds) if n_runs > 1 else 0.0

    aggregated_flags = _aggregate_risk_flags(votes)

    summary = {
        "ensemble_recommendation": winner,
        "run_count": n_runs,
        "vote_counts": dict(vote_counter),
        "weighted_votes": {k: round(v, 4) for k, v in weighted.items()},
        "agreement_ratio": round(agreement_ratio, 4),
        "ensemble_consensus_reached": ensemble_consensus_reached,
        "high_disagreement": high_disagreement,
        "consensus_flags": consensus_flags,
        "aggregated_risk_flags": aggregated_flags,
        "per_run_recommendations": [
            {"label": v.seed_label, "recommendation": v.normalized_recommendation()}
            for v in votes
        ],
        "rounds_completed_mean": round(rounds_mean, 2),
        "rounds_completed_stddev": round(rounds_std, 2),
    }

    logger.info(
        "Tribunal ensemble: winner=%s votes=%s agreement=%.2f disagreement_flag=%s",
        winner, dict(vote_counter), agreement_ratio, high_disagreement,
    )
    return summary


def fold_consensus_into_verdict(
    base_verdict: dict[str, Any],
    consensus_summary: dict[str, Any],
) -> dict[str, Any]:
    """Merge consensus aggregation into the primary verdict envelope.

    The primary tribunal run remains the authoritative verdict surface
    (the narrative agent consumes it). We *augment* it with:
      - ensemble_recommendation
      - ensemble metadata
      - any CONSENSUS_DISAGREEMENT_HIGH flag

    When the ensemble materially overrides the single-run verdict (e.g.
    base says PROCEED but the majority says HALT), we conservatively
    downgrade the recommendation to the ensemble value. We never upgrade
    a HALT to PROCEED based on ensemble — single-run HALT with critical
    flags is sticky.
    """
    if not consensus_summary or consensus_summary.get("run_count", 0) <= 1:
        return dict(base_verdict)

    folded = dict(base_verdict)
    base_rec = str(folded.get("recommendation", "CONDITIONAL")).upper()
    ensemble_rec = str(consensus_summary.get("ensemble_recommendation", base_rec)).upper()

    new_flags = list(folded.get("risk_flags", []))
    for flag in consensus_summary.get("consensus_flags", []):
        if flag not in new_flags:
            new_flags.append(flag)
    folded["risk_flags"] = new_flags

    # Sticky-HALT rule: a HALT verdict with a critical flag is never overridden.
    base_has_critical_halt = base_rec == "HALT" and any(
        f in folded.get("risk_flags", []) for f in ("P10_ROI_NEGATIVE", "P10_LOSS_POSSIBLE")
    )

    if base_has_critical_halt:
        final_rec = "HALT"
    elif ensemble_rec != base_rec:
        # If ensemble is more conservative (HALT > CONDITIONAL > PROCEED), adopt it.
        severity = {"PROCEED": 0, "CONDITIONAL": 1, "HALT": 2}
        final_rec = ensemble_rec if severity.get(ensemble_rec, 1) > severity.get(base_rec, 1) else base_rec
    else:
        final_rec = base_rec

    folded["recommendation"] = final_rec
    folded["ensemble_recommendation"] = ensemble_rec
    folded["ensemble_summary"] = consensus_summary
    folded["ensemble_agreement_ratio"] = consensus_summary.get("agreement_ratio", 0.0)
    folded["ensemble_high_disagreement"] = bool(consensus_summary.get("high_disagreement", False))
    return folded
