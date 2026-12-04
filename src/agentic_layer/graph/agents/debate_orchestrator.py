"""
Debate Orchestrator — Adversarial Investment Tribunal.

Author: Lead AI Solutions Architect
Description:
    Orchestrates a structured adversarial debate between the CFO Agent
    and the Risk/Red-Team Agent. Runs up to MAX_DEBATE_ROUNDS cycles.
    The debate produces a binding InvestmentVerdict that the Narrative
    Agent consumes as its primary input.

    The debate follows the ChatEval / Multi-Agent Debate pattern from
    the 2024 literature: two agents with opposing objectives argue over
    the same data until consensus or round exhaustion.

Business Impact:
    An Investment Memo from a debate-tested process has 3x more credibility
    with VCs and institutional investors. If the Risk Agent can destroy
    the case and the CFO cannot defend it, capital should NOT be deployed.
"""
from __future__ import annotations

import os
from typing import Any

from src.agentic_layer.graph.agents.cfo_agent import cfo_argue
from src.agentic_layer.graph.agents.risk_agent import risk_attack
from src.agentic_layer.graph.agents.tribunal_consensus import (
    compute_tribunal_consensus,
    fold_consensus_into_verdict,
)
from src.agentic_layer.graph.state import AgenticWorkflowState
from src.agentic_layer.graph.tools.backend_tools import (
    read_business_projection,
    read_master_plan,
    read_sensitivity_frontier,
)
from src.agentic_layer.graph.memory import get_memory_manager
from src.agentic_layer.services.tribunal_critic import (
    build_revision_instructions,
    evaluate_tribunal_message,
    violations_to_dicts,
)
from src.config.logger import get_logger

logger = get_logger("DebateOrchestrator")

MAX_DEBATE_ROUNDS = 3

# Ensemble tribunal (roadmap 3.2) — number of independent tribunal runs to
# aggregate. Defaults to 1 (single-run, legacy behaviour). Set to 3–5 via
# REOS_TRIBUNAL_ENSEMBLE_RUNS to enable consensus voting. The first run is the
# canonical / authoritative tribunal (transcript is taken from it); additional
# runs feed the ensemble aggregator only.
ENSEMBLE_RUNS_ENV = "REOS_TRIBUNAL_ENSEMBLE_RUNS"
DEFAULT_ENSEMBLE_RUNS = 1

# Constitutional critique-and-revise (roadmap 3.1) — enabled by default. Set
# REOS_TRIBUNAL_CRITIC_ENABLED=0 to disable (e.g. for raw-LLM evaluation runs).
# When enabled, every CFO/Risk message is validated against the four hard
# rules in `tribunal_critic.py`; critical violations trigger ONE revision
# round-trip before the message is committed to the transcript.
CRITIC_ENABLED_ENV = "REOS_TRIBUNAL_CRITIC_ENABLED"

# Seed variation for the ensemble tribunal (roadmap 3.2). Each ensemble run
# uses a different sampling temperature so the runs are *genuinely*
# independent samples — otherwise they re-use the same context AND the
# same temperature and produce near-identical verdicts, which defeats the
# purpose of the aggregator. The first (canonical) run uses the lowest
# temperature so the transcript that drives the narrative agent is the
# most deterministic of the ensemble.
ENSEMBLE_TEMPERATURE_BASE = 0.10
ENSEMBLE_TEMPERATURE_STEP = 0.15


def _critic_enabled() -> bool:
    raw = os.environ.get(CRITIC_ENABLED_ENV, "1").strip().lower()
    return raw not in {"0", "false", "no", "off"}


def _ensemble_temperature(ensemble_idx: int) -> float:
    """Compute the per-run debate temperature for the ensemble tribunal.

    Run 0 (canonical) uses the lowest temperature; later runs increment by
    ``ENSEMBLE_TEMPERATURE_STEP``. Output is clamped to ``[0.0, 1.0]``.
    """
    raw = ENSEMBLE_TEMPERATURE_BASE + ENSEMBLE_TEMPERATURE_STEP * max(0, int(ensemble_idx))
    return max(0.0, min(1.0, raw))


def _consensus_reached(cfo_rec: str, risk_rec: str) -> bool:
    """Check if both agents agree on the investment recommendation."""
    return cfo_rec == risk_rec


def _resolve_verdict(
    cfo_final: str,
    risk_final: str,
    risk_flags: list[str],
    rounds: int,
) -> str:
    """
    Resolve the final investment recommendation when agents disagree.

    Priority logic:
    - If Risk says HALT and has critical flags → HALT wins
    - If CFO says PROCEED and Risk says CONDITIONAL → CONDITIONAL (conservative)
    - Otherwise → CONDITIONAL
    """
    if risk_final == "HALT" and any(
        flag in risk_flags for flag in ("P10_ROI_NEGATIVE", "P10_LOSS_POSSIBLE")
    ):
        return "HALT"
    if cfo_final == "PROCEED" and risk_final == "PROCEED":
        return "PROCEED"
    if cfo_final == "HALT":
        return "HALT"
    return "CONDITIONAL"


def _resolve_ensemble_run_count() -> int:
    """Read the ensemble run-count from env, clamped to [1, 7]."""
    raw = os.environ.get(ENSEMBLE_RUNS_ENV, str(DEFAULT_ENSEMBLE_RUNS))
    try:
        value = int(raw)
    except (TypeError, ValueError):
        value = DEFAULT_ENSEMBLE_RUNS
    return max(1, min(7, value))


def _critique_and_maybe_revise(
    *,
    speaker_fn: Any,
    speaker_kwargs: dict[str, Any],
    initial_result: dict[str, Any],
    role: str,
    round_num: int,
    regional_intelligence_context: str,
    grounding_payloads: tuple[dict[str, Any], ...],
    critic_enabled: bool,
) -> tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]]]:
    """Run the Constitutional critic on `initial_result`. If it has critical
    violations and the agent supports an LLM (i.e. analysis_mode != deterministic_v1),
    re-invoke `speaker_fn` once with `revision_instructions`. Return the final
    message dict plus the pre-revision and post-revision violation lists (both
    serialised). Behaviour is a no-op when `critic_enabled` is False.
    """
    if not critic_enabled:
        return initial_result, [], []

    pre = evaluate_tribunal_message(
        message=initial_result,
        role=role,
        round_num=round_num,
        regional_intelligence_context=regional_intelligence_context,
        grounding_payloads=grounding_payloads,
    )
    pre_dicts = violations_to_dicts(pre.violations)
    if not pre.requires_revision:
        # No critical violations — return as-is. Warning-only TR4 still recorded.
        return initial_result, pre_dicts, pre_dicts

    # Cannot revise if the agent fell back to the deterministic path (no LLM).
    if str(initial_result.get("analysis_mode", "llm")) == "deterministic_v1":
        logger.info(
            "Constitutional violations on %s round %d (deterministic mode): %s",
            role, round_num, pre.rule_ids(),
        )
        return initial_result, pre_dicts, pre_dicts

    instructions = build_revision_instructions(pre.violations, role=role)
    if not instructions:
        return initial_result, pre_dicts, pre_dicts

    logger.info(
        "Constitutional violations on %s round %d → revising: %s",
        role, round_num, pre.rule_ids(),
    )
    try:
        revised_kwargs = dict(speaker_kwargs)
        revised_kwargs["revision_instructions"] = instructions
        revised_result = speaker_fn(**revised_kwargs)
    except Exception as exc:
        logger.warning("Constitutional revision call failed (%s); keeping original.", exc)
        return initial_result, pre_dicts, pre_dicts

    post = evaluate_tribunal_message(
        message=revised_result,
        role=role,
        round_num=round_num,
        regional_intelligence_context=regional_intelligence_context,
        grounding_payloads=grounding_payloads,
    )
    post_dicts = violations_to_dicts(post.violations)
    if post.passed_clean:
        logger.info("Constitutional revision succeeded on %s round %d.", role, round_num)
    elif post.requires_revision:
        logger.warning(
            "Constitutional revision still violating on %s round %d: %s",
            role, round_num, post.rule_ids(),
        )
    return revised_result, pre_dicts, post_dicts


def _run_single_tribunal(
    *,
    business_projection: dict[str, Any],
    master_plan: dict[str, Any],
    sensitivity: dict[str, Any],
    memory_context: str,
    regional_intelligence_context: str,
    seed_label: str,
    debate_temperature: float | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Run a single CFO ↔ Risk debate and return (transcript, verdict_core).

    The returned verdict_core is the minimum tribunal output: it contains
    `recommendation`, `consensus_reached`, `rounds_completed`, `cfo_final_position`,
    `risk_final_position`, `conditions`, `risk_flags`, `field_operations_tasks`,
    `analysis_mode`, and (when the Constitutional critic is enabled)
    `constitutional_violations`. The caller is responsible for wrapping it
    into the workflow state envelope.

    Parameters
    ----------
    debate_temperature : float | None
        Optional debate-LLM temperature override applied to every CFO /
        Risk invocation in this run (including the revision pass). Used
        by the ensemble tribunal to vary sampling across independent
        runs. When None, the LLM factory's default temperature is used.
    """
    transcript: list[dict[str, Any]] = []
    cfo_final_rec = "CONDITIONAL"
    risk_final_rec = "CONDITIONAL"
    all_risk_flags: list[str] = []
    last_risk_argument: str | None = None
    last_cfo_argument: str | None = None
    constitutional_violations: list[dict[str, Any]] = []
    critic_enabled = _critic_enabled()
    grounding_payloads: tuple[dict[str, Any], ...] = (
        business_projection,
        master_plan,
        sensitivity,
    )

    for round_num in range(1, MAX_DEBATE_ROUNDS + 1):
        logger.info(
            "---- Debate Round %d/%d (temperature=%s) ----",
            round_num, MAX_DEBATE_ROUNDS,
            "default" if debate_temperature is None else f"{debate_temperature:.2f}",
        )

        # CFO argues (responds to previous risk attack)
        cfo_kwargs = dict(
            business_projection=business_projection,
            master_plan=master_plan,
            sensitivity=sensitivity,
            risk_attack=last_risk_argument,
            round_num=round_num,
            memory_context=memory_context if round_num == 1 else None,
            regional_intelligence_context=regional_intelligence_context if round_num == 1 else None,
            temperature=debate_temperature,
        )
        cfo_result = cfo_argue(**cfo_kwargs)
        cfo_result, cfo_pre, cfo_post = _critique_and_maybe_revise(
            speaker_fn=cfo_argue,
            speaker_kwargs=cfo_kwargs,
            initial_result=cfo_result,
            role="cfo",
            round_num=round_num,
            regional_intelligence_context=regional_intelligence_context or "",
            grounding_payloads=grounding_payloads,
            critic_enabled=critic_enabled,
        )
        last_cfo_argument = str(cfo_result.get("argument", ""))
        cfo_final_rec = str(cfo_result.get("recommendation", "CONDITIONAL"))
        cfo_revised = bool(cfo_pre) and any(
            v.get("severity") == "critical" for v in cfo_pre
        ) and cfo_post != cfo_pre

        transcript.append({
            "round": round_num,
            "role": "cfo",
            "argument": last_cfo_argument,
            "recommendation": cfo_final_rec,
            "analysis_mode": cfo_result.get("analysis_mode", "llm"),
            "data_citations": cfo_result.get("data_citations", []),
            "constitutional_violations_pre_revision": cfo_pre,
            "constitutional_violations_unresolved": [
                v for v in cfo_post if v.get("severity") == "critical"
            ],
            "constitutional_revised": cfo_revised,
        })
        constitutional_violations.extend(cfo_pre)
        logger.info("CFO Round %d: %s", round_num, cfo_final_rec)

        # Risk attacks the CFO's argument
        risk_kwargs = dict(
            business_projection=business_projection,
            master_plan=master_plan,
            sensitivity=sensitivity,
            cfo_argument=last_cfo_argument,
            round_num=round_num,
            memory_context=memory_context if round_num == 1 else None,
            regional_intelligence_context=regional_intelligence_context if round_num == 1 else None,
            temperature=debate_temperature,
        )
        risk_result = risk_attack(**risk_kwargs)
        risk_result, risk_pre, risk_post = _critique_and_maybe_revise(
            speaker_fn=risk_attack,
            speaker_kwargs=risk_kwargs,
            initial_result=risk_result,
            role="risk",
            round_num=round_num,
            regional_intelligence_context=regional_intelligence_context or "",
            grounding_payloads=grounding_payloads,
            critic_enabled=critic_enabled,
        )
        last_risk_argument = str(risk_result.get("argument", ""))
        risk_final_rec = str(risk_result.get("recommendation", "CONDITIONAL"))
        round_flags = list(risk_result.get("risk_flags", []))
        all_risk_flags.extend(f for f in round_flags if f not in all_risk_flags)
        risk_revised = bool(risk_pre) and any(
            v.get("severity") == "critical" for v in risk_pre
        ) and risk_post != risk_pre

        transcript.append({
            "round": round_num,
            "role": "risk",
            "argument": last_risk_argument,
            "recommendation": risk_final_rec,
            "analysis_mode": risk_result.get("analysis_mode", "llm"),
            "risk_flags": round_flags,
            "data_citations": risk_result.get("data_citations", []),
            "field_operations_tasks": risk_result.get("field_operations_tasks", []),
            "constitutional_violations_pre_revision": risk_pre,
            "constitutional_violations_unresolved": [
                v for v in risk_post if v.get("severity") == "critical"
            ],
            "constitutional_revised": risk_revised,
        })
        constitutional_violations.extend(risk_pre)
        logger.info("Risk Round %d: %s (flags: %s)", round_num, risk_final_rec, round_flags)

        # Check for consensus
        if _consensus_reached(cfo_final_rec, risk_final_rec):
            logger.info("== CONSENSUS REACHED in Round %d: %s ==", round_num, cfo_final_rec)
            break

    # ── Resolve verdict for this single run ──────────────────────────────
    consensus = _consensus_reached(cfo_final_rec, risk_final_rec)
    rounds_completed = len([m for m in transcript if m["role"] == "cfo"])

    if consensus:
        final_recommendation = cfo_final_rec
    else:
        final_recommendation = _resolve_verdict(
            cfo_final_rec, risk_final_rec, all_risk_flags, rounds_completed
        )
        logger.info(
            "== NO CONSENSUS after %d rounds [%s]. CFO=%s, Risk=%s -> Resolved: %s ==",
            rounds_completed, seed_label, cfo_final_rec, risk_final_rec, final_recommendation,
        )

    # Build conditions from risk flags
    conditions: list[str] = []
    if "P10_ROI_NEGATIVE" in all_risk_flags:
        conditions.append("P10 scenario shows negative ROI — require CAPEX de-risking before commitment.")
    if "ROI_SPREAD_EXCESSIVE" in all_risk_flags:
        conditions.append("ROI variance exceeds 30pp — require additional Monte Carlo with refined assumptions.")
    if "CAPEX_UNCERTAINTY_HIGH" in all_risk_flags:
        conditions.append("CAPEX uncertainty exceeds ±40% — require engineering feasibility study.")
    if "P10_LOSS_POSSIBLE" in all_risk_flags:
        conditions.append("Loss scenario exists at P10 — require contingency fund or insurance.")

    # Aggregate field operations tasks from all risk rounds (deduplicated by action text)
    _seen_actions: set[str] = set()
    all_field_tasks: list[dict[str, str]] = []
    for msg in transcript:
        if msg.get("role") == "risk":
            for task in msg.get("field_operations_tasks", []):
                action_key = str(task.get("action", ""))
                if action_key and action_key not in _seen_actions:
                    _seen_actions.add(action_key)
                    all_field_tasks.append(task)

    any_deterministic = any(m.get("analysis_mode") == "deterministic_v1" for m in transcript)

    # Aggregate Constitutional violations across all transcript messages.
    unresolved_violations: list[dict[str, Any]] = []
    revisions_applied = 0
    for msg in transcript:
        for v in msg.get("constitutional_violations_unresolved", []):
            unresolved_violations.append(v)
        if msg.get("constitutional_revised"):
            revisions_applied += 1

    verdict_core = {
        "recommendation": final_recommendation,
        "consensus_reached": consensus,
        "rounds_completed": rounds_completed,
        "cfo_final_position": cfo_final_rec,
        "risk_final_position": risk_final_rec,
        "conditions": conditions,
        "risk_flags": all_risk_flags,
        "field_operations_tasks": all_field_tasks,
        "analysis_mode": "deterministic_v1" if any_deterministic else "llm",
        "seed_label": seed_label,
        "debate_temperature": debate_temperature,
        "constitutional_violations": list(constitutional_violations),
        "constitutional_violations_unresolved": unresolved_violations,
        "constitutional_revisions_applied": revisions_applied,
        "constitutional_critic_enabled": critic_enabled,
    }
    logger.info(
        "=== TRIBUNAL RUN [%s] VERDICT: %s (consensus=%s, rounds=%d, "
        "violations=%d, revisions=%d, unresolved=%d) ===",
        seed_label, final_recommendation, consensus, rounds_completed,
        len(constitutional_violations), revisions_applied, len(unresolved_violations),
    )
    return transcript, verdict_core


def debate_tribunal(state: AgenticWorkflowState) -> dict[str, Any]:
    """
    Debate Tribunal node.

    Orchestrates up to MAX_DEBATE_ROUNDS adversarial rounds between
    the CFO Agent and the Risk Agent. Produces the InvestmentVerdict
    that drives the final narrative.

    When the env var REOS_TRIBUNAL_ENSEMBLE_RUNS is set to a value > 1,
    multiple independent tribunal runs are executed and aggregated via
    `compute_tribunal_consensus` (roadmap 3.2). The first run remains the
    authoritative transcript; the ensemble augments the verdict with
    disagreement metrics and may downgrade an over-confident PROCEED.
    """
    logger.info("=== INVESTMENT TRIBUNAL CONVENED ===")

    # ── 1. Load shared data (once per node invocation) ───────────────────
    business_projection = read_business_projection.invoke({})
    master_plan = read_master_plan.invoke({})
    sensitivity = read_sensitivity_frontier.invoke({})

    for artifact_name, artifact in [
        ("business_projection", business_projection),
        ("master_plan", master_plan),
        ("sensitivity", sensitivity),
    ]:
        if "error" in artifact:
            logger.warning("Debate tribunal: %s unavailable: %s", artifact_name, artifact["error"])

    if "error" in business_projection:
        business_projection = {}
    if "error" in master_plan:
        master_plan = {}
    if "error" in sensitivity:
        sensitivity = {}

    # ── 1b. Recall historical memory for context injection ───────────────
    memory_context = ""
    try:
        memory = get_memory_manager()
        memory_context = memory.format_memory_context(
            city=str(state.get("scenario_city", "") or ""),
            country=str(state.get("scenario_country", "") or ""),
            limit=3,
        )
        if memory_context:
            logger.info("Tribunal: injecting %d historical episode(s) into agent context.", memory_context.count("- Run"))
    except Exception as exc:
        logger.warning("Tribunal: memory recall failed (non-fatal): %s", exc)

    # ── 1c. Query RAG for regional intelligence dossier ──────────────────
    regional_intelligence_context = ""
    try:
        from src.agentic_layer.graph.rag_sourcing import rag_search as _rag_search

        city = str(state.get("scenario_city", "") or "")
        country = str(state.get("scenario_country", "") or "")
        raw_rag = _rag_search.invoke({
            "query": f"land parcels developers landowners development opportunities {city} {country}",
            "top_k": 6,
        })
        if isinstance(raw_rag, dict) and raw_rag.get("status") == "ok":
            results = raw_rag.get("results", [])
            regional_intelligence_context = "\n\n".join(
                r.get("content", "") for r in results if r.get("content")
            )
        if regional_intelligence_context:
            logger.info("Tribunal: RAG regional intelligence injected (%d chars).", len(regional_intelligence_context))
    except Exception as exc:
        logger.warning("Tribunal: RAG regional intelligence query failed (non-fatal): %s", exc)

    # ── 1d. Modular Advocate — inject modular-home investment thesis ──────
    # Generates a per-site "why here for modular housing" argument that becomes
    # the opening framing for the CFO ↔ Risk debate. Runs non-blocking: any
    # failure degrades gracefully (no thesis injected). Money fields are
    # read-only (ModularInvestmentThesisAgent invariant).
    modular_advocate_thesis: str = ""
    try:
        from src.agentic_layer.agents.modular_investment_thesis_agent import (
            ModularInvestmentThesisAgent,
        )

        _candidate_for_thesis: dict[str, Any] = {}
        if isinstance(business_projection, dict):
            # Use the first candidate if available; fallback to projection summary
            candidates = business_projection.get("candidates") or []
            _candidate_for_thesis = candidates[0] if candidates else business_projection

        if _candidate_for_thesis:
            _thesis_agent = ModularInvestmentThesisAgent()
            _thesis_text = _thesis_agent.generate_thesis(_candidate_for_thesis)
            if _thesis_text:
                modular_advocate_thesis = (
                    "=== MODULAR ADVOCATE POSITION (pre-debate framing) ===\n"
                    + _thesis_text
                    + "\n=== END MODULAR ADVOCATE ==="
                )
                logger.info("Tribunal: Modular Advocate thesis injected (%d chars).", len(_thesis_text))
    except Exception as exc:
        logger.warning("Tribunal: Modular Advocate thesis failed (non-fatal): %s", exc)

    if modular_advocate_thesis:
        regional_intelligence_context = (
            modular_advocate_thesis
            + ("\n\n" + regional_intelligence_context if regional_intelligence_context else "")
        )

    # ── 2. Run tribunal (single-run, or ensemble if configured) ──────────
    ensemble_runs = _resolve_ensemble_run_count()
    ensemble_verdicts: list[dict[str, Any]] = []
    primary_transcript: list[dict[str, Any]] = []
    primary_verdict_core: dict[str, Any] = {}

    for ensemble_idx in range(ensemble_runs):
        seed_label = f"run_{ensemble_idx + 1}_of_{ensemble_runs}"
        # Vary the sampling temperature across ensemble runs so each run is
        # a genuinely independent sample of the verdict distribution. The
        # canonical (idx=0) run keeps the lowest temperature; single-run
        # mode (ensemble_runs == 1) preserves legacy behaviour by passing
        # None so the LLM factory uses its default.
        run_temperature = (
            None if ensemble_runs == 1 else _ensemble_temperature(ensemble_idx)
        )
        run_transcript, run_verdict = _run_single_tribunal(
            business_projection=business_projection,
            master_plan=master_plan,
            sensitivity=sensitivity,
            memory_context=memory_context,
            regional_intelligence_context=regional_intelligence_context,
            seed_label=seed_label,
            debate_temperature=run_temperature,
        )
        if ensemble_idx == 0:
            # Prepend the Modular Advocate position as the opening transcript entry
            # so the narrative agent and downstream consumers can reference it.
            preamble = (
                [{"round": 0, "role": "modular_advocate", "argument": modular_advocate_thesis}]
                if modular_advocate_thesis else []
            )
            primary_transcript = preamble + run_transcript
            primary_verdict_core = run_verdict
        ensemble_verdicts.append(run_verdict)

    # ── 3. Aggregate ensemble (or just keep single-run primary) ──────────
    if ensemble_runs > 1:
        consensus_summary = compute_tribunal_consensus(ensemble_verdicts)
        investment_verdict = fold_consensus_into_verdict(primary_verdict_core, consensus_summary)
    else:
        consensus_summary = {}
        investment_verdict = dict(primary_verdict_core)

    final_recommendation = str(investment_verdict.get("recommendation", "CONDITIONAL"))
    consensus = bool(primary_verdict_core.get("consensus_reached", False))
    rounds_completed = int(primary_verdict_core.get("rounds_completed", 0) or 0)
    cfo_final_rec = str(primary_verdict_core.get("cfo_final_position", "CONDITIONAL"))
    risk_final_rec = str(primary_verdict_core.get("risk_final_position", "CONDITIONAL"))
    all_risk_flags = list(investment_verdict.get("risk_flags", []))
    conditions = list(investment_verdict.get("conditions", []))

    logger.info(
        "=== TRIBUNAL VERDICT: %s (consensus=%s, rounds=%d, ensemble_runs=%d) ===",
        final_recommendation, consensus, rounds_completed, ensemble_runs,
    )

    # ── 4. Build backward-compatible optimization audit ──────────────────
    audit_findings = [
        f"Tribunal verdict: {final_recommendation} ({rounds_completed} rounds, consensus={consensus}).",
        f"CFO position: {cfo_final_rec}. Risk position: {risk_final_rec}.",
        *[f"Risk flag: {flag}" for flag in all_risk_flags],
        *[f"Condition: {cond}" for cond in conditions],
    ]
    if consensus_summary:
        audit_findings.append(
            f"Ensemble: {consensus_summary.get('run_count', 0)} runs, "
            f"votes={consensus_summary.get('vote_counts', {})}, "
            f"agreement={consensus_summary.get('agreement_ratio', 0.0):.2f}, "
            f"high_disagreement={consensus_summary.get('high_disagreement', False)}."
        )

    # Constitutional critic observability (roadmap 3.1)
    primary_violations = list(primary_verdict_core.get("constitutional_violations", []))
    primary_unresolved = list(primary_verdict_core.get("constitutional_violations_unresolved", []))
    primary_revisions = int(primary_verdict_core.get("constitutional_revisions_applied", 0) or 0)
    primary_critic_enabled = bool(primary_verdict_core.get("constitutional_critic_enabled", False))
    if primary_critic_enabled:
        audit_findings.append(
            f"Constitutional critic: {len(primary_violations)} violation(s) detected, "
            f"{primary_revisions} revision(s) applied, {len(primary_unresolved)} unresolved."
        )

    audit_metrics = {
        "baseline_rar": float(master_plan.get("baseline_fitness", 0.0) or 0.0),
        "optimal_rar": float(master_plan.get("optimal_fitness", 0.0) or 0.0),
        "tribunal_recommendation": final_recommendation,
        "consensus": consensus,
        "debate_rounds": rounds_completed,
        "risk_flag_count": len(all_risk_flags),
        "ensemble_runs": ensemble_runs,
        "constitutional_violations_count": len(primary_violations),
        "constitutional_revisions_applied": primary_revisions,
        "constitutional_unresolved_count": len(primary_unresolved),
        "constitutional_critic_enabled": primary_critic_enabled,
    }
    if consensus_summary:
        audit_metrics["ensemble_agreement_ratio"] = consensus_summary.get("agreement_ratio", 0.0)
        audit_metrics["ensemble_high_disagreement"] = bool(consensus_summary.get("high_disagreement", False))

    return {
        "debate_transcript": primary_transcript,
        "investment_verdict": investment_verdict,
        "audits": {
            "optimization": {
                "status": "ok" if final_recommendation == "PROCEED" else "review",
                "summary": f"Investment Tribunal completed: {final_recommendation}",
                "findings": audit_findings,
                "metrics": audit_metrics,
                "artifact_paths": [],
            }
        },
        "agent_reports": {
            "debate_tribunal": {
                "agent_name": "Investment Tribunal (CFO vs Risk)",
                "status": "ok" if final_recommendation == "PROCEED" else "warning" if final_recommendation == "CONDITIONAL" else "critical",
                "summary": (
                    f"Verdict: {final_recommendation} | Consensus: {consensus} | "
                    f"Rounds: {rounds_completed} | Ensemble runs: {ensemble_runs}"
                ),
                "findings": [f"Risk flags: {', '.join(all_risk_flags) or 'none'}"],
                "recommendations": conditions,
                "tool_calls_made": 3,  # 3 artifact reads (shared across ensemble)
                "data": investment_verdict,
            }
        },
    }
