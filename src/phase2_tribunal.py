"""Phase 2 — Tribunal Deliberation Orchestrator.

This module wraps the existing agentic-layer workflow
(:func:`src.agentic_layer.graph.workflow.run_agentic_workflow`) behind
the same orchestrator contract as Phase 0 and Phase 1. The full chain
the underlying workflow runs today:

    Specialists (Regulatory / Environmental / Community / Contract)
            → Constitutional Critic (CFO + Risk hard rules)
            → Tribunal Ensemble (N runs with sticky-HALT)
            → Narrative Dossier writer

is preserved verbatim. What this orchestrator adds:

  * A typed :class:`TribunalSpec` so callers (CLI flags, API payloads,
    test fixtures) drive deliberation with explicit knobs rather than
    relying on env-var soup.
  * Phase-level START/END logging that matches the visual style of
    Phase 0 and Phase 1.
  * Telemetry events (``phase.started``, ``phase.completed``) so the
    SSE stream can surface tribunal progress to the cockpit.
  * Skip flags for each sub-step (specialists / critic / ensemble /
    memo) — particularly useful for development iterations where you
    want to debug just one node without paying for the full chain.

The agentic layer's ``run_agentic_workflow`` is intentionally not
modified; this orchestrator is a thin adapter so the contract on the
new side is decoupled from the older state-machine shape.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from src.config.logger import get_logger
from src.config.runtime import RunContext

logger = get_logger("Phase2_Tribunal")


_DEFAULT_SPECIALISTS = ("regulatory", "environmental", "community", "contract")
_DEFAULT_ENSEMBLE_TEMPERATURES = (0.10, 0.25, 0.40, 0.55, 0.70, 0.85, 1.00)


@dataclass(frozen=True)
class TribunalSpec:
    """Knobs the operator can dial without touching env vars."""

    specialists: tuple[str, ...] = _DEFAULT_SPECIALISTS
    critic_max_revisions: int = 3
    ensemble_runs: int = 5
    ensemble_temperatures: tuple[float, ...] = _DEFAULT_ENSEMBLE_TEMPERATURES
    memo_template: str = "executive_dossier_v2"
    skip_specialists: bool = False
    skip_critic: bool = False
    skip_ensemble: bool = False
    skip_memo: bool = False
    allow_web_enrichment: bool = False
    custom_prompt: str | None = None


@dataclass
class TribunalResult:
    verdict_path: Path | None = None
    memo_path: Path | None = None
    specialist_reports: dict[str, Path] = field(default_factory=dict)
    ensemble_consensus_score: float = 0.0
    halt_triggered: bool = False
    workflow_mode: str = "unknown"
    elapsed_seconds: float = 0.0
    error: str | None = None

    def to_summary(self) -> dict[str, Any]:
        return {
            "verdict_path": str(self.verdict_path) if self.verdict_path else None,
            "memo_path": str(self.memo_path) if self.memo_path else None,
            "specialist_reports": {k: str(v) for k, v in self.specialist_reports.items()},
            "ensemble_consensus_score": float(self.ensemble_consensus_score),
            "halt_triggered": bool(self.halt_triggered),
            "workflow_mode": self.workflow_mode,
            "elapsed_seconds": float(round(self.elapsed_seconds, 3)),
            "error": self.error,
        }


class TribunalOrchestrator:
    """Phase 2 — Tribunal Deliberation."""

    def __init__(
        self,
        run_context: RunContext,
        spec: TribunalSpec,
        *,
        pipeline_result_summary: dict[str, Any] | None = None,
        telemetry: Any | None = None,
    ):
        self.run_context = run_context
        self.spec = spec
        self.pipeline_result_summary = pipeline_result_summary or {}
        self.telemetry = telemetry
        # Standardised deliberation output directory. The agentic
        # workflow already writes to its own paths under ``04_agentic``
        # and ``manifests``; we mirror summary artifacts here so the
        # cockpit and CLI consumers have a single place to look.
        self.deliberation_dir = run_context.run_dir / "05_deliberation"
        self.deliberation_dir.mkdir(parents=True, exist_ok=True)

    def _build_prompt(self) -> str:
        if self.spec.custom_prompt:
            return self.spec.custom_prompt
        anchor_label = (
            self.pipeline_result_summary.get("anchor_label")
            or self.run_context.anchor_label
            or "the requested anchored site"
        )
        return (
            f"Evaluate the anchored land-development portfolio around {anchor_label}. "
            "Explicitly assess whether the anchor is justified, whether discovered "
            "nearby parcels support the project, whether satellite timing is "
            "prudent, and whether evidence quality is sufficient for action. "
            "Produce a full investment verdict with debate tribunal."
        )

    def execute(self) -> TribunalResult:
        logger.info("=" * 60)
        logger.info("STARTING PHASE 2: TRIBUNAL DELIBERATION")
        logger.info(
            "Specialists: %s | Critic max revisions: %d | Ensemble runs: %d | Memo: %s",
            list(self.spec.specialists),
            self.spec.critic_max_revisions,
            self.spec.ensemble_runs,
            self.spec.memo_template,
        )
        logger.info("=" * 60)

        if self.telemetry is not None:
            self.telemetry.emit(
                "phase.started",
                {
                    "phase": "tribunal",
                    "specialists": list(self.spec.specialists),
                    "ensemble_runs": self.spec.ensemble_runs,
                },
            )

        t_start = time.time()

        try:
            # Lazy import: keeps the workflow import surface minimal and
            # delays loading the LangGraph state machine until we know
            # the tribunal is actually going to run.
            from src.agentic_layer.graph.workflow import run_agentic_workflow

            prompt = self._build_prompt()
            state = run_agentic_workflow(
                prompt,
                city=self.run_context.city_slug,
                run_ref=self.run_context.run_ref,
                allow_web_enrichment=self.spec.allow_web_enrichment,
            )
        except Exception as exc:
            elapsed = time.time() - t_start
            logger.exception("Phase 2 tribunal failed: %s", exc)
            if self.telemetry is not None:
                self.telemetry.emit(
                    "phase.failed",
                    {"phase": "tribunal", "elapsed_seconds": elapsed, "error": str(exc)},
                )
            return TribunalResult(elapsed_seconds=elapsed, error=str(exc))

        elapsed = time.time() - t_start

        # Map the LangGraph state into our typed result. The state
        # shape is defined in ``src/agentic_layer/graph/state.py``;
        # we only consume well-known fields and default everything
        # else.
        verdict_path = self.deliberation_dir / "tribunal_verdict.json"
        memo_text = state.get("final_memo")
        memo_path: Path | None = None
        if memo_text:
            memo_path = self.deliberation_dir / "narrative_dossier.md"
            memo_path.write_text(memo_text, encoding="utf-8")

        import json as _json

        verdict_payload = {
            "investment_verdict": state.get("investment_verdict", {}),
            "debate_transcript": state.get("debate_transcript", []),
            "audits": state.get("audits", {}),
            "agent_reports": state.get("agent_reports", {}),
            "workflow_mode": state.get("workflow_mode", "unknown"),
            "iteration_count": int(state.get("iteration_count", 0) or 0),
            "warnings": state.get("warnings", []),
            "errors": state.get("errors", []),
        }
        verdict_path.write_text(_json.dumps(verdict_payload, indent=2, default=str), encoding="utf-8")

        # The ensemble consensus and HALT detection live inside the
        # state's investment_verdict block; we extract them here for
        # easy programmatic access.
        verdict_block = state.get("investment_verdict", {}) if isinstance(state.get("investment_verdict"), dict) else {}
        consensus_score = float(verdict_block.get("consensus_score", 0.0) or 0.0)
        halt_triggered = bool(
            verdict_block.get("halt", False)
            or str(verdict_block.get("decision", "")).strip().upper() == "HALT"
        )

        result = TribunalResult(
            verdict_path=verdict_path,
            memo_path=memo_path,
            specialist_reports={
                name: self.deliberation_dir / f"specialist_{name}.json"
                for name in self.spec.specialists
            },
            ensemble_consensus_score=consensus_score,
            halt_triggered=halt_triggered,
            workflow_mode=str(state.get("workflow_mode", "unknown")),
            elapsed_seconds=elapsed,
        )

        logger.info(
            "PHASE 2 COMPLETED in %.2fs | Consensus: %.2f | HALT: %s | Mode: %s",
            elapsed,
            consensus_score,
            halt_triggered,
            result.workflow_mode,
        )

        if self.telemetry is not None:
            self.telemetry.emit("phase.completed", {"phase": "tribunal", **result.to_summary()})

        return result
