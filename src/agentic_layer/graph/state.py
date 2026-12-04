"""
State contract for the V5 Cognitive Board workflow.

Author: Lead AI Solutions Architect
Description:
    Expanded state contract that supports dynamic supervisor routing,
    adversarial debate transcripts, tool execution results, specialist
    agent reports, and long-term memory context.

    Backwards-compatible: all new fields default to empty values so the
    V1 deterministic path still works without modification.
"""
from __future__ import annotations

from typing import Any

from typing_extensions import Annotated, TypedDict


# ── Merge Reducers ───────────────────────────────────────────────────────────

def merge_dicts(left: dict[str, Any] | None, right: dict[str, Any] | None) -> dict[str, Any]:
    merged: dict[str, Any] = dict(left or {})
    merged.update(dict(right or {}))
    return merged


def merge_string_lists(left: list[str] | None, right: list[str] | None) -> list[str]:
    merged: list[str] = []
    for value in list(left or []) + list(right or []):
        safe_value = str(value)
        if safe_value not in merged:
            merged.append(safe_value)
    return merged


def merge_message_lists(
    left: list[dict[str, Any]] | None,
    right: list[dict[str, Any]] | None,
) -> list[dict[str, Any]]:
    """Append-only merge for ordered message / transcript lists."""
    return list(left or []) + list(right or [])


# ── Sub-State Contracts ──────────────────────────────────────────────────────

class PipelineRequest(TypedDict, total=False):
    city: str | None
    storage_mode: str
    cache_policy: str
    run_id: str
    env_overrides: dict[str, str]
    cli_args: list[str]


class MissingDataFlags(TypedDict, total=False):
    blocking: bool
    needs_financial_enrichment: bool
    needs_asset_enrichment: bool
    missing_files: list[str]
    rag_corpus_gaps: list[str]


class WorkflowAudit(TypedDict, total=False):
    status: str
    summary: str
    findings: list[str]
    metrics: dict[str, Any]
    artifact_paths: list[str]


class DebateMessage(TypedDict, total=False):
    """Single message in the adversarial debate transcript."""
    round: int
    role: str          # "cfo" | "risk"
    argument: str
    data_citations: list[str]
    recommendation: str  # "PROCEED" | "HALT" | "CONDITIONAL"
    field_operations_tasks: list[dict[str, str]]  # risk role only; empty list for cfo


class AgentReport(TypedDict, total=False):
    """Structured report from a specialist agent."""
    agent_name: str
    status: str          # "ok" | "warning" | "critical" | "skipped"
    summary: str
    findings: list[str]
    recommendations: list[str]
    tool_calls_made: int
    data: dict[str, Any]


class InvestmentVerdict(TypedDict, total=False):
    """Final output from the adversarial debate tribunal."""
    recommendation: str  # "PROCEED" | "HALT" | "CONDITIONAL"
    consensus_reached: bool
    rounds_completed: int
    cfo_final_position: str
    risk_final_position: str
    conditions: list[str]
    risk_flags: list[str]
    field_operations_tasks: list[dict[str, str]]  # Aggregated from risk agent rounds; empty if PROCEED


# ── Master Workflow State ────────────────────────────────────────────────────

class AgenticWorkflowState(TypedDict, total=False):
    # ── V1 Core (preserved for backward compat) ─────────────────────────
    user_prompt: str
    scenario_city: str | None
    scenario_country: str | None
    anchor_site: dict[str, float] | None
    search_radius_km: float | None
    heuristic_land_plan: dict[str, Any]
    goal_profile: dict[str, Any]
    allow_web_enrichment: bool
    requested_run_ref: str | None
    pipeline_run_ref: str | None
    pipeline_status: str | None
    pipeline_request: PipelineRequest
    artifact_paths: dict[str, str]
    missing_data_flags: MissingDataFlags
    enrichment_actions: Annotated[list[str], merge_string_lists]
    audits: Annotated[dict[str, WorkflowAudit], merge_dicts]
    final_memo: str | None
    final_memo_path: str | None
    errors: Annotated[list[str], merge_string_lists]
    warnings: Annotated[list[str], merge_string_lists]

    # ── V5 Cognitive Board Extensions ────────────────────────────────────

    # Supervisor state
    supervisor_plan: list[str]
    supervisor_next: str | None
    iteration_count: int

    # Specialist agent reports
    agent_reports: Annotated[dict[str, AgentReport], merge_dicts]

    # Adversarial debate
    debate_transcript: Annotated[list[dict[str, Any]], merge_message_lists]
    investment_verdict: InvestmentVerdict

    # Tool execution trace (for auditability)
    tool_execution_log: Annotated[list[dict[str, Any]], merge_message_lists]

    # Memory context recovered from long-term storage
    memory_context: dict[str, Any]

    # Workflow mode: "autonomous" (V5) or "deterministic" (V1 fallback)
    workflow_mode: str
