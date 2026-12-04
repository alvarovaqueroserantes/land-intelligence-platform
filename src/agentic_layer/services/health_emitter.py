"""HealthEmitter — Phase 6 (G-14) LandIntel health surface.

Aggregates per-run telemetry into the documented `landintel_health` block
that lands on every `04_agentic/maps_candidate_registry.json`. Decision Room
renders provider success bars and per-target counts from this single block.

  • per_provider          — one record per maps provider with request /
                            success / failure counts (Phase 4 sweep produces
                            the underlying stats; HealthEmitter aggregates).
  • per_target            — one record per anchored target with raw /
                            qualified / dedup / staged counts and the
                            Phase-4 stop_reason / tiers_used.
  • plan                  — RAG mode + doc count + plan hash from Phase 2.
  • inventory_fallback_used — already a top-level registry field; mirrored.
  • qualification         — Phase-6 critique stats:
                              critique_revision_rate, qualification_warnings.

Reference: docs-vault:docs/08-knowledge/wtb/improvement-plan/2026-05-09_sitescout-improvement-plan.md §8 G-14,
docs-vault:docs/08-knowledge/wtb/improvement-plan/2026-05-09_sitescout-implementation-phases.md §9 Phase 6.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

# ---------------------------------------------------------------------------
# Block schema — the Phase-6 health surface contract.
# ---------------------------------------------------------------------------

LANDINTEL_HEALTH_SCHEMA_VERSION = "1.0.0"


@dataclass
class _ProviderStats:
    requests: int = 0
    successes: int = 0
    failures: int = 0
    p50_latency_ms: float = 0.0
    p95_latency_ms: float = 0.0
    cost_units: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "requests": self.requests,
            "successes": self.successes,
            "failures": self.failures,
            "p50_latency_ms": round(float(self.p50_latency_ms), 2),
            "p95_latency_ms": round(float(self.p95_latency_ms), 2),
            "cost_units": self.cost_units,
        }


@dataclass
class _TargetStats:
    target_id: str
    raw_count: int = 0
    qualified_count: int = 0
    dedup_count: int = 0
    staged_count: int = 0
    stop_reason: str = "none"
    tiers_used: list[float] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "target_id": self.target_id,
            "raw_count": self.raw_count,
            "qualified_count": self.qualified_count,
            "dedup_count": self.dedup_count,
            "staged_count": self.staged_count,
            "stop_reason": self.stop_reason,
            "tiers_used": list(self.tiers_used),
        }


# ---------------------------------------------------------------------------
# HealthEmitter
# ---------------------------------------------------------------------------


class HealthEmitter:
    """Phase-6 typed builder for the `landintel_health` registry block.

    Stateless on construction — the agent calls `build()` with everything it
    has at the point of writing the registry payload. No I/O.
    """

    def __init__(self, *, schema_version: str = LANDINTEL_HEALTH_SCHEMA_VERSION) -> None:
        self._schema_version = schema_version

    # ------------------------------------------------------------------
    # Public entry point
    # ------------------------------------------------------------------

    def build(
        self,
        *,
        provider_health_records: list[dict[str, Any]] | None = None,
        sweep_tiers: list[dict[str, Any]] | None = None,
        sweep_final_stop_reason: str | None = None,
        sweep_schedule_km: list[float] | tuple[float, ...] | None = None,
        target_id: str | None = None,
        rag_status: dict[str, Any] | None = None,
        inventory_fallback_used: bool = False,
        candidate_count_total: int = 0,
        candidate_count_after_dedup: int = 0,
        critique_attempts: int = 0,
        critique_revised: int = 0,
        qualification_warning_count: int = 0,
        qualification_warning_breakdown: dict[str, int] | None = None,
    ) -> dict[str, Any]:
        """Compose the documented `landintel_health` block.

        Single-anchor builds populate `per_target` with one record (the
        `target_id` row); cross-target callers (Phase 4 `sweep_multi_anchor`)
        invoke `build()` per anchor and aggregate at a higher layer.
        """
        per_provider = self._build_per_provider(provider_health_records or [])
        per_target = self._build_per_target_for_anchor(
            target_id=target_id or "primary",
            sweep_tiers=sweep_tiers or [],
            sweep_final_stop_reason=sweep_final_stop_reason or "none",
            sweep_schedule_km=list(sweep_schedule_km or []),
            candidate_count_total=int(candidate_count_total),
            candidate_count_after_dedup=int(candidate_count_after_dedup),
        )
        plan = self._build_plan_block(rag_status or {})
        qualification = self._build_qualification_block(
            critique_attempts=int(critique_attempts),
            critique_revised=int(critique_revised),
            qualification_warning_count=int(qualification_warning_count),
            qualification_warning_breakdown=qualification_warning_breakdown or {},
        )

        return {
            "schema_version": self._schema_version,
            "per_provider": per_provider,
            "per_target": [per_target],
            "plan": plan,
            "inventory_fallback_used": bool(inventory_fallback_used),
            "qualification": qualification,
        }

    # ------------------------------------------------------------------
    # Block builders
    # ------------------------------------------------------------------

    def _build_per_provider(
        self, provider_records: list[dict[str, Any]]
    ) -> dict[str, dict[str, Any]]:
        """Aggregate the agent's existing `provider_health_snapshot()` into the
        Phase-6 schema.

        Phase 6 reads what the agent already tracks (provider name, status,
        configured flag). Phase 12 (G-20) adds the cost-aware router and
        attaches a `cost_units` field per provider via
        `MapsProviderRouter.attach_cost_telemetry(...)` before this method
        runs; we honor that field when present.
        """
        aggregated: dict[str, _ProviderStats] = {}
        for record in provider_records:
            if not isinstance(record, dict):
                continue
            provider = str(record.get("provider") or "unknown")
            stats = aggregated.setdefault(provider, _ProviderStats())
            # Map "ready / degraded" to a binary success/failure for the block.
            status = str(record.get("status") or "unknown").lower()
            stats.requests += 1
            if status == "ready":
                stats.successes += 1
            else:
                stats.failures += 1
            # Phase 12 — accept pre-aggregated cost_units injected upstream.
            try:
                cost_units = int(record.get("cost_units", 0) or 0)
            except (TypeError, ValueError):
                cost_units = 0
            if cost_units > 0:
                stats.cost_units = max(stats.cost_units, cost_units)
        return {provider: stats.to_dict() for provider, stats in aggregated.items()}

    def _build_per_target_for_anchor(
        self,
        *,
        target_id: str,
        sweep_tiers: list[dict[str, Any]],
        sweep_final_stop_reason: str,
        sweep_schedule_km: list[float],
        candidate_count_total: int,
        candidate_count_after_dedup: int,
    ) -> dict[str, Any]:
        """Build the single per-target record for this anchor."""
        raw_count = sum(int(tier.get("raw_count") or 0) for tier in sweep_tiers)
        qualified_count = sum(int(tier.get("qualified_count") or 0) for tier in sweep_tiers)
        dedup_count = max(0, candidate_count_total - candidate_count_after_dedup)
        tiers_used = [float(tier.get("tier_radius_km") or 0.0) for tier in sweep_tiers]
        stats = _TargetStats(
            target_id=target_id,
            raw_count=raw_count,
            qualified_count=qualified_count,
            dedup_count=dedup_count,
            staged_count=int(candidate_count_after_dedup),
            stop_reason=str(sweep_final_stop_reason),
            tiers_used=tiers_used,
        )
        return stats.to_dict()

    def _build_plan_block(self, rag_status: dict[str, Any]) -> dict[str, Any]:
        return {
            "mode": str(rag_status.get("mode") or rag_status.get("ingest_status") or "unknown"),
            "rag_doc_count": int(rag_status.get("doc_count") or 0),
            "plan_hash": rag_status.get("index_hash"),
            "rag_ingest_status": str(rag_status.get("ingest_status") or "unknown"),
            "rag_degradation": rag_status.get("degradation"),
        }

    def _build_qualification_block(
        self,
        *,
        critique_attempts: int,
        critique_revised: int,
        qualification_warning_count: int,
        qualification_warning_breakdown: dict[str, int],
    ) -> dict[str, Any]:
        rate = (
            round(critique_revised / max(1, critique_attempts), 4)
            if critique_attempts > 0
            else 0.0
        )
        return {
            "critique_attempts": critique_attempts,
            "critique_revised": critique_revised,
            "critique_revision_rate": rate,
            "qualification_warnings": qualification_warning_count,
            "qualification_warning_breakdown": dict(qualification_warning_breakdown),
        }
