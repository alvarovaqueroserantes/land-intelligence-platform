"""Active-learning meta-tool — Phase 8 (G-13).

The meta-tool job reads `field_feedback` rows, joins them against the staged
`maps_candidate_registry.json` for the same `run_ref` to recover each task's
`(geography, asset_class, provider, matched query_pattern)`, and
upserts Beta-Bernoulli successes/totals into the posterior store.

Documented as a nightly Academy `meta_tool` job per
[agents/learning-loop.md §9] / TD-011. Phase 8 ships the *function*; the
scheduler integration (cron / Academy meta-tool job type) is acknowledged
as a Phase-N+ deliverable.

Reference: docs-vault:docs/08-knowledge/wtb/improvement-plan/2026-05-09_sitescout-improvement-plan.md §8 G-13,
docs-vault:docs/08-knowledge/wtb/improvement-plan/2026-05-09_sitescout-implementation-phases.md §11.
"""
from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from src.agentic_layer.schemas.feedback import FieldFeedbackRecord
from src.agentic_layer.services.field_feedback_store import FieldFeedbackStore
from src.agentic_layer.services.query_posterior_store import QueryPosteriorStore

logger = logging.getLogger(__name__)


@dataclass
class UpdateSummary:
    """Outcome of one meta-tool run."""

    feedback_records_processed: int = 0
    posteriors_updated: int = 0
    skipped_no_registry: int = 0
    skipped_target_not_in_registry: int = 0
    posteriors_after: int = 0
    by_run_ref: dict[str, int] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "feedback_records_processed": self.feedback_records_processed,
            "posteriors_updated": self.posteriors_updated,
            "skipped_no_registry": self.skipped_no_registry,
            "skipped_target_not_in_registry": self.skipped_target_not_in_registry,
            "posteriors_after": self.posteriors_after,
            "by_run_ref": dict(self.by_run_ref),
        }


def _load_registry_for_run(run_ref: str, *, scenarios_root: Path) -> dict[str, Any] | None:
    """Locate `04_agentic/maps_candidate_registry.json` for a given run_ref.

    The path layout is `data/scenarios/<city_slug>/runs/<run_ref>/04_agentic/...`.
    Phase 8 walks the scenarios root rather than depending on `RunRepository`
    (which is part of the Phase-10 MCP migration — keeping the meta-tool
    free of that dependency).
    """
    if not scenarios_root.exists():
        return None
    for scenario_dir in scenarios_root.iterdir():
        if not scenario_dir.is_dir():
            continue
        candidate = scenario_dir / "runs" / run_ref / "04_agentic" / "maps_candidate_registry.json"
        if candidate.exists():
            try:
                return json.loads(candidate.read_text(encoding="utf-8"))
            except json.JSONDecodeError as exc:
                logger.warning("active-learning: corrupt registry %s: %s", candidate, exc)
                return None
    return None


def _registry_lookup_index(registry: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Build a `target name (lowercased) → candidate dict` index from a registry."""
    index: dict[str, dict[str, Any]] = {}
    for candidate in registry.get("candidates") or []:
        if not isinstance(candidate, dict):
            continue
        name = str(candidate.get("company_name") or "").strip().lower()
        if name:
            index[name] = candidate
    return index


def _country_iso2_from_registry(registry: dict[str, Any]) -> str | None:
    location_context = (registry.get("location_context") or {}) if isinstance(registry, dict) else {}
    code = (location_context.get("country_code") or "").strip().upper()
    return code or None


def update_posteriors_from_feedback(
    *,
    feedback_store: FieldFeedbackStore,
    posterior_store: QueryPosteriorStore,
    scenarios_root: Path | str,
    feedback_limit: int | None = None,
    registry_lookup_override: dict[str, dict[str, Any]] | None = None,
) -> UpdateSummary:
    """Run one pass of the active-learning meta-tool.

    For every `FieldFeedbackRecord`:
      1. Load the run's registry (cache by run_ref).
      2. Find the candidate whose `company_name` matches the feedback target.
      3. For each `matched_query` of that candidate, upsert one observation
         into the posterior store keyed by
         `(country_iso2, asset_class, provider, query_pattern)`.

    `registry_lookup_override` is a test hook: pass a `{run_ref → registry}`
    dict to skip filesystem scanning entirely.
    """
    summary = UpdateSummary()
    scenarios_root = Path(scenarios_root)

    feedback_records = feedback_store.all_records(limit=feedback_limit)
    summary.feedback_records_processed = len(feedback_records)
    if not feedback_records:
        summary.posteriors_after = posterior_store.posterior_count()
        return summary

    registry_cache: dict[str, dict[str, Any] | None] = {}
    if registry_lookup_override:
        registry_cache.update(registry_lookup_override)

    for record in feedback_records:
        registry = registry_cache.get(record.run_ref)
        if registry is None and record.run_ref not in registry_cache:
            registry = _load_registry_for_run(record.run_ref, scenarios_root=scenarios_root)
            registry_cache[record.run_ref] = registry
        if registry is None:
            summary.skipped_no_registry += 1
            continue

        index = _registry_lookup_index(registry)
        target_key = record.target.strip().lower()
        candidate = index.get(target_key)
        if candidate is None:
            summary.skipped_target_not_in_registry += 1
            continue

        country = _country_iso2_from_registry(registry)
        asset_class = str(
            candidate.get("category") or candidate.get("optimizer_category") or ""
        )
        provider = str(candidate.get("provider") or "any")
        matched_queries = list(candidate.get("matched_queries") or [])
        if not matched_queries:
            # Fall back to the candidate's resolved category as a query proxy.
            matched_queries = [asset_class or "general"]

        for query in matched_queries:
            posterior_store.upsert(
                geography=country,
                asset_class=asset_class,
                provider=provider,
                query_pattern=str(query),
                success_delta=1 if record.verified else 0,
                total_delta=1,
            )
            summary.posteriors_updated += 1
        summary.by_run_ref[record.run_ref] = (
            summary.by_run_ref.get(record.run_ref, 0) + 1
        )

    summary.posteriors_after = posterior_store.posterior_count()
    return summary
