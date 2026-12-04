"""Phase 4 (G-08) — agent wiring locks.

Static-analysis-style tests confirming:
  • `schema_version` bumped to "2.0.3".
  • SweepTierController is imported and invoked.
  • `tier_schedule_km`, `tier_k_per_category`, `tier_epsilon_marginal` are
    new kwargs on `build_maps_candidate_registry`.
  • Per-tier callback executor pattern is used (not a single radius_km).
  • Registry payload exposes `sweep_tiers`, `sweep_final_stop_reason`,
    `sweep_schedule_km`, `sweep_total_elapsed_ms`.
  • `sweep_multi_anchor` is defined.
  • Phase-3 contract preserved.
"""
from __future__ import annotations

from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
AGENT_SOURCE = (REPO_ROOT / "src" / "agentic_layer" / "land_intel_agent.py").read_text(
    encoding="utf-8"
)


def test_schema_version_at_or_above_2_0_3_floor() -> None:
    """Phase 4 introduces `schema_version >= 2.0.3`. Later phases bump higher;
    each phase's exact version is asserted by its own wiring test."""
    import re

    match = re.search(
        r'LANDINTEL_REGISTRY_SCHEMA_VERSION\s*=\s*"(\d+)\.(\d+)\.(\d+)"',
        AGENT_SOURCE,
    )
    assert match is not None
    major, minor, patch = (int(g) for g in match.groups())
    assert (major, minor, patch) >= (2, 0, 3), (
        f"schema_version regressed to {major}.{minor}.{patch}; Phase 4 floor is 2.0.3"
    )


def test_tier_controller_imported() -> None:
    assert "from src.agentic_layer.services.sweep_tier_controller import" in AGENT_SOURCE
    assert "SweepTierController," in AGENT_SOURCE
    assert "resolve_tier_schedule," in AGENT_SOURCE
    assert "DEFAULT_K_PER_CATEGORY," in AGENT_SOURCE
    assert "DEFAULT_EPSILON_MARGINAL," in AGENT_SOURCE


def test_tier_kwargs_added_to_registry_builder() -> None:
    for kw in (
        "tier_schedule_km: list[float] | tuple[float, ...] | None = None,",
        "tier_k_per_category: int | None = None,",
        "tier_epsilon_marginal: float | None = None,",
    ):
        assert kw in AGENT_SOURCE, f"Missing Phase-4 kwarg: {kw}"


def test_tier_executor_pattern_present() -> None:
    """Per-tier closure factory must replace the single-radius `_execute_query`."""
    assert "def _make_tier_executor(tier_radius_km: float):" in AGENT_SOURCE
    assert "def _per_tier(tier_radius_km: float) -> list[dict[str, Any]]:" in AGENT_SOURCE
    assert "tier_controller.run(" in AGENT_SOURCE
    assert "per_tier_fn=_per_tier," in AGENT_SOURCE


def test_provider_search_uses_tier_radius_not_outer_radius() -> None:
    """Inside _make_tier_executor the provider call must pass tier_radius_km,
    not the outer radius_km argument."""
    factory_idx = AGENT_SOURCE.index("def _make_tier_executor(tier_radius_km: float):")
    factory_end = AGENT_SOURCE.index("return _execute_query", factory_idx)
    factory_block = AGENT_SOURCE[factory_idx:factory_end]
    assert "radius_km=tier_radius_km," in factory_block, (
        "Per-tier executor must pass `tier_radius_km` to the provider call."
    )


def test_registry_payload_exposes_sweep_tiers_block() -> None:
    for required_literal in (
        '"sweep_tiers": sweep_tiers_telemetry,',
        '"sweep_final_stop_reason": tier_batch_result.final_stop_reason,',
        '"sweep_schedule_km": list(resolved_tier_schedule),',
        '"sweep_total_elapsed_ms": tier_batch_result.total_elapsed_ms,',
    ):
        assert required_literal in AGENT_SOURCE, (
            f"Phase-4 registry payload missing {required_literal!r}"
        )


def test_sweep_tiers_telemetry_carries_documented_fields() -> None:
    """Each telemetry entry must include every documented per-tier field."""
    block_start = AGENT_SOURCE.index("sweep_tiers_telemetry = [")
    block_end = AGENT_SOURCE.index("]", block_start)
    block = AGENT_SOURCE[block_start:block_end]
    for required_field in (
        '"tier_index": t.tier_index,',
        '"tier_radius_km": t.tier_radius_km,',
        '"raw_count": t.raw_count,',
        '"qualified_count": t.qualified_count,',
        '"new_count": t.new_count,',
        '"cumulative_count": t.cumulative_count,',
        '"by_category": t.by_category,',
        '"stop_reason": t.stop_reason,',
        '"elapsed_ms": t.elapsed_ms,',
    ):
        assert required_field in block, (
            f"sweep_tiers telemetry block missing {required_field!r}"
        )


def test_sweep_multi_anchor_method_defined() -> None:
    assert "def sweep_multi_anchor(" in AGENT_SOURCE
    assert "max_workers: int | None = None," in AGENT_SOURCE
    assert "common_kwargs: dict[str, Any] | None = None," in AGENT_SOURCE


def test_sweep_multi_anchor_uses_thread_pool() -> None:
    """Slice from `def sweep_multi_anchor(` to the next 4-space-indented method
    def (`    @staticmethod` or `    def `). Inner functions (`        def`)
    remain inside the slice."""
    import re

    method_idx = AGENT_SOURCE.index("def sweep_multi_anchor(")
    next_method_match = re.search(
        r"\n    (def |@staticmethod\b)", AGENT_SOURCE[method_idx + 1 :]
    )
    method_end = method_idx + 1 + next_method_match.start() if next_method_match else len(AGENT_SOURCE)
    method_block = AGENT_SOURCE[method_idx:method_end]
    # Per-anchor isolation requires concurrent.futures.ThreadPoolExecutor.
    assert "concurrent.futures.ThreadPoolExecutor" in method_block
    # Per-anchor failure isolation contract:
    assert "except CognitiveProviderError as cpe:" in method_block
    assert "COGNITIVE_API_UNAVAILABLE" in method_block


def test_phase_3_dedup_pass_preserved() -> None:
    assert "dedup_result = cluster_and_keep_winners(combined_candidates)" in AGENT_SOURCE
    assert '"dedup_clusters": dedup_clusters_summary,' in AGENT_SOURCE


def test_phase_2_rag_status_emission_preserved() -> None:
    assert '"rag_status": rag_status if isinstance(rag_status, dict)' in AGENT_SOURCE


def test_phase_1_completeness_gate_preserved() -> None:
    assert "completeness_gate_passes(identity)" in AGENT_SOURCE


def test_phase_0_cognitive_circuit_breaker_contract_preserved() -> None:
    for required_literal in (
        '"status": "failed"',
        '"cognitive_failure": True',
        '"error": "COGNITIVE_API_UNAVAILABLE"',
    ):
        assert required_literal in AGENT_SOURCE
