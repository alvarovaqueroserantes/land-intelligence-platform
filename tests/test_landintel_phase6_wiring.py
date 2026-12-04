"""Phase 6 (G-10 / G-14) — agent wiring locks.

Static-analysis tests confirming:
  • `schema_version` bumped to "2.1.0".
  • ConstitutionalCritic + HealthEmitter imported and wired.
  • Critique invoked AFTER provenance bundle, BEFORE priority score.
  • `qualification_warning` field on each candidate dict.
  • `priority_score` consumes `len(qualification_warnings)` (not 0).
  • `landintel_health` block on registry payload.
  • Phase-6 telemetry counters in `counts` block.
  • Earlier-phase contracts preserved.
"""
from __future__ import annotations

from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
AGENT_SOURCE = (REPO_ROOT / "src" / "agentic_layer" / "land_intel_agent.py").read_text(
    encoding="utf-8"
)


def test_schema_version_at_or_above_2_1_0_floor() -> None:
    """Phase 6 introduces `schema_version >= 2.1.0`. Later phases bump higher;
    each phase's exact version is asserted by its own wiring test."""
    import re

    match = re.search(
        r'LANDINTEL_REGISTRY_SCHEMA_VERSION\s*=\s*"(\d+)\.(\d+)\.(\d+)"',
        AGENT_SOURCE,
    )
    assert match is not None
    major, minor, patch = (int(g) for g in match.groups())
    assert (major, minor, patch) >= (2, 1, 0), (
        f"schema_version regressed to {major}.{minor}.{patch}; Phase 6 floor is 2.1.0"
    )


def test_health_emitter_imported_and_wired() -> None:
    assert "from src.agentic_layer.services.health_emitter import HealthEmitter" in AGENT_SOURCE
    assert "self.health_emitter = HealthEmitter()" in AGENT_SOURCE


def test_critic_invoked_via_qualifier_facade() -> None:
    """The critic must be invoked via `self.candidate_qualifier.critique()` —
    proves the Phase-5b migration into the facade body."""
    assert "self.candidate_qualifier.critique(" in AGENT_SOURCE


def test_critique_runs_after_provenance_before_priority() -> None:
    """Ordering invariant: the critic operates on the populated provenance
    bundle and downgrades confidence BEFORE priority_score is computed, so
    the priority component reflects the revised confidence."""
    bundle_idx = AGENT_SOURCE.index("provenance_bundle = {")
    critique_idx = AGENT_SOURCE.index("self.candidate_qualifier.critique(", bundle_idx)
    priority_idx = AGENT_SOURCE.index(
        "priority_score, priority_components = compute_priority_score(", critique_idx
    )
    assert bundle_idx < critique_idx < priority_idx


def test_priority_score_consumes_qualification_warning_count() -> None:
    """The Phase-6 contract: `priority_components.qualification_warning_penalty`
    is computed from the actual warnings emitted by the critic — not hard-coded 0."""
    assert "qualification_warning_count=len(qualification_warnings)" in AGENT_SOURCE


def test_candidate_dict_carries_qualification_warning_fields() -> None:
    for required_literal in (
        '"qualification_warning": qualification_warnings,',
        '"critique_was_revised": critique_result.was_revised,',
    ):
        assert required_literal in AGENT_SOURCE, (
            f"Candidate dict missing Phase-6 field literal: {required_literal!r}"
        )


def test_registry_payload_emits_landintel_health_block() -> None:
    assert '"landintel_health": landintel_health,' in AGENT_SOURCE


def test_health_emitter_called_with_phase6_inputs() -> None:
    """The agent must pass the documented inputs to `health_emitter.build()`.
    Track paren depth so nested calls (e.g. `_provider_health_snapshot()`)
    don't prematurely terminate the slice. Phase 12 inserts a
    `attach_cost_telemetry(...)` pass between the snapshot and the build
    call, so the kwarg value is no longer a literal expression — assert
    only that `provider_health_records=` is present and that
    `_provider_health_snapshot()` is still invoked somewhere in the agent
    (its result remains the upstream input)."""
    block_start = AGENT_SOURCE.index("self.health_emitter.build(")
    depth = 0
    block_end = block_start
    for i, ch in enumerate(AGENT_SOURCE[block_start:], start=block_start):
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
            if depth == 0:
                block_end = i + 1
                break
    block = AGENT_SOURCE[block_start:block_end]
    assert "provider_health_records=" in block, (
        "HealthEmitter call missing `provider_health_records=` kwarg."
    )
    assert "self._provider_health_snapshot()" in AGENT_SOURCE, (
        "`_provider_health_snapshot()` must still be invoked — Phase-6 "
        "input source preserved across Phase 12."
    )
    for required_kwarg in (
        "sweep_tiers=sweep_tiers_telemetry,",
        "rag_status=rag_status if isinstance(rag_status, dict) else {},",
        "critique_attempts=critique_attempts,",
        "critique_revised=critique_revised,",
        "qualification_warning_count=qualification_warning_count,",
    ):
        assert required_kwarg in block, f"HealthEmitter call missing kwarg: {required_kwarg!r}"


def test_counts_block_includes_phase_6_telemetry() -> None:
    for required_literal in (
        '"critique_attempts": critique_attempts,',
        '"critique_revised": critique_revised,',
        '"qualification_warnings": qualification_warning_count,',
    ):
        assert required_literal in AGENT_SOURCE


# ---------------------------------------------------------------------------
# Earlier-phase contracts preserved
# ---------------------------------------------------------------------------


def test_phase_5_facades_still_wired() -> None:
    for assignment in (
        "self.provider_router = MapsProviderRouter(agent=self)",
        "self.candidate_qualifier = CandidateQualifier(agent=self)",
        "self.registry_builder = RegistryBuilder(agent=self)",
    ):
        assert assignment in AGENT_SOURCE


def test_phase_4_sweep_tier_block_preserved() -> None:
    assert "tier_controller.run(" in AGENT_SOURCE
    assert '"sweep_tiers": sweep_tiers_telemetry,' in AGENT_SOURCE


def test_phase_3_dedup_block_preserved() -> None:
    assert "dedup_result = cluster_and_keep_winners(combined_candidates)" in AGENT_SOURCE


def test_phase_2_rag_status_block_preserved() -> None:
    assert '"rag_status": rag_status if isinstance(rag_status, dict)' in AGENT_SOURCE


def test_phase_1_completeness_gate_preserved() -> None:
    assert "completeness_gate_passes(identity)" in AGENT_SOURCE


def test_phase_0_cognitive_circuit_breaker_preserved() -> None:
    for required_literal in (
        '"status": "failed"',
        '"cognitive_failure": True',
        '"error": "COGNITIVE_API_UNAVAILABLE"',
    ):
        assert required_literal in AGENT_SOURCE
