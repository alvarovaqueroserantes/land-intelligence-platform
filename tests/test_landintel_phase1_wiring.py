"""Phase 1 (G-01 / G-24) — agent wiring locks.

Static-analysis-style tests that verify the agent emits:
  • `schema_version: "2.0.0"` on every registry it writes.
  • `landintel_version` on every registry it writes.
  • The LocationIdentity builder + completeness gate is invoked at the
    combined-candidate assembly site (no row reaches the registry without
    a `location_identity` block).
  • The gate-rejection counter is surfaced in `counts.completeness_gate_rejected`.

These tests intentionally do not exercise the LLM/network path — they parse
the agent source and confirm the contract is encoded as expected. A drift
here means a Phase-N+ refactor accidentally removed the Phase-1 contract.
"""
from __future__ import annotations

from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
AGENT_SOURCE = (REPO_ROOT / "src" / "agentic_layer" / "land_intel_agent.py").read_text(
    encoding="utf-8"
)


def test_schema_version_constant_is_at_least_2_0_0() -> None:
    """Phase 1 introduces `schema_version >= 2.0.0`. Every later phase that
    legitimately changes the registry shape bumps this constant AND adds a
    row to docs/architecture/registry-schema-changelog.md §15. The exact
    Phase-N version is asserted by that phase's wiring test (e.g. Phase 2
    asserts 2.0.1)."""
    import re

    match = re.search(
        r'LANDINTEL_REGISTRY_SCHEMA_VERSION\s*=\s*"(\d+)\.(\d+)\.(\d+)"',
        AGENT_SOURCE,
    )
    assert match is not None, "LANDINTEL_REGISTRY_SCHEMA_VERSION not found"
    major, minor, patch = (int(g) for g in match.groups())
    # Phase 1 lower bound: must be at least 2.0.0 from now until v3 era.
    assert (major, minor, patch) >= (2, 0, 0), (
        f"schema_version regressed to {major}.{minor}.{patch}; Phase 1 floor is 2.0.0"
    )


def test_registry_payload_emits_schema_version() -> None:
    """The registry payload must include the schema_version key alongside the
    other top-level keys. Locks the producer side of G-24."""
    assert '"schema_version": LANDINTEL_REGISTRY_SCHEMA_VERSION' in AGENT_SOURCE


def test_registry_payload_emits_landintel_version() -> None:
    """The registry payload must include the landintel_version key sourced
    from `LANDINTEL_VERSION` env var so CI can stamp the git SHA."""
    assert (
        '"landintel_version": os.environ.get("LANDINTEL_VERSION", "git-sha:unknown")'
        in AGENT_SOURCE
    )


def test_location_identity_builder_is_imported() -> None:
    assert "from src.agentic_layer.schemas.location_identity import LocationIdentity, completeness_gate_passes" in AGENT_SOURCE
    assert "from src.agentic_layer.services.location_identity_builder import build_location_identity_from_listing" in AGENT_SOURCE


def test_completeness_gate_rejects_in_assembly_loop() -> None:
    """The combined_candidate assembly loop must skip rows that fail the gate
    AND increment a counter. This is the Phase-1 completeness contract."""
    # Build phase: must call the builder
    assert "build_location_identity_from_listing(" in AGENT_SOURCE
    # Gate: must invoke completeness_gate_passes
    assert "completeness_gate_passes(identity)" in AGENT_SOURCE
    # Reject path: must increment a counter and continue
    assert "gate_rejections += 1" in AGENT_SOURCE


def test_location_identity_attached_to_each_candidate() -> None:
    """Every staged candidate dict must carry a `location_identity` block."""
    assert '"location_identity": identity.to_serializable()' in AGENT_SOURCE


def test_completeness_gate_counter_surfaced_in_payload_counts() -> None:
    """The Phase-1 gate-rejection count must appear in payload.counts so the
    Phase-6 health surface can render it without further plumbing."""
    assert '"completeness_gate_rejected": gate_rejections' in AGENT_SOURCE


def test_cognitive_circuit_breaker_contract_preserved() -> None:
    """The Phase-0 invariant: registry-failure path still writes the documented
    `cognitive_failure: True` + `status: "failed"` shape. Phase 1 does not
    weaken this; the failure_payload block stays exactly as Phase 0 captured."""
    for required_key in (
        '"status": "failed"',
        '"cognitive_failure": True',
        '"error": "COGNITIVE_API_UNAVAILABLE"',
    ):
        assert required_key in AGENT_SOURCE, (
            f"Cognitive failure payload missing {required_key!r} — Phase-0 contract regressed."
        )
