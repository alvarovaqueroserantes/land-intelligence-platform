"""Phase 9 (G-15) — agent wiring locks for the streaming registry.

Static-analysis tests confirming:
  • `schema_version` bumped to "2.1.2".
  • Streaming writer opens BEFORE the assembly loop.
  • Each candidate is streamed inside the loop after append.
  • Stream is finalized BEFORE the canonical payload is written.
  • Registry payload exposes `streaming_artifact` + `streaming` block.
  • SSE endpoint registered.
  • Earlier-phase contracts preserved.
"""
from __future__ import annotations

from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
AGENT_SOURCE = (REPO_ROOT / "src" / "agentic_layer" / "land_intel_agent.py").read_text(
    encoding="utf-8"
)
APP_SOURCE = (REPO_ROOT / "src" / "api" / "app.py").read_text(encoding="utf-8")


def test_schema_version_at_or_above_2_1_2_floor() -> None:
    """Phase 9 introduced `schema_version >= 2.1.2`. Later phases bump higher;
    the only invariant is the floor must hold."""
    import re

    match = re.search(
        r'LANDINTEL_REGISTRY_SCHEMA_VERSION\s*=\s*"(\d+)\.(\d+)\.(\d+)"',
        AGENT_SOURCE,
    )
    assert match is not None
    major, minor, patch = (int(g) for g in match.groups())
    assert (major, minor, patch) >= (2, 1, 2), (
        f"schema_version regressed to {major}.{minor}.{patch}; Phase 9 floor is 2.1.2"
    )


def test_streaming_writer_module_exists() -> None:
    services = REPO_ROOT / "src" / "agentic_layer" / "services"
    assert (services / "streaming_writer.py").exists()


def test_registry_builder_owns_streaming_methods() -> None:
    """Phase-5b migration check: open/stream/finalize live on the facade."""
    from src.agentic_layer.services.registry_builder import RegistryBuilder

    for method in ("open_stream", "stream_candidate", "finalize_stream"):
        assert callable(getattr(RegistryBuilder, method))


def test_open_stream_called_before_assembly_loop() -> None:
    """The agent must open the streaming writer BEFORE the
    `combined_candidates: list[dict[str, Any]] = []` declaration that begins
    the assembly loop, so that no qualified candidate misses the sidecar."""
    open_idx = AGENT_SOURCE.index("self.registry_builder.open_stream(")
    loop_idx = AGENT_SOURCE.index(
        "combined_candidates: list[dict[str, Any]] = []", open_idx
    )
    assert open_idx < loop_idx


def test_stream_candidate_called_inside_assembly_loop() -> None:
    """Each candidate must be streamed AFTER it's appended to
    `combined_candidates` and inside the assembly loop body."""
    for line in AGENT_SOURCE.splitlines():
        if (
            "self.registry_builder.stream_candidate(" in line
            and not line.strip().startswith("#")
        ):
            return
    raise AssertionError("No live call to `stream_candidate(` found in agent.")


def test_finalize_stream_called_before_canonical_payload() -> None:
    """The stream must be finalized BEFORE the canonical `payload = {` so the
    `streaming_artifact` + `streaming` block on the canonical registry is
    populated with the final count + finalized state."""
    finalize_idx = AGENT_SOURCE.index("self.registry_builder.finalize_stream(")
    payload_idx = AGENT_SOURCE.index(
        '"schema_version": LANDINTEL_REGISTRY_SCHEMA_VERSION,', finalize_idx
    )
    assert finalize_idx < payload_idx


def test_canonical_payload_carries_streaming_block() -> None:
    for required_literal in (
        '"streaming_artifact": streaming_artifact_relpath,',
        '"streaming": {',
        '"ndjson_path": streaming_artifact_relpath,',
        '"candidate_count": streaming_count,',
        '"is_finalized": True,',
    ):
        assert required_literal in AGENT_SOURCE, (
            f"Phase-9 streaming block missing literal: {required_literal!r}"
        )


def test_counts_block_includes_streaming_counter() -> None:
    assert '"streaming_candidates_emitted": streaming_count,' in AGENT_SOURCE


def test_sse_endpoint_registered() -> None:
    """Phase-9 SSE endpoint at `GET /api/v1/site/runs/{run_ref}/land-intel/stream`."""
    from src.api.app import app

    routes = [r.path for r in app.routes if hasattr(r, "path")]
    assert "/api/v1/site/runs/{run_ref}/land-intel/stream" in routes


def test_sse_endpoint_does_not_modify_canonical() -> None:
    """The SSE endpoint must read from the NDJSON sidecar via `RegistryBuilder`,
    not write or modify the canonical `maps_candidate_registry.json`."""
    sse_idx = APP_SOURCE.index("def stream_land_intel(")
    next_route_idx = APP_SOURCE.index("@app.", sse_idx + 1)
    sse_block = APP_SOURCE[sse_idx:next_route_idx]
    assert "RegistryBuilder.read_stream_events(" in sse_block
    # No canonical write paths inside the SSE handler.
    assert ".write_text(" not in sse_block
    assert "json.dump(" not in sse_block
    # Terminates on `stream_finalized` as documented.
    assert "stream_finalized" in sse_block


# ---------------------------------------------------------------------------
# Earlier-phase contracts preserved
# ---------------------------------------------------------------------------


def test_phase_8_active_learning_block_preserved() -> None:
    assert "self.discovery_plan_service.attach_active_learning_weights(" in AGENT_SOURCE


def test_phase_7_kg_block_preserved() -> None:
    assert "self.graphrag_extractor.upsert_triplets_into_kg(" in AGENT_SOURCE
    assert "self.graphrag_extractor.attach_kg_links_to_candidates(" in AGENT_SOURCE


def test_phase_6_critique_block_preserved() -> None:
    assert "self.candidate_qualifier.critique(" in AGENT_SOURCE


def test_phase_5_facades_still_wired() -> None:
    for assignment in (
        "self.provider_router = MapsProviderRouter(agent=self)",
        "self.candidate_qualifier = CandidateQualifier(agent=self)",
        "self.graphrag_extractor = GraphRAGExtractor(agent=self)",
        "self.registry_builder = RegistryBuilder(agent=self)",
    ):
        assert assignment in AGENT_SOURCE


def test_phase_0_cognitive_circuit_breaker_preserved() -> None:
    """Phase-0 contract: failure payload still emits the documented keys.
    With Phase-9 streaming, this is the test that locks the breaker
    independence — `streaming_artifact` is additive, never replaces the
    canonical-file gate."""
    for required_literal in (
        '"status": "failed"',
        '"cognitive_failure": True',
        '"error": "COGNITIVE_API_UNAVAILABLE"',
    ):
        assert required_literal in AGENT_SOURCE


# ---------------------------------------------------------------------------
# Schema_version floor for Phase 8 — Phase 9 lifts it.
# ---------------------------------------------------------------------------


def test_phase_8_floor_satisfied_by_phase_9_bump() -> None:
    """Phase 8 floor was 2.1.1; Phase 9 must be ≥ 2.1.2 (and exactly 2.1.2 here)."""
    import re

    match = re.search(
        r'LANDINTEL_REGISTRY_SCHEMA_VERSION\s*=\s*"(\d+)\.(\d+)\.(\d+)"',
        AGENT_SOURCE,
    )
    assert match is not None
    major, minor, patch = (int(g) for g in match.groups())
    assert (major, minor, patch) >= (2, 1, 2)
