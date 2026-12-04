"""Phase 2 (G-03 / G-04) — agent wiring locks.

Static-analysis-style tests that verify the Phase-2 contract is encoded in
`land_intel_agent.py`:

  • `schema_version` bumped to "2.0.1".
  • `rag_status` block emitted on every registry payload.
  • `_apply_rag_query_expansion` invoked BEFORE the query plan is finalized.
  • `QueryExpander` is imported at module level.
  • Phase-1 `LocationIdentity` contract preserved unchanged (no regression).
  • Phase-0 Cognitive Circuit Breaker contract preserved.
"""
from __future__ import annotations

from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
AGENT_SOURCE = (REPO_ROOT / "src" / "agentic_layer" / "land_intel_agent.py").read_text(
    encoding="utf-8"
)


def test_schema_version_at_or_above_2_0_1_floor() -> None:
    """Phase 2 introduced `schema_version >= 2.0.1`. Later phases bump higher;
    each phase's exact version is asserted by its own wiring test."""
    import re

    match = re.search(
        r'LANDINTEL_REGISTRY_SCHEMA_VERSION\s*=\s*"(\d+)\.(\d+)\.(\d+)"',
        AGENT_SOURCE,
    )
    assert match is not None
    major, minor, patch = (int(g) for g in match.groups())
    assert (major, minor, patch) >= (2, 0, 1), (
        f"schema_version regressed to {major}.{minor}.{patch}; Phase 2 floor is 2.0.1"
    )


def test_query_expander_is_imported_at_module_level() -> None:
    assert "from src.agentic_layer.services.query_expander import QueryExpander" in AGENT_SOURCE


def test_apply_rag_query_expansion_is_defined() -> None:
    assert "def _apply_rag_query_expansion" in AGENT_SOURCE


def test_apply_rag_query_expansion_called_before_query_plan() -> None:
    """The expander must run BEFORE the sweep's `resolved_queries` is locked
    in, so RAG-grounded synonyms reach the maps providers. Anchor the search
    to the Phase-2 marker comment so the check is robust to refactors."""
    marker = "Phase 2 (G-03 / G-04) — fetch rag_status and apply RAG-grounded"
    marker_idx = AGENT_SOURCE.index(marker)
    expansion_idx = AGENT_SOURCE.index("self._apply_rag_query_expansion(", marker_idx)
    queries_idx = AGENT_SOURCE.index(
        "resolved_queries = list(queries or queries_from_land_plan(resolved_plan)",
        marker_idx,
    )
    assert expansion_idx < queries_idx, (
        "RAG expansion must run before the maps-sweep query list is finalized"
    )


def test_registry_payload_emits_rag_status() -> None:
    """The registry payload must always include the `rag_status` block."""
    assert '"rag_status": rag_status if isinstance(rag_status, dict)' in AGENT_SOURCE


def test_rag_status_fallback_block_is_complete() -> None:
    """Even when rag_status fails to materialize, the agent emits a documented
    fallback block. All required keys must be present."""
    required_keys = (
        "ingest_status",
        "degradation",
        "doc_count",
        "sources",
        "embedding_model",
        "index_hash",
        "ingested_at",
        "mode",
    )
    # The fallback block lives inside the payload assignment.
    fallback_start = AGENT_SOURCE.index('"rag_status not produced by sweep"')
    fallback_block = AGENT_SOURCE[fallback_start - 200 : fallback_start + 400]
    for key in required_keys:
        assert f'"{key}"' in fallback_block, (
            f"rag_status fallback block missing {key!r}"
        )


def test_phase_1_location_identity_contract_preserved() -> None:
    """No Phase-1 code path was removed."""
    assert "build_location_identity_from_listing(" in AGENT_SOURCE
    assert "completeness_gate_passes(identity)" in AGENT_SOURCE
    assert '"location_identity": identity.to_serializable()' in AGENT_SOURCE
    assert '"completeness_gate_rejected": gate_rejections' in AGENT_SOURCE


def test_phase_0_cognitive_circuit_breaker_contract_preserved() -> None:
    """The failure_payload still carries the Phase-0 contract keys."""
    for required_literal in (
        '"status": "failed"',
        '"cognitive_failure": True',
        '"error": "COGNITIVE_API_UNAVAILABLE"',
    ):
        assert required_literal in AGENT_SOURCE
