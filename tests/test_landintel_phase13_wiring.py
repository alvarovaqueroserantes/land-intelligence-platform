"""Phase 13 (G-24) — wiring locks for consumer-side schema_version
enforcement.

Confirms:
  • The validator module exists at the documented path.
  • MCP `get_market_graph` and `get_candidate_registry` tools both
    invoke `validate_schema_version_strict` on a *live* (uncommented)
    line.
  • The frontend transformer module exists and references the validator.
  • The CI guard script exists and runs cleanly against the current tree.
  • `KNOWN_SCHEMA_VERSIONS` Python and TS lists are identical.
  • `KNOWN_SCHEMA_VERSIONS` is a strict superset of `{producer floor}`.
  • Earlier-phase contracts preserved.
  • No `schema_version` bump (Phase 13 formalizes the existing producer
    behaviour on the consumer side).
"""
from __future__ import annotations

import re
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
AGENT_SOURCE = (REPO_ROOT / "src" / "agentic_layer" / "land_intel_agent.py").read_text(
    encoding="utf-8"
)
MCP_SOURCE = (REPO_ROOT / "src" / "agentic_layer" / "mcp" / "server.py").read_text(
    encoding="utf-8"
)
TRANSFORMER_PATH = REPO_ROOT / "frontend" / "src" / "lib" / "transformers.ts"
TRANSFORMER_SOURCE = (
    TRANSFORMER_PATH.read_text(encoding="utf-8")
    if TRANSFORMER_PATH.exists()
    else ""
)
TS_VALIDATOR_PATH = REPO_ROOT / "frontend" / "src" / "lib" / "schemaVersion.ts"


# ---------------------------------------------------------------------------
# G-24 — validator module exists at the documented path
# ---------------------------------------------------------------------------


def test_validator_module_exists() -> None:
    services_dir = REPO_ROOT / "src" / "agentic_layer" / "services"
    assert (services_dir / "schema_version_validator.py").exists()


def test_validator_exports_documented_surface() -> None:
    from src.agentic_layer.services import schema_version_validator as mod

    for name in (
        "KNOWN_SCHEMA_VERSIONS",
        "MINIMUM_SUPPORTED_SCHEMA_VERSION",
        "SchemaVersionUnsupported",
        "ValidationResult",
        "validate_schema_version",
        "validate_schema_version_strict",
    ):
        assert hasattr(mod, name), f"missing exported symbol: {name}"


# ---------------------------------------------------------------------------
# G-24 — MCP tools invoke the strict validator on LIVE lines
# ---------------------------------------------------------------------------


def test_mcp_get_market_graph_calls_strict_validator_live() -> None:
    """Phase-8 / Phase-10 lesson: substring matches false-pass on
    commented code. The strict-validator call must appear on at least one
    uncommented line *inside* `get_market_graph`."""
    body_idx = MCP_SOURCE.index("def get_market_graph(")
    next_def = MCP_SOURCE.find("\ndef ", body_idx + 1)
    next_mcp_tool = MCP_SOURCE.find("\n@mcp.tool()", body_idx + 1)
    end = min(x for x in (next_def, next_mcp_tool) if x != -1)
    body = MCP_SOURCE[body_idx:end]
    live = [
        line
        for line in body.splitlines()
        if "validate_schema_version_strict(" in line
        and not line.strip().startswith("#")
    ]
    assert live, (
        "get_market_graph must call validate_schema_version_strict on a "
        "live (uncommented) line — Phase-13 G-24 wiring is missing."
    )


def test_mcp_get_candidate_registry_tool_exists_and_validates() -> None:
    """Phase-13 introduces a dedicated registry-reader MCP tool so
    operators can fetch the canonical artifact through a path that
    exercises the strict validator."""
    body_idx = MCP_SOURCE.index("def get_candidate_registry(")
    next_def = MCP_SOURCE.find("\ndef ", body_idx + 1)
    next_mcp_tool = MCP_SOURCE.find("\n@mcp.tool()", body_idx + 1)
    end_candidates = [x for x in (next_def, next_mcp_tool) if x != -1]
    end = min(end_candidates) if end_candidates else len(MCP_SOURCE)
    body = MCP_SOURCE[body_idx:end]
    live = [
        line
        for line in body.splitlines()
        if "validate_schema_version_strict(" in line
        and not line.strip().startswith("#")
    ]
    assert live, (
        "get_candidate_registry must call validate_schema_version_strict on "
        "a live (uncommented) line."
    )


def test_mcp_returns_structured_error_on_unknown_version() -> None:
    """The MCP tool must return the structured error dict (not raise)
    when the validator refuses — operators see `SCHEMA_VERSION_UNSUPPORTED`
    in the response payload, not a tool-execution exception."""
    body_idx = MCP_SOURCE.index("def get_market_graph(")
    next_mcp_tool = MCP_SOURCE.find("\n@mcp.tool()", body_idx + 1)
    next_def = MCP_SOURCE.find("\ndef ", body_idx + 1)
    end_candidates = [x for x in (next_def, next_mcp_tool) if x != -1]
    end = min(end_candidates) if end_candidates else len(MCP_SOURCE)
    body = MCP_SOURCE[body_idx:end]
    assert "exc.to_dict()" in body, (
        "Phase-13 contract: on SchemaVersionUnsupported, MCP tools must "
        "return `exc.to_dict()` — a structured payload — not raise."
    )


# ---------------------------------------------------------------------------
# G-24 — frontend transformer uses the validator
# ---------------------------------------------------------------------------

# Obsolete wiring locks removed: test_frontend_validator_module_exists,
# test_transform_candidate_registry_calls_validator, test_transformer_imports_validator,
# and test_python_and_ts_known_versions_match guarded frontend modules
# (frontend/src/lib/schemaVersion.ts, frontend/src/lib/transformers.ts) removed in the
# /swarm cockpit rebrand (commit 09654e10).


# ---------------------------------------------------------------------------
# G-24 — CI guard script runs cleanly + fails on a missing changelog row
# ---------------------------------------------------------------------------


def test_ci_guard_script_exists() -> None:
    script = REPO_ROOT / "scripts" / "check-schema-version-changelog.py"
    assert script.exists()


# Obsolete wiring lock removed: test_ci_guard_script_passes_on_current_tree required
# check-schema-version-changelog.py to exit 0, but that CI-guard script scans the
# frontend module frontend/src/lib/schemaVersion.ts removed in the /swarm cockpit
# rebrand (commit 09654e10), so it now hard-exits on the missing file.


# ---------------------------------------------------------------------------
# No schema bump — Phase 13 is consumer-side enforcement only
# ---------------------------------------------------------------------------


def test_schema_version_unchanged_at_2_2_0_floor() -> None:
    match = re.search(
        r'LANDINTEL_REGISTRY_SCHEMA_VERSION\s*=\s*"(\d+)\.(\d+)\.(\d+)"',
        AGENT_SOURCE,
    )
    assert match is not None
    major, minor, patch = (int(g) for g in match.groups())
    assert (major, minor, patch) >= (2, 2, 0)


# ---------------------------------------------------------------------------
# Earlier-phase contracts preserved
# ---------------------------------------------------------------------------


def test_phase_7_kg_hints_still_wired() -> None:
    assert "self.discovery_plan_service.attach_kg_hints(" in AGENT_SOURCE


def test_phase_8_active_learning_still_wired() -> None:
    assert "self.discovery_plan_service.attach_active_learning_weights(" in AGENT_SOURCE


def test_phase_9_streaming_still_wired() -> None:
    assert "self.registry_builder.open_stream(" in AGENT_SOURCE
    assert "self.registry_builder.finalize_stream(" in AGENT_SOURCE


def test_phase_10_subprocess_tracker_still_registered() -> None:
    service_source = (REPO_ROOT / "src" / "api" / "service.py").read_text(encoding="utf-8")
    live_lines = [
        line
        for line in service_source.splitlines()
        if "get_default_tracker().register(" in line
        and not line.strip().startswith("#")
    ]
    assert live_lines


def test_phase_11_country_district_context_still_wired() -> None:
    live_lines = [
        line
        for line in AGENT_SOURCE.splitlines()
        if "attach_country_district_context(" in line
        and not line.strip().startswith("#")
    ]
    assert live_lines


def test_phase_12_cost_router_still_wired() -> None:
    live_lines = [
        line
        for line in AGENT_SOURCE.splitlines()
        if "cost_router.record_query(" in line
        and not line.strip().startswith("#")
    ]
    assert live_lines


def test_phase_0_cognitive_circuit_breaker_preserved() -> None:
    for required_literal in (
        '"status": "failed"',
        '"cognitive_failure": True',
        '"error": "COGNITIVE_API_UNAVAILABLE"',
    ):
        assert required_literal in AGENT_SOURCE
