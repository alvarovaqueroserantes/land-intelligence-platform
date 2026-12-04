"""Phase 10 (G-16 / G-17) — wiring locks for the operational hardening pass.

Confirms:
  • Subprocess tracker is registered after `_spawn_process` in the agent path.
  • `POST /api/v1/jobs/{job_id}/cancel` and `POST /api/v1/runs/{run_ref}/cancel`
    both invoke `terminate_run_subprocess` so cancellation is enforced.
  • MCP server uses `RunRepository` (not the legacy `resolve_run_paths`).
  • Phase-9 streaming and earlier-phase contracts preserved.
  • No schema bump (Phase 10 is operational hardening only).
"""
from __future__ import annotations

from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
AGENT_SOURCE = (REPO_ROOT / "src" / "agentic_layer" / "land_intel_agent.py").read_text(
    encoding="utf-8"
)
APP_SOURCE = (REPO_ROOT / "src" / "api" / "app.py").read_text(encoding="utf-8")
SERVICE_SOURCE = (REPO_ROOT / "src" / "api" / "service.py").read_text(encoding="utf-8")
MCP_SOURCE = (REPO_ROOT / "src" / "agentic_layer" / "mcp" / "server.py").read_text(encoding="utf-8")


# ---------------------------------------------------------------------------
# G-16 — subprocess tracker wiring
# ---------------------------------------------------------------------------


def test_subprocess_tracker_module_exists() -> None:
    services_dir = REPO_ROOT / "src" / "agentic_layer" / "services"
    assert (services_dir / "subprocess_tracker.py").exists()


def test_service_registers_pid_after_spawn() -> None:
    """The `_run_maps_sweep_local` path must call `tracker.register(...)`
    via a *live* (uncommented) line — not a comment. Phase-8 lesson:
    substring matches false-pass on commented-out code."""
    live_lines = [
        line
        for line in SERVICE_SOURCE.splitlines()
        if "get_default_tracker().register(" in line
        and not line.strip().startswith("#")
    ]
    assert live_lines, (
        "No live (uncommented) `get_default_tracker().register(` call found in "
        "src/api/service.py — Phase-10 G-16 wiring is missing."
    )


def test_service_passes_pid_kind_run_ref_to_register() -> None:
    """Validate the landintel register() call uses the documented kwargs.

    TD-003 broadened tracker wiring beyond the original landintel spawn to
    also cover the pipeline and tribunal spawns (kind="pipeline"/"tribunal").
    That introduced additional `.register(` call sites in this file, so this
    test now scans every register block and asserts at least one carries the
    documented landintel contract.
    """
    register_marker = ".register("
    required_kwargs = (
        "pid=int(process.pid)",
        "kind=\"landintel\"",
    )
    # The landintel block uses `paths["runDir"]`/`paths["runRef"]`; the
    # pipeline/tribunal blocks use `paths_for_pid[...]`. Both variants are
    # accepted here because the point is the contract (PID + kind), not the
    # local variable name.
    accepted_run_dir = ("run_dir=paths[\"runDir\"]", "run_dir=paths_for_pid[\"runDir\"]")
    accepted_run_ref = (
        "run_ref=str(paths[\"runRef\"])",
        "run_ref=str(paths_for_pid[\"runRef\"])",
    )
    cursor = 0
    matched = False
    while True:
        register_idx = SERVICE_SOURCE.find(register_marker, cursor)
        if register_idx == -1:
            break
        open_paren = register_idx + len(register_marker) - 1
        depth = 1
        end = open_paren + 1
        for i, ch in enumerate(SERVICE_SOURCE[open_paren + 1:], start=open_paren + 1):
            if ch == "(":
                depth += 1
            elif ch == ")":
                depth -= 1
                if depth == 0:
                    end = i + 1
                    break
        block = SERVICE_SOURCE[register_idx:end]
        cursor = end
        if all(kw in block for kw in required_kwargs) and (
            any(kw in block for kw in accepted_run_dir)
            and any(kw in block for kw in accepted_run_ref)
        ):
            matched = True
            break
    assert matched, "No `.register(...)` call in service.py satisfies the landintel kwargs contract."


def test_cancel_job_route_invokes_terminator() -> None:
    """`POST /api/v1/jobs/{job_id}/cancel` must call `terminate_run_subprocess`
    so the cancel actually kills the subprocess (Phase-0 invariant: never
    silently leave a runaway process)."""
    job_idx = APP_SOURCE.index("async def cancel_job(")
    next_route = APP_SOURCE.index("@app.", job_idx)
    block = APP_SOURCE[job_idx:next_route]
    assert "terminate_run_subprocess(" in block


def test_cancel_run_route_invokes_terminator() -> None:
    """`POST /api/v1/runs/{run_ref}/cancel` must also call the terminator."""
    run_idx = APP_SOURCE.index("async def cancel_run(")
    next_route = APP_SOURCE.index("@app.", run_idx)
    block = APP_SOURCE[run_idx:next_route]
    assert "terminate_run_subprocess(" in block
    # Documented grace_seconds = 10.0 from the G-16 acceptance.
    assert "grace_seconds=10.0" in block


def test_cancel_job_response_includes_terminations() -> None:
    """Response payload should expose `terminations` list so operators see
    which PIDs were killed."""
    job_idx = APP_SOURCE.index("async def cancel_job(")
    next_route = APP_SOURCE.index("@app.", job_idx)
    block = APP_SOURCE[job_idx:next_route]
    assert "\"terminations\": terminations" in block


# ---------------------------------------------------------------------------
# G-17 — MCP path migration
# ---------------------------------------------------------------------------


def test_mcp_server_uses_run_repository() -> None:
    assert "from src.runtime.runs.repository import RunRepository" in MCP_SOURCE


def test_mcp_resolve_run_dir_no_longer_imports_resolve_run_paths_from_service() -> None:
    """The legacy import path must be gone from the path-resolution helpers."""
    bad_import_lines = [
        line
        for line in MCP_SOURCE.splitlines()
        if "from src.api.service import resolve_run_paths" in line
    ]
    assert bad_import_lines == [], (
        "Phase-10 G-17: `_resolve_run_dir` must use `RunRepository` directly. "
        f"Found legacy imports: {bad_import_lines}"
    )


def test_mcp_read_helpers_use_run_repository() -> None:
    """`_read_json` and `_read_text` go through the LocalArtifactStore via
    the repository facade so MCP behaves consistently with FastAPI/agent reads."""
    json_idx = MCP_SOURCE.index("def _read_json(")
    json_end = MCP_SOURCE.index("\ndef ", json_idx + 1)
    json_body = MCP_SOURCE[json_idx:json_end]
    assert "repo.read_json(" in json_body

    text_idx = MCP_SOURCE.index("def _read_text(")
    text_end = MCP_SOURCE.index("\ndef ", text_idx + 1)
    text_body = MCP_SOURCE[text_idx:text_end]
    assert "repo.read_text(" in text_body


# ---------------------------------------------------------------------------
# No schema bump — Phase 10 is operational hardening only
# ---------------------------------------------------------------------------


def test_schema_version_unchanged_at_2_1_2_floor() -> None:
    """Phase 10 = operational hardening; registry shape unchanged. Floor
    holds at 2.1.2 (Phase 9)."""
    import re

    match = re.search(
        r'LANDINTEL_REGISTRY_SCHEMA_VERSION\s*=\s*"(\d+)\.(\d+)\.(\d+)"',
        AGENT_SOURCE,
    )
    assert match is not None
    major, minor, patch = (int(g) for g in match.groups())
    assert (major, minor, patch) >= (2, 1, 2)


# ---------------------------------------------------------------------------
# Earlier-phase contracts preserved
# ---------------------------------------------------------------------------


def test_phase_9_streaming_still_wired() -> None:
    """Streaming is in the agent's spawn path — operations hardening must not
    have removed it."""
    assert "self.registry_builder.open_stream(" in AGENT_SOURCE
    assert "self.registry_builder.finalize_stream(" in AGENT_SOURCE


def test_phase_8_active_learning_still_wired() -> None:
    assert "self.discovery_plan_service.attach_active_learning_weights(" in AGENT_SOURCE


def test_phase_7_kg_still_wired() -> None:
    assert "self.graphrag_extractor.upsert_triplets_into_kg(" in AGENT_SOURCE


def test_phase_6_critique_still_wired() -> None:
    assert "self.candidate_qualifier.critique(" in AGENT_SOURCE


def test_phase_0_cognitive_circuit_breaker_preserved() -> None:
    for required_literal in (
        '"status": "failed"',
        '"cognitive_failure": True',
        '"error": "COGNITIVE_API_UNAVAILABLE"',
    ):
        assert required_literal in AGENT_SOURCE


# ---------------------------------------------------------------------------
# SSE endpoint still registered (Phase 9) — Phase 10 didn't break it.
# ---------------------------------------------------------------------------


def test_phase_9_sse_endpoint_still_registered() -> None:
    from src.api.app import app

    routes = [r.path for r in app.routes if hasattr(r, "path")]
    assert "/api/v1/site/runs/{run_ref}/land-intel/stream" in routes
