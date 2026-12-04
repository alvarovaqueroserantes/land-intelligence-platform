"""Phase 14 (G-21) — wiring locks for satellite/VLM facility verification.

Confirms:
  • `FacilityVerifier` module exists at the documented path.
  • The agent constructs `self.facility_verifier` in `__init__`.
  • The agent invokes `verify_top_n(...)` on a *live* (uncommented) line
    after the safety-ceiling trim and before Step 3.
  • The verification call is wrapped in `try/except` so a failure never
    poisons the run (Phase-0 Cognitive Circuit Breaker invariant).
  • Registry payload includes `verification_telemetry`.
  • `schema_version` floor bumps to `3.0.0`.
  • Both consumer KNOWN_SCHEMA_VERSIONS lists (Python + TS) include `3.0.0`.
  • CI guard accepts the new schema.
  • Earlier-phase contracts preserved.
"""
from __future__ import annotations

import re
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
AGENT_SOURCE = (REPO_ROOT / "src" / "agentic_layer" / "land_intel_agent.py").read_text(
    encoding="utf-8"
)
VALIDATOR_SOURCE = (
    REPO_ROOT / "src" / "agentic_layer" / "services" / "schema_version_validator.py"
).read_text(encoding="utf-8")
TS_VALIDATOR_PATH = REPO_ROOT / "frontend" / "src" / "lib" / "schemaVersion.ts"
TS_TRANSFORMERS_PATH = REPO_ROOT / "frontend" / "src" / "lib" / "transformers.ts"
TS_TYPES_PATH = REPO_ROOT / "frontend" / "src" / "types" / "dashboard.ts"


# ---------------------------------------------------------------------------
# G-21 — verifier module + agent attribute
# ---------------------------------------------------------------------------


def test_facility_verifier_module_exists() -> None:
    services_dir = REPO_ROOT / "src" / "agentic_layer" / "services"
    assert (services_dir / "facility_verifier.py").exists()


def test_facility_verifier_exports_documented_surface() -> None:
    from src.agentic_layer.services import facility_verifier as mod

    for name in (
        "FacilityVerifier",
        "SatelliteImage",
        "SatelliteImageFetcher",
        "VLMDetection",
        "VLMDetector",
        "VerifierTelemetry",
        "ALL_SATELLITE_MATCH_LABELS",
        "DEFAULT_TOP_N",
        "select_top_n_indices",
    ):
        assert hasattr(mod, name), f"missing exported symbol: {name}"


def test_agent_init_constructs_facility_verifier() -> None:
    """The agent must hold `self.facility_verifier` so downstream wiring
    sites and tests can introspect / inject."""
    live_lines = [
        line
        for line in AGENT_SOURCE.splitlines()
        if "self.facility_verifier" in line
        and not line.strip().startswith("#")
    ]
    assert live_lines, (
        "Agent must construct `self.facility_verifier` in __init__ — "
        "Phase-14 G-21 wiring is missing."
    )


# ---------------------------------------------------------------------------
# G-21 — agent calls verify_top_n on a LIVE line, wrapped in try/except
# ---------------------------------------------------------------------------


def test_agent_calls_verify_top_n_live() -> None:
    """Phase-8 / Phase-10 lesson: substring matches false-pass on
    commented-out code. The verifier call must be on at least one
    uncommented line."""
    live_lines = [
        line
        for line in AGENT_SOURCE.splitlines()
        if "facility_verifier.verify_top_n(" in line
        and not line.strip().startswith("#")
    ]
    assert live_lines, (
        "No live `facility_verifier.verify_top_n(` call found in the agent — "
        "Phase-14 G-21 wiring is missing."
    )


def test_verify_top_n_runs_after_safety_ceiling() -> None:
    """The verifier must run on the post-safety-ceiling list, not the
    pre-ceiling list — otherwise a 1000-candidate sweep would attempt to
    verify all 1000 and (in production) blow the satellite quota."""
    ceiling_idx = AGENT_SOURCE.index("combined_candidates[:self.safety_ceiling]")
    verify_idx = AGENT_SOURCE.index(".facility_verifier.verify_top_n(")
    assert ceiling_idx < verify_idx, (
        "facility_verifier.verify_top_n() must run AFTER the safety-ceiling "
        "trim so the verifier never looks at an over-large candidate list."
    )


def test_verify_top_n_runs_before_kg_upsert() -> None:
    """The verifier runs before Step 3 / KG upsert so the persistent KG
    can incorporate verification outcomes (a future phase may extend the
    KG schema with a `verified` predicate)."""
    verify_idx = AGENT_SOURCE.index(".facility_verifier.verify_top_n(")
    kg_marker = "self.graphrag_extractor.upsert_triplets_into_kg("
    if kg_marker in AGENT_SOURCE:
        kg_idx = AGENT_SOURCE.index(kg_marker)
        assert verify_idx < kg_idx, (
            "verify_top_n must run before KG upsert — verification outcomes "
            "should be in scope for the KG."
        )


def test_verify_call_is_wrapped_in_try_except() -> None:
    """A verifier failure must not propagate. The Phase-0 Cognitive
    Circuit Breaker invariant requires that *only* COGNITIVE_API_UNAVAILABLE
    aborts a run; everything else degrades silently."""
    verify_idx = AGENT_SOURCE.index(".facility_verifier.verify_top_n(")
    pre = AGENT_SOURCE[:verify_idx]
    last_try = pre.rfind("try:")
    assert last_try != -1, (
        "facility_verifier.verify_top_n() not inside a try/except — "
        "verifier failure could poison the run."
    )
    post = AGENT_SOURCE[verify_idx:]
    next_except = post.find("except Exception")
    assert next_except != -1, (
        "Phase-14 verify call must be wrapped by `except Exception` so "
        "transient failures do not propagate."
    )


# ---------------------------------------------------------------------------
# G-21 — registry payload carries verification_telemetry
# ---------------------------------------------------------------------------


def test_registry_payload_includes_verification_telemetry() -> None:
    assert '"verification_telemetry":' in AGENT_SOURCE


# ---------------------------------------------------------------------------
# Schema bump to 3.0.0
# ---------------------------------------------------------------------------


def test_schema_version_at_or_above_3_0_0_floor() -> None:
    match = re.search(
        r'LANDINTEL_REGISTRY_SCHEMA_VERSION\s*=\s*"(\d+)\.(\d+)\.(\d+)"',
        AGENT_SOURCE,
    )
    assert match is not None
    major, minor, patch = (int(g) for g in match.groups())
    assert (major, minor, patch) >= (3, 0, 0), (
        f"schema_version regressed to {major}.{minor}.{patch}; "
        f"Phase 14 floor is 3.0.0"
    )


def test_python_known_versions_includes_3_0_0() -> None:
    assert '"3.0.0"' in VALIDATOR_SOURCE


# Obsolete wiring locks removed: test_ts_known_versions_includes_3_0_0,
# test_ci_guard_passes_on_current_tree, test_dashboard_types_declare_verification_block,
# test_transformer_extracts_verification_block, and
# test_transformer_coerces_unknown_satellite_match_label guarded frontend modules
# (frontend/src/lib/schemaVersion.ts — also scanned by the CI-guard script —
# frontend/src/types/dashboard.ts, frontend/src/lib/transformers.ts) removed in the
# /swarm cockpit rebrand (commit 09654e10).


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


def test_phase_13_validator_module_still_present() -> None:
    services_dir = REPO_ROOT / "src" / "agentic_layer" / "services"
    assert (services_dir / "schema_version_validator.py").exists()


def test_phase_0_cognitive_circuit_breaker_preserved() -> None:
    for required_literal in (
        '"status": "failed"',
        '"cognitive_failure": True',
        '"error": "COGNITIVE_API_UNAVAILABLE"',
    ):
        assert required_literal in AGENT_SOURCE
