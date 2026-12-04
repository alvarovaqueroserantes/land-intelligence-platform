"""Phase 16 (G-23) — wiring locks for asset seasonality.

Confirms:
  • `SeasonalityEstimator` module exists at the documented path.
  • `CandidateQualifier` constructs the estimator in `__init__` and
    exposes it via the `seasonality_estimator` property.
  • The agent invokes `apply_to_all(...)` on a *live* (uncommented) line
    after Phase-14 verification and before Step 3 (KG upsert).
  • The call is wrapped in `try/except` so an estimator failure never
    poisons the run (Phase-0 invariant).
  • Registry payload includes top-level `seasonality_telemetry`.
  • Frontend `DiscoveryCandidate` type carries `demandSeasonality`.
  • `transformCandidateRegistry` extracts the seasonality block on a
    live line.
  • `schema_version` floor unchanged at `3.0.0` (Phase 16 keeps the
    same major version as Phase 14).
  • Earlier-phase contracts preserved.
"""
from __future__ import annotations

import re
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
AGENT_SOURCE = (REPO_ROOT / "src" / "agentic_layer" / "land_intel_agent.py").read_text(
    encoding="utf-8"
)
QUALIFIER_SOURCE = (
    REPO_ROOT / "src" / "agentic_layer" / "services" / "candidate_qualifier.py"
).read_text(encoding="utf-8")
TS_TRANSFORMERS_PATH = REPO_ROOT / "frontend" / "src" / "lib" / "transformers.ts"
TS_TYPES_PATH = REPO_ROOT / "frontend" / "src" / "types" / "dashboard.ts"


# ---------------------------------------------------------------------------
# G-23 — module exists + qualifier owns the estimator
# ---------------------------------------------------------------------------


def test_seasonality_estimator_module_exists() -> None:
    services_dir = REPO_ROOT / "src" / "agentic_layer" / "services"
    assert (services_dir / "seasonality_estimator.py").exists()


def test_estimator_exports_documented_surface() -> None:
    from src.agentic_layer.services import seasonality_estimator as mod

    for name in (
        "ALL_SEASONALITY_METHODS",
        "MONTHLY_INDEX_LENGTH",
        "METHOD_CATEGORY_PRIOR",
        "METHOD_DEFAULT",
        "METHOD_DEGRADED",
        "METHOD_KG_BLENDED",
        "SEASONAL_CATEGORIES",
        "SeasonalityEstimator",
        "SeasonalityTelemetry",
    ):
        assert hasattr(mod, name), f"missing exported symbol: {name}"


def test_qualifier_constructs_seasonality_estimator() -> None:
    """Phase-5b style migration: the estimator lives inside the
    CandidateQualifier facade body and is constructed in __init__."""
    live_lines = [
        line
        for line in QUALIFIER_SOURCE.splitlines()
        if "SeasonalityEstimator(" in line and not line.strip().startswith("#")
    ]
    assert live_lines, (
        "CandidateQualifier must construct a SeasonalityEstimator — "
        "Phase-16 G-23 wiring is missing."
    )


def test_qualifier_exposes_seasonality_estimator_property() -> None:
    from src.agentic_layer.services.candidate_qualifier import CandidateQualifier

    assert isinstance(
        getattr(CandidateQualifier, "seasonality_estimator", None), property
    )


# ---------------------------------------------------------------------------
# G-23 — agent applies the estimator on a LIVE line in the right place
# ---------------------------------------------------------------------------


def test_agent_calls_apply_to_all_on_live_line() -> None:
    """Phase-8 / Phase-10 lesson: substring matches false-pass on
    commented code. The estimator call must be on at least one
    uncommented line."""
    live_lines = [
        line
        for line in AGENT_SOURCE.splitlines()
        if "seasonality_estimator.apply_to_all(" in line
        and not line.strip().startswith("#")
    ]
    assert live_lines, (
        "No live `seasonality_estimator.apply_to_all(` call found in the "
        "agent — Phase-16 G-23 wiring is missing."
    )


def test_seasonality_runs_after_verifier() -> None:
    """The seasonality estimator runs AFTER Phase-14 verification so
    top-N candidates carry both `verification` and `demand_seasonality`
    in the final registry payload."""
    verify_idx = AGENT_SOURCE.index(".facility_verifier.verify_top_n(")
    seasonality_idx = AGENT_SOURCE.index(".seasonality_estimator.apply_to_all(")
    assert verify_idx < seasonality_idx, (
        "Seasonality must run AFTER Phase-14 verifier."
    )


def test_seasonality_runs_before_kg_upsert() -> None:
    """The estimator must run before Step 3 / KG upsert so the
    persistent KG can (in a future phase) ingest seasonality
    observations for cross-run blending."""
    seasonality_idx = AGENT_SOURCE.index(".seasonality_estimator.apply_to_all(")
    kg_marker = "self.graphrag_extractor.upsert_triplets_into_kg("
    if kg_marker in AGENT_SOURCE:
        kg_idx = AGENT_SOURCE.index(kg_marker)
        assert seasonality_idx < kg_idx, (
            "Seasonality must run BEFORE KG upsert."
        )


def test_estimator_call_wrapped_in_try_except() -> None:
    """A seasonality failure must not propagate. Phase-0 invariant."""
    seasonality_idx = AGENT_SOURCE.index(".seasonality_estimator.apply_to_all(")
    pre = AGENT_SOURCE[:seasonality_idx]
    last_try = pre.rfind("try:")
    assert last_try != -1, (
        "seasonality_estimator.apply_to_all() not inside try/except."
    )
    post = AGENT_SOURCE[seasonality_idx:]
    next_except = post.find("except Exception")
    assert next_except != -1


# ---------------------------------------------------------------------------
# G-23 — registry payload carries seasonality_telemetry
# ---------------------------------------------------------------------------


def test_registry_payload_includes_seasonality_telemetry() -> None:
    assert '"seasonality_telemetry":' in AGENT_SOURCE
    assert "seasonality_estimator.telemetry.to_dict()" in AGENT_SOURCE


# ---------------------------------------------------------------------------
# Frontend wiring
# ---------------------------------------------------------------------------

# Obsolete wiring locks removed: test_dashboard_types_declare_seasonality_profile,
# test_transformer_extracts_seasonality_profile_on_live_line, and
# test_transformer_coerces_unknown_seasonality_method guarded frontend modules
# (frontend/src/types/dashboard.ts, frontend/src/lib/transformers.ts) removed in the
# /swarm cockpit rebrand (commit 09654e10).


# ---------------------------------------------------------------------------
# No schema bump — Phase 16 shares 3.0.0 with Phase 14
# ---------------------------------------------------------------------------


def test_schema_version_unchanged_at_3_0_0_floor() -> None:
    match = re.search(
        r'LANDINTEL_REGISTRY_SCHEMA_VERSION\s*=\s*"(\d+)\.(\d+)\.(\d+)"',
        AGENT_SOURCE,
    )
    assert match is not None
    major, minor, patch = (int(g) for g in match.groups())
    assert (major, minor, patch) >= (3, 0, 0)


# ---------------------------------------------------------------------------
# Earlier-phase contracts preserved
# ---------------------------------------------------------------------------


def test_phase_7_kg_hints_still_wired() -> None:
    assert "self.discovery_plan_service.attach_kg_hints(" in AGENT_SOURCE


def test_phase_8_active_learning_still_wired() -> None:
    assert "self.discovery_plan_service.attach_active_learning_weights(" in AGENT_SOURCE


def test_phase_9_streaming_still_wired() -> None:
    assert "self.registry_builder.open_stream(" in AGENT_SOURCE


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


def test_phase_14_verifier_still_wired() -> None:
    live_lines = [
        line
        for line in AGENT_SOURCE.splitlines()
        if "facility_verifier.verify_top_n(" in line
        and not line.strip().startswith("#")
    ]
    assert live_lines


def test_phase_15_entity_resolver_still_present() -> None:
    services_dir = REPO_ROOT / "src" / "agentic_layer" / "services"
    assert (services_dir / "entity_resolver.py").exists()


def test_phase_0_cognitive_circuit_breaker_preserved() -> None:
    for required_literal in (
        '"status": "failed"',
        '"cognitive_failure": True',
        '"error": "COGNITIVE_API_UNAVAILABLE"',
    ):
        assert required_literal in AGENT_SOURCE
