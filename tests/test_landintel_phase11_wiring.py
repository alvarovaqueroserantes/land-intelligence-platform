"""Phase 11 (G-19) — wiring locks for country/district auto-enrichment.

Confirms:
  • `CountryDistrictContextService` module exists in services/.
  • `DiscoveryPlanService` exposes `attach_country_district_context(...)`.
  • The agent calls it via a *live* (uncommented) line, after the Phase-8
    active-learning attach but before the maps sweep.
  • The kwargs are the documented `plan=`, `country_iso2=`, `district=`.
  • `schema_version` floor is bumped to 2.2.0.
  • Earlier-phase contracts preserved (Phase 7 KG, Phase 8 active learning,
    Phase 9 streaming, Phase 10 subprocess termination).
  • Phase-0 Cognitive Circuit Breaker invariant preserved.
"""
from __future__ import annotations

import re
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
AGENT_SOURCE = (REPO_ROOT / "src" / "agentic_layer" / "land_intel_agent.py").read_text(
    encoding="utf-8"
)
SERVICE_SOURCE = (
    REPO_ROOT / "src" / "agentic_layer" / "services" / "discovery_plan_service.py"
).read_text(encoding="utf-8")


# ---------------------------------------------------------------------------
# G-19 — service module + facade method exist
# ---------------------------------------------------------------------------


def test_country_district_context_module_exists() -> None:
    services_dir = REPO_ROOT / "src" / "agentic_layer" / "services"
    assert (services_dir / "country_district_context.py").exists()


def test_discovery_plan_service_has_attach_country_district_context() -> None:
    """The facade body — not just the agent — must own the wiring."""
    from src.agentic_layer.services.discovery_plan_service import DiscoveryPlanService

    assert callable(getattr(DiscoveryPlanService, "attach_country_district_context", None))


def test_discovery_plan_service_has_country_district_context_service_property() -> None:
    """The facade exposes the underlying service so tests + telemetry can
    introspect it without cracking encapsulation."""
    from src.agentic_layer.services.discovery_plan_service import DiscoveryPlanService

    descriptor = getattr(DiscoveryPlanService, "country_district_context_service", None)
    assert isinstance(descriptor, property)


# ---------------------------------------------------------------------------
# G-19 — agent invokes the attach, with the documented kwargs, on a LIVE line.
# ---------------------------------------------------------------------------


def test_agent_calls_attach_country_district_context_live() -> None:
    """Phase-8 / Phase-10 lesson: substring matches false-pass on commented-
    out code. The call must appear on at least one uncommented line."""
    live_lines = [
        line
        for line in AGENT_SOURCE.splitlines()
        if "attach_country_district_context(" in line
        and not line.strip().startswith("#")
    ]
    assert live_lines, (
        "No live (uncommented) `attach_country_district_context(` call found "
        "in src/agentic_layer/land_intel_agent.py — Phase-11 G-19 wiring is missing."
    )


def test_agent_passes_plan_country_iso2_and_district_kwargs() -> None:
    """Anchor the slice at the opening `(` of `.attach_country_district_context(`
    so paren-depth tracking handles nested calls correctly."""
    marker = ".attach_country_district_context("
    idx = AGENT_SOURCE.index(marker)
    open_paren = idx + len(marker) - 1
    depth = 1
    end = open_paren + 1
    for i, ch in enumerate(AGENT_SOURCE[open_paren + 1:], start=open_paren + 1):
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
            if depth == 0:
                end = i + 1
                break
    block = AGENT_SOURCE[idx:end]
    for required_kwarg in ("plan=", "country_iso2=", "district="):
        assert required_kwarg in block, (
            f"attach_country_district_context() missing kwarg: {required_kwarg!r}"
        )


def test_attach_runs_after_active_learning_weights() -> None:
    """Active-learning weights inform query order; country/district context
    is a *plan-level* enrichment that may be consumed downstream. Order:
    KG hints → active learning → country/district context."""
    al_idx = AGENT_SOURCE.index(".attach_active_learning_weights(")
    cd_idx = AGENT_SOURCE.index(".attach_country_district_context(")
    assert al_idx < cd_idx, (
        "Phase-11 attach must run AFTER attach_active_learning_weights so the "
        "plan dict picks up active-learning weights first."
    )


def test_attach_failure_is_caught_and_logged_not_raised() -> None:
    """The Phase-11 attach must be wrapped in try/except so a generator
    failure (LLM down, BrightData down) cannot kill the whole agent run.
    Phase-0 invariant: the cognitive circuit breaker only fires for
    explicit cognitive-API outages — every other path degrades silently."""
    cd_idx = AGENT_SOURCE.index(".attach_country_district_context(")
    # Find the enclosing `try:` and the matching `except` after it.
    pre = AGENT_SOURCE[:cd_idx]
    last_try = pre.rfind("try:")
    assert last_try != -1, "attach_country_district_context() not inside try/except"
    # Look ahead for the except handler.
    post = AGENT_SOURCE[cd_idx:]
    next_except = post.find("except Exception")
    assert next_except != -1, (
        "Phase-11 attach must be wrapped by `except Exception` so transient "
        "failures don't propagate."
    )


# ---------------------------------------------------------------------------
# G-19 — facade body actually delegates to the service (Phase-5b migration).
# ---------------------------------------------------------------------------


def test_discovery_plan_service_delegates_to_country_district_context_service() -> None:
    """The migration must move the real call into the facade body — not just
    a thin wrapper that round-trips back to the agent."""
    body_idx = SERVICE_SOURCE.index("def attach_country_district_context(")
    next_method = SERVICE_SOURCE.find("\n    def ", body_idx + 1)
    method_body = SERVICE_SOURCE[body_idx:next_method if next_method != -1 else None]
    assert "self._country_district_context_service.lookup_or_generate(" in method_body, (
        "attach_country_district_context() must delegate to the underlying "
        "CountryDistrictContextService — Phase-5b migration not complete."
    )


def test_discovery_plan_service_constructs_context_service_at_init() -> None:
    """The service must be constructed in `__init__` with the agent passed in
    so the LLM-backed generator (`hunt_market`) is always reachable."""
    init_idx = SERVICE_SOURCE.index("def __init__(")
    next_method = SERVICE_SOURCE.find("\n    def ", init_idx + 1)
    init_body = SERVICE_SOURCE[init_idx:next_method]
    assert "CountryDistrictContextService(" in init_body or (
        "self._country_district_context_service" in init_body
    )


# ---------------------------------------------------------------------------
# Schema version — floor bumped to 2.2.0
# ---------------------------------------------------------------------------


def test_schema_version_at_or_above_2_2_0_floor() -> None:
    """Phase 11 bumps the registry schema floor to 2.2.0 because every
    registry now embeds a `country_district_context` block sourced from the
    new cache. Later phases may bump higher; the floor must hold."""
    match = re.search(
        r'LANDINTEL_REGISTRY_SCHEMA_VERSION\s*=\s*"(\d+)\.(\d+)\.(\d+)"',
        AGENT_SOURCE,
    )
    assert match is not None
    major, minor, patch = (int(g) for g in match.groups())
    assert (major, minor, patch) >= (2, 2, 0), (
        f"schema_version regressed to {major}.{minor}.{patch}; "
        f"Phase 11 floor is 2.2.0"
    )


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


def test_phase_0_cognitive_circuit_breaker_preserved() -> None:
    for required_literal in (
        '"status": "failed"',
        '"cognitive_failure": True',
        '"error": "COGNITIVE_API_UNAVAILABLE"',
    ):
        assert required_literal in AGENT_SOURCE
