"""Phase 15 (G-22) — wiring locks for cross-run entity resolution.

Confirms:
  • `EntityResolver` + `EntityOverrideStore` modules exist.
  • `GraphRAGExtractor` constructs an `EntityResolver` in `__init__` and
    exposes it via `entity_resolver` + `entity_override_store` properties.
  • `KGUpserter` accepts an entity resolver and routes
    `_build_entity_for_name` through `_apply_resolver(...)` on a *live*
    (uncommented) line.
  • The agent's registry payload carries
    `kg_telemetry.entity_resolution.{resolutions,method_counts}`.
  • Three FastAPI routes exist:
      POST  /api/v1/land-intel/entity-override
      GET   /api/v1/land-intel/entity-overrides
      DELETE/api/v1/land-intel/entity-override
  • POST round-trips: an upsert with a stored override → subsequent
    resolver call returns the override target.
  • `schema_version` floor unchanged at `3.0.0` (Phase 15 = no schema bump).
  • Earlier-phase contracts preserved.
"""
from __future__ import annotations

import re
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
AGENT_SOURCE = (REPO_ROOT / "src" / "agentic_layer" / "land_intel_agent.py").read_text(
    encoding="utf-8"
)
EXTRACTOR_SOURCE = (
    REPO_ROOT / "src" / "agentic_layer" / "services" / "graphrag_extractor.py"
).read_text(encoding="utf-8")
KG_STORE_SOURCE = (
    REPO_ROOT / "src" / "agentic_layer" / "services" / "kg_store.py"
).read_text(encoding="utf-8")
APP_SOURCE = (REPO_ROOT / "src" / "api" / "app.py").read_text(encoding="utf-8")


# ---------------------------------------------------------------------------
# Modules exist
# ---------------------------------------------------------------------------


def test_entity_resolver_module_exists() -> None:
    services_dir = REPO_ROOT / "src" / "agentic_layer" / "services"
    assert (services_dir / "entity_resolver.py").exists()


def test_resolver_exports_documented_surface() -> None:
    from src.agentic_layer.services import entity_resolver as mod

    for name in (
        "ALL_RESOLUTION_METHODS",
        "DEFAULT_COSINE_THRESHOLD",
        "EmbeddingProvider",
        "EntityOverride",
        "EntityOverrideStore",
        "EntityResolver",
        "LLMDisambiguator",
        "METHOD_DETERMINISTIC",
        "METHOD_EMBEDDING",
        "METHOD_FRESH",
        "METHOD_LLM",
        "METHOD_OVERRIDE",
        "ResolutionResult",
        "ResolverTelemetry",
    ):
        assert hasattr(mod, name), f"missing exported symbol: {name}"


# ---------------------------------------------------------------------------
# GraphRAGExtractor wires the resolver
# ---------------------------------------------------------------------------


def test_extractor_constructs_entity_resolver() -> None:
    """Phase-5b style migration: the resolver lives inside the
    GraphRAGExtractor facade body and is constructed in __init__."""
    live_lines = [
        line
        for line in EXTRACTOR_SOURCE.splitlines()
        if "EntityResolver(" in line and not line.strip().startswith("#")
    ]
    assert live_lines, (
        "GraphRAGExtractor must construct an EntityResolver — Phase-15 "
        "G-22 wiring is missing."
    )


def test_extractor_exposes_entity_resolver_property() -> None:
    from src.agentic_layer.services.graphrag_extractor import GraphRAGExtractor

    assert isinstance(
        getattr(GraphRAGExtractor, "entity_resolver", None), property
    ), "GraphRAGExtractor must expose `entity_resolver` property"
    assert isinstance(
        getattr(GraphRAGExtractor, "entity_override_store", None), property
    ), "GraphRAGExtractor must expose `entity_override_store` property"


def test_extractor_passes_resolver_to_upserter() -> None:
    """The upserter is the actual call site for entity-id derivation;
    the resolver must reach it via `set_entity_resolver(...)`."""
    live_lines = [
        line
        for line in EXTRACTOR_SOURCE.splitlines()
        if "set_entity_resolver(" in line and not line.strip().startswith("#")
    ]
    assert live_lines


# ---------------------------------------------------------------------------
# KGUpserter routes through the resolver
# ---------------------------------------------------------------------------


def test_upserter_has_set_entity_resolver_method() -> None:
    from src.agentic_layer.services.kg_store import KGUpserter

    assert callable(getattr(KGUpserter, "set_entity_resolver", None))


def test_upserter_calls_apply_resolver_on_live_line() -> None:
    """`_build_entity_for_name` must be followed by `_apply_resolver`
    for both subject and object entities — Phase-15 G-22 routes entity-id
    derivation through the resolver before upsert."""
    live_lines = [
        line
        for line in KG_STORE_SOURCE.splitlines()
        if "_apply_resolver(" in line and not line.strip().startswith("#")
    ]
    # At least 2 live calls (subject + object) plus the method definition.
    assert len(live_lines) >= 3, (
        f"expected ≥ 3 live `_apply_resolver(` lines (subject, object, def), "
        f"found {len(live_lines)}"
    )


def test_upserter_resolver_path_handles_failure() -> None:
    """The `_apply_resolver` helper must be wrapped in a defensive
    try/except so a resolver failure falls back to the deterministic
    entity (Phase-0 invariant). Locked by the helper's text."""
    apply_idx = KG_STORE_SOURCE.index("def _apply_resolver(")
    next_def = KG_STORE_SOURCE.find("\n    def ", apply_idx + 1)
    next_staticmethod = KG_STORE_SOURCE.find("\n    @staticmethod", apply_idx + 1)
    end_candidates = [x for x in (next_def, next_staticmethod) if x != -1]
    end = min(end_candidates) if end_candidates else len(KG_STORE_SOURCE)
    body = KG_STORE_SOURCE[apply_idx:end]
    assert "except Exception" in body
    assert "return entity" in body, (
        "`_apply_resolver` must `return entity` on failure (deterministic floor)."
    )


# ---------------------------------------------------------------------------
# Agent registry payload carries entity-resolution telemetry
# ---------------------------------------------------------------------------


def test_registry_payload_includes_entity_resolution_telemetry() -> None:
    assert '"entity_resolution":' in AGENT_SOURCE
    assert "entity_resolver.telemetry.to_dict()" in AGENT_SOURCE


# ---------------------------------------------------------------------------
# FastAPI routes
# ---------------------------------------------------------------------------


def test_entity_override_routes_registered() -> None:
    from src.api.app import app

    paths = [r.path for r in app.routes if hasattr(r, "path")]
    assert "/api/v1/land-intel/entity-override" in paths
    assert "/api/v1/land-intel/entity-overrides" in paths


def test_post_route_calls_override_store_upsert_live() -> None:
    live_lines = [
        line
        for line in APP_SOURCE.splitlines()
        if "store.upsert(" in line and not line.strip().startswith("#")
    ]
    # At least the upsert_entity_override route body must have an active
    # call.
    assert any("store.upsert(" in line for line in live_lines)


def test_post_route_returns_persisted_override(tmp_path) -> None:
    """End-to-end: POST → store on disk → resolver reads the override
    on the next resolve call → returns the override target id."""
    from fastapi.testclient import TestClient

    from src.agentic_layer.services.entity_resolver import (
        EntityOverrideStore,
        EntityResolver,
    )
    from src.agentic_layer.services.kg_store import KGStore

    # Redirect the override store to a tmp file so we don't touch the
    # canonical `cache/kg_overrides/v1.json`.
    import src.api.app as app_module

    canonical_store = EntityOverrideStore(path=tmp_path / "overrides.json")
    app_module._get_entity_override_store = lambda: canonical_store

    client = TestClient(app_module.app)
    response = client.post(
        "/api/v1/land-intel/entity-override",
        json={
            "countryIso2": "MY",
            "queryName": "Peer B Holdings",
            "targetEntityId": "ent-ecoworld-canonical",
            "operator": "alvaro",
            "reason": "merge directive",
        },
    )
    assert response.status_code == 200
    payload = response.json()
    assert payload["status"] == "ok"
    assert payload["override"]["target_entity_id"] == "ent-ecoworld-canonical"

    # Now use the same store with a fresh resolver and confirm the
    # override is honored.
    kg = KGStore(store_path=tmp_path / "kg_v1.json")
    resolver = EntityResolver(kg_store=kg, override_store=canonical_store)
    result = resolver.resolve(canonical_name="Peer B Holdings", country_iso2="MY")
    assert result.method == "override"
    assert result.entity_id == "ent-ecoworld-canonical"


def test_list_route_returns_overrides(tmp_path) -> None:
    from fastapi.testclient import TestClient

    from src.agentic_layer.services.entity_resolver import EntityOverrideStore

    import src.api.app as app_module

    canonical_store = EntityOverrideStore(path=tmp_path / "overrides.json")
    canonical_store.upsert(
        country_iso2="MY",
        query_name="Test Co",
        target_entity_id="ent-test",
        operator="alvaro",
        reason="",
    )
    app_module._get_entity_override_store = lambda: canonical_store

    client = TestClient(app_module.app)
    response = client.get("/api/v1/land-intel/entity-overrides")
    assert response.status_code == 200
    payload = response.json()
    assert len(payload["overrides"]) == 1
    assert payload["overrides"][0]["target_entity_id"] == "ent-test"


def test_delete_route_removes_override(tmp_path) -> None:
    from fastapi.testclient import TestClient

    from src.agentic_layer.services.entity_resolver import EntityOverrideStore

    import src.api.app as app_module

    canonical_store = EntityOverrideStore(path=tmp_path / "overrides.json")
    canonical_store.upsert(
        country_iso2="MY",
        query_name="Test Co",
        target_entity_id="ent-test",
        operator="alvaro",
        reason="",
    )
    app_module._get_entity_override_store = lambda: canonical_store

    client = TestClient(app_module.app)
    response = client.request(
        "DELETE",
        "/api/v1/land-intel/entity-override",
        json={"countryIso2": "MY", "queryName": "Test Co"},
    )
    assert response.status_code == 200
    payload = response.json()
    assert payload["status"] == "removed"
    assert canonical_store.all() == []


# ---------------------------------------------------------------------------
# No schema bump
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
    assert "self.registry_builder.finalize_stream(" in AGENT_SOURCE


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


def test_phase_0_cognitive_circuit_breaker_preserved() -> None:
    for required_literal in (
        '"status": "failed"',
        '"cognitive_failure": True',
        '"error": "COGNITIVE_API_UNAVAILABLE"',
    ):
        assert required_literal in AGENT_SOURCE
