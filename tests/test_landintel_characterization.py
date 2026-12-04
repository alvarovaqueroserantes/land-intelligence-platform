"""Phase 0 characterization harness for the LandIntel discovery agent.

Locks four invariants of the *current* (pre-Phase-1) agent so any drift in later
phases is caught before merge. Tests are deterministic and never hit the network:

  1. Golden-file shape of `04_agentic/maps_candidate_registry.json` for the
     pinned reference run `20260504T091913Z`.
  2. Cognitive Circuit Breaker: the orchestrator halts ALNS on either
     `cognitive_failure: true` or `status == "failed"` markers.
  3. Provider fallback: with no maps API keys set, the cascade collapses to
     Overpass only, and never silently lands on reference inventory.
  4. Fail-loud LLM policy: with no Claude key and `REOS_LLM_FALLBACK_ENABLED`
     unset, no LLM provider is reachable and the documented
     `CognitiveProviderError` contract still holds.

Reference: docs-vault:docs/08-knowledge/wtb/improvement-plan/2026-05-09_sitescout-improvement-plan.md (§13.1) and
docs-vault:docs/08-knowledge/wtb/improvement-plan/2026-05-09_sitescout-implementation-phases.md (§3 Phase 0).
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
PINNED_RUN_REF = "20260504T091913Z"
PINNED_REGISTRY = (
    REPO_ROOT
    / "data"
    / "scenarios"
    / "global_coordinate_anchor"
    / "runs"
    / PINNED_RUN_REF
    / "04_agentic"
    / "maps_candidate_registry.json"
)
BASELINE_PATH = (
    REPO_ROOT
    / "docs"
    / "improvements"
    / "baselines"
    / f"landintel-baseline-{PINNED_RUN_REF}.json"
)
ORCHESTRATOR_FILE = REPO_ROOT / "src" / "pipeline_orchestrator.py"

VOLATILE_TOP_LEVEL_KEYS = {"generated_at", "run_ref"}
VOLATILE_NESTED_KEYS = {
    "generated_at",
    "ingested_at",
    "retrieved_at",
    "captured_at",
    "last_updated_at",
    "timestamp",
}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _normalize(payload: Any) -> Any:
    """Return `payload` with all volatile timestamp-like keys removed.

    This is the single source of truth for "shape stability" — anything that is
    not a timestamp or a run-instance token is treated as part of the contract.
    """
    if isinstance(payload, dict):
        return {
            key: _normalize(value)
            for key, value in payload.items()
            if key not in VOLATILE_NESTED_KEYS
        }
    if isinstance(payload, list):
        return [_normalize(item) for item in payload]
    return payload


def _normalized_top_level(payload: dict[str, Any]) -> dict[str, Any]:
    """Drop volatile top-level identity tokens before hashing."""
    cleaned = {key: value for key, value in payload.items() if key not in VOLATILE_TOP_LEVEL_KEYS}
    return _normalize(cleaned)


def _stable_hash(payload: Any) -> str:
    canonical = json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


def _trips_breaker(registry: dict[str, Any]) -> bool:
    """Replicate the orchestrator's circuit-breaker predicate (pipeline_orchestrator.py:317)."""
    return bool(registry.get("cognitive_failure")) or registry.get("status") == "failed"


# ---------------------------------------------------------------------------
# Test 1 — Golden-file: pinned registry shape is stable
# ---------------------------------------------------------------------------

def test_pinned_registry_shape_matches_baseline() -> None:
    """The pinned reference registry's normalized shape must match the committed baseline.

    Reference: docs-vault:docs/08-knowledge/wtb/improvement-plan/2026-05-09_sitescout-improvement-plan.md §13.1 — characterization tests capture
    current behavior before any refactor. Phase 1+ refactors that change the
    registry shape MUST regenerate this baseline AND add a row to
    docs/architecture/registry-schema-changelog.md §15 (Registry Changelog).
    """
    if not PINNED_REGISTRY.exists():
        pytest.skip(
            f"Pinned reference run not present on disk: {PINNED_REGISTRY}. "
            "Re-capture it before running this test."
        )
    if not BASELINE_PATH.exists():
        pytest.skip(
            f"Baseline not yet captured: {BASELINE_PATH}. "
            "Run scripts/replay-landintel.py --capture-baseline first."
        )

    registry = json.loads(PINNED_REGISTRY.read_text(encoding="utf-8"))
    baseline = json.loads(BASELINE_PATH.read_text(encoding="utf-8"))

    normalized = _normalized_top_level(registry)
    actual_hash = _stable_hash(normalized)
    expected_hash = baseline["normalized_registry_sha256"]

    assert actual_hash == expected_hash, (
        "Pinned registry shape drifted from baseline.\n"
        f"  expected: {expected_hash}\n"
        f"  actual:   {actual_hash}\n"
        "If the change is intentional, regenerate the baseline AND add a row to "
        "docs/architecture/registry-schema-changelog.md §15 (Registry Changelog)."
    )


def test_pinned_registry_top_level_contract() -> None:
    """The pinned registry must carry the documented top-level keys (current shape).

    Locks the *minimum* contract the frontend / MCP / orchestrator depend on
    today, so Phase-1 schema additions do not silently remove a field.
    """
    if not PINNED_REGISTRY.exists():
        pytest.skip(f"Pinned reference run not present on disk: {PINNED_REGISTRY}")

    registry = json.loads(PINNED_REGISTRY.read_text(encoding="utf-8"))
    required_keys = {
        "status",
        "run_ref",
        "generated_at",
        "anchor_site",
        "target_bbox",
        "discovery_plan",
    }
    missing = required_keys - set(registry.keys())
    assert not missing, f"Pinned registry is missing documented top-level keys: {sorted(missing)}"
    assert registry["status"] == "completed"


# ---------------------------------------------------------------------------
# Test 2 — Cognitive Circuit Breaker
# ---------------------------------------------------------------------------

def test_breaker_trips_on_cognitive_failure_flag() -> None:
    """A registry with `cognitive_failure: true` must trip the breaker."""
    failure_registry = {
        "status": "failed",
        "cognitive_failure": True,
        "error": "COGNITIVE_API_UNAVAILABLE",
        "candidates": [],
    }
    assert _trips_breaker(failure_registry) is True


def test_breaker_trips_on_status_failed_alone() -> None:
    """A registry whose `status == "failed"` must trip the breaker even if `cognitive_failure` is absent."""
    failure_registry = {"status": "failed", "candidates": []}
    assert _trips_breaker(failure_registry) is True


def test_breaker_does_not_trip_on_healthy_registry() -> None:
    """A `status: "completed"` registry must never trip the breaker."""
    healthy = {"status": "completed", "cognitive_failure": False, "candidates": []}
    assert _trips_breaker(healthy) is False


def test_orchestrator_breaker_predicate_has_not_drifted() -> None:
    """The Cognitive Circuit Breaker contract must still cover the original predicate.

    After the SpatialIntelligenceWorkflow refactor, the breaker logic moved
    from an inline if-statement in ``pipeline_orchestrator.py`` to a typed
    module at ``src/runtime/circuit_breaker.py``. The original predicate
    ``cognitive_failure or status == "failed"`` must still be honoured —
    otherwise the original bug could regress silently.

    This test now asserts that:

      1. The orchestrator wires the new breaker (``CognitiveCircuitBreaker``).
      2. The breaker module contains the predicate's semantic equivalent
         (``cognitive_failure`` flag check + ``status: "failed"`` check).
    """
    assert ORCHESTRATOR_FILE.exists(), f"Missing: {ORCHESTRATOR_FILE}"
    orchestrator_source = ORCHESTRATOR_FILE.read_text(encoding="utf-8")
    assert "CognitiveCircuitBreaker" in orchestrator_source, (
        "Orchestrator must wire src.runtime.circuit_breaker.CognitiveCircuitBreaker."
    )
    assert "breaker.evaluate(" in orchestrator_source, (
        "Orchestrator must call breaker.evaluate(CircuitBreakerInput(...))."
    )

    breaker_file = REPO_ROOT / "src" / "runtime" / "circuit_breaker.py"
    assert breaker_file.exists(), f"Missing: {breaker_file}"
    breaker_source = breaker_file.read_text(encoding="utf-8")
    # The two original conditions must still appear as semantic checks.
    assert 'payload.get("cognitive_failure")' in breaker_source, (
        "Breaker must still detect cognitive_failure=True flag."
    )
    assert '"failed"' in breaker_source and "status" in breaker_source, (
        "Breaker must still detect status='failed' registries."
    )


def test_failure_payload_shape_is_stable() -> None:
    """The failure payload LandIntel writes when CognitiveProviderError fires
    must include every field the orchestrator and downstream tools rely on.
    """
    expected_failure_keys = {
        "status",
        "cognitive_failure",
        "error",
        "error_detail",
        "run_ref",
        "generated_at",
        "candidates",
    }
    agent_source = (REPO_ROOT / "src" / "agentic_layer" / "land_intel_agent.py").read_text(
        encoding="utf-8"
    )
    for key in expected_failure_keys:
        # Each key must be present as a string literal in the failure_payload block.
        assert f'"{key}"' in agent_source, (
            f"Failure payload key {key!r} not found in land_intel_agent.py — "
            "the Cognitive Circuit Breaker contract may have drifted."
        )


# ---------------------------------------------------------------------------
# Test 3 — Provider fallback (no live HTTP)
# ---------------------------------------------------------------------------

@pytest.fixture
def _no_provider_keys(monkeypatch: pytest.MonkeyPatch) -> None:
    """Strip every documented maps-provider env var so providers report degraded.

    Sets keys to empty strings (not delete) because LandIntel autoloads `.env`
    via `dotenv.load_dotenv()` at import time (land_intel_agent.py:51); a delete
    would simply be re-populated. `load_dotenv()` defaults to `override=False`,
    so an explicit empty string is honored and `_clean_env()` strips it to None.
    """
    for key in (
        "GOOGLE_PLACES_API_KEY",
        "GOOGLE_MAPS_API_KEY",
        "REOS_BRIGHTDATA_API_KEY",
        "BRIGHTDATA_API_KEY",
        "REOS_BRIGHTDATA_DATASET_API_KEY",
        "REOS_BRIGHTDATA_DATASET_ID",
        "BRIGHTDATA_DATASET_ID",
        "REOS_BRIGHTDATA_MAPS_ENDPOINT",
        "BRIGHTDATA_MAPS_ENDPOINT",
        "BRAVE_SEARCH_API_KEY",
    ):
        monkeypatch.setenv(key, "")
    monkeypatch.setenv("REOS_TESTING_MODE", "")
    monkeypatch.setenv("REOS_LANDINTEL_MAPS_PROVIDER", "auto")


def test_each_keyed_provider_reports_degraded_when_unconfigured(_no_provider_keys: None) -> None:
    """Without API keys, every commercial provider reports `status='degraded'`.
    Overpass remains `'ready'` because it requires no key.
    """
    from src.agentic_layer.maps_provider import (
        BraveSearchProvider,
        BrightDataDatasetProvider,
        BrightDataMapsProvider,
        GooglePlacesProvider,
        OverpassMapsProvider,
    )

    google = GooglePlacesProvider().availability()
    bright_maps = BrightDataMapsProvider().availability()
    bright_dataset = BrightDataDatasetProvider().availability()
    brave = BraveSearchProvider().availability()
    overpass = OverpassMapsProvider().availability()

    assert google.status == "degraded"
    assert google.configured is False
    assert bright_maps.status == "degraded"
    assert bright_maps.configured is False
    assert bright_dataset.status == "degraded"
    assert bright_dataset.configured is False
    assert brave.status == "degraded"
    assert brave.configured is False

    assert overpass.status == "ready"
    assert overpass.configured is True


def test_provider_chain_collapses_to_overpass_when_no_keys(_no_provider_keys: None) -> None:
    """In auto mode with no keys, the LandIntel cascade must contain only Overpass.

    Documented invariant ([technical/agentic-intelligence.md §1.2]):
    reference inventory is never silent — and there is no legacy
    inventory-fallback maps-provider class in the current code at all,
    so the cascade collapses cleanly.
    """
    from src.agentic_layer.land_intel_agent import LandIntelAgent

    agent = LandIntelAgent()
    chain = agent._candidate_maps_provider_chain()
    provider_names = [getattr(p, "provider_name", type(p).__name__) for p in chain]

    assert provider_names == ["overpass_osm"], (
        f"Expected ['overpass_osm'], got {provider_names}. "
        "The provider chain must collapse to Overpass when no keys are present, "
        "without silently falling into any inventory provider."
    )


def test_no_legacy_or_ddgs_provider_class_exists() -> None:
    """The current code must not export a legacy inventory or `DDGS*` maps-provider class.

    The reference plan and `/docs` describe inventory and DDGS as fallbacks,
    but they are not present in `maps_provider.py` today. This test locks the
    current truth so any future provider addition is intentional.
    """
    import src.agentic_layer.maps_provider as maps_provider

    forbidden_prefixes = ("Inventory", "DDGS", "DuckDuckGo")
    leaked = [
        name
        for name in dir(maps_provider)
        if any(name.startswith(prefix) for prefix in forbidden_prefixes)
    ]
    assert not leaked, (
        f"Unexpected provider class(es) appeared in maps_provider.py: {leaked}. "
        "If this is intentional, update this test alongside Phase 5/9/10 modularization."
    )


# ---------------------------------------------------------------------------
# Test 4 — Fail-loud LLM policy
# ---------------------------------------------------------------------------

@pytest.fixture
def _no_llm_providers(monkeypatch: pytest.MonkeyPatch) -> None:
    """Strip all LLM credentials and disable the OpenAI fallback.

    Same `.env` autoload caveat as `_no_provider_keys` — set to empty string
    rather than delete so `load_dotenv()` cannot resurrect the values.
    """
    for key in (
        "CLAUDE_API_KEY",
        "ANTHROPIC_API_KEY",
        "OPENAI_API_KEY",
        "OPEN_AI_API_KEY",
        "REOS_LLM_FALLBACK_ENABLED",
        "REOS_TESTING_MODE",
        "REOS_ZERO_COST_MODE",
        "REOS_OLLAMA_MODEL",
    ):
        monkeypatch.setenv(key, "")


def test_has_llm_provider_keys_returns_false_when_no_keys(_no_llm_providers: None) -> None:
    """With no LLM credentials and fallback disabled, `has_llm_provider_keys()` is False."""
    import src.agentic_layer.claude_provider as claude_provider

    assert claude_provider.has_llm_provider_keys() is False


def test_cognitive_provider_error_is_runtime_error_subclass() -> None:
    """`CognitiveProviderError` must remain a `RuntimeError` subclass so the
    orchestrator's broad-except catches it as the documented contract requires.
    """
    from src.agentic_layer.land_intel_agent import CognitiveProviderError

    assert issubclass(CognitiveProviderError, RuntimeError)


def test_is_cognitive_failure_recognizes_documented_auth_signals() -> None:
    """The `_is_cognitive_failure` static method must recognize the auth/quota
    signatures LandIntel relies on to convert provider RuntimeError into
    CognitiveProviderError. Locks the keyword/type contract.
    """
    from src.agentic_layer.land_intel_agent import LandIntelAgent

    sentinel = LandIntelAgent._is_cognitive_failure

    documented_keywords = [
        "authentication failed",
        "Invalid API key provided",
        "unauthorized request",
        "quota exceeded",
        "rate_limit_exceeded",
        "you didn't provide an api key",
    ]
    for message in documented_keywords:
        assert sentinel(RuntimeError(message)) is True, (
            f"_is_cognitive_failure must recognize {message!r} as cognitive failure."
        )

    # An unrelated RuntimeError must NOT trip the cognitive-failure path.
    assert sentinel(RuntimeError("unrelated transient network glitch")) is False


def test_openai_fallback_disabled_by_default(_no_llm_providers: None, monkeypatch: pytest.MonkeyPatch) -> None:
    """An OpenAI key alone must not enable the OpenAI fallback path.

    Mirrors the existing `test_llm_provider_policy.py` policy at the LandIntel
    boundary: a documented fail-closed Claude policy means an unset
    `REOS_LLM_FALLBACK_ENABLED` cannot be bypassed merely by having an OpenAI
    key in the environment.
    """
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-openai-only")

    import src.agentic_layer.claude_provider as claude_provider

    assert claude_provider.has_llm_provider_keys() is False
