"""Unit tests for :mod:`src.runtime.circuit_breaker`."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.runtime.circuit_breaker import CircuitBreakerInput, CognitiveCircuitBreaker


def _write(path: Path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload), encoding="utf-8")


def _inputs(tmp_path: Path) -> CircuitBreakerInput:
    """Build a CircuitBreakerInput tree rooted at tmp_path."""
    base = tmp_path / "run"
    base.mkdir(parents=True, exist_ok=True)
    return CircuitBreakerInput(
        approved_registry=base / "04_agentic" / "approved_candidate_registry.json",
        poi_registry=base / "02_interim" / "poi_registry.json",
        business_context_registry=base / "02_interim" / "business_context_registry.json",
        dynamic_poi_registry=base / "02_interim" / "dynamic_poi_registry.json",
        llm_health_log=base / "logs" / "llm_health.json",
    )


def test_clean_run_does_not_abort(tmp_path):
    inputs = _inputs(tmp_path)
    _write(inputs.approved_registry, {"status": "completed", "cognitive_failure": False, "candidates": []})
    _write(inputs.poi_registry, {"parsing": {}})
    _write(inputs.business_context_registry, {"pricing_context": {}})
    verdict = CognitiveCircuitBreaker().evaluate(inputs)
    assert not verdict.abort
    assert verdict.reasons == []


def test_aborts_on_cognitive_failure_flag(tmp_path):
    inputs = _inputs(tmp_path)
    _write(inputs.approved_registry, {"cognitive_failure": True, "error": "Anthropic API key invalid"})
    _write(inputs.poi_registry, {"parsing": {}})
    _write(inputs.business_context_registry, {})
    verdict = CognitiveCircuitBreaker().evaluate(inputs)
    assert verdict.abort
    assert any("cognitive_failure" in r for r in verdict.reasons)


def test_aborts_on_rag_default_overflow(tmp_path, monkeypatch):
    monkeypatch.setenv("REOS_CIRCUIT_BREAKER_MAX_RAG_DEFAULTS", "2")
    inputs = _inputs(tmp_path)
    _write(inputs.approved_registry, {"candidates": []})
    _write(inputs.poi_registry, {})
    _write(inputs.business_context_registry, {
        "rag_defaults_applied": [
            {"parameter": "electricity"},
            {"parameter": "tax"},
            {"parameter": "dm_organic"},
        ]
    })
    verdict = CognitiveCircuitBreaker().evaluate(inputs)
    assert verdict.abort
    assert any("rag_defaults_applied_count=3" in r for r in verdict.reasons)


def test_aborts_on_legacy_land_intel_error(tmp_path):
    inputs = _inputs(tmp_path)
    _write(inputs.approved_registry, {"candidates": []})
    _write(inputs.business_context_registry, {})
    _write(inputs.poi_registry, {"parsing": {"land_intel": {"mode": "error", "reason": "All providers 400"}}})
    verdict = CognitiveCircuitBreaker().evaluate(inputs)
    assert verdict.abort
    assert any("land_intel.mode=error" in r for r in verdict.reasons)


def test_aborts_on_dual_llm_failure(tmp_path, monkeypatch):
    monkeypatch.setenv("REOS_CIRCUIT_BREAKER_MAX_LLM_FAILURE_RATE", "0.4")
    inputs = _inputs(tmp_path)
    _write(inputs.approved_registry, {"candidates": []})
    _write(inputs.poi_registry, {})
    _write(inputs.business_context_registry, {})
    _write(inputs.llm_health_log, {
        "anthropic_failure_rate": 0.9,
        "openai_primary_failure_rate": 0.95,
    })
    verdict = CognitiveCircuitBreaker().evaluate(inputs)
    assert verdict.abort
    assert any("Both primary LLM providers failing" in r for r in verdict.reasons)


def test_escape_hatch_disables_abort_but_keeps_reasons(tmp_path, monkeypatch):
    monkeypatch.setenv("REOS_CIRCUIT_BREAKER_DISABLE", "1")
    inputs = _inputs(tmp_path)
    _write(inputs.approved_registry, {"cognitive_failure": True})
    _write(inputs.poi_registry, {})
    _write(inputs.business_context_registry, {})
    verdict = CognitiveCircuitBreaker().evaluate(inputs)
    assert not verdict.abort
    assert verdict.severity == "critical"
    assert verdict.reasons  # reasons preserved for visibility
    assert "escape_hatch" in verdict.detail
