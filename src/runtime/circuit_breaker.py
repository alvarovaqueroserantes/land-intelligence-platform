"""Cognitive Circuit Breaker — extended coverage between Phase 1.3 and 1.4.

In the original pipeline this lived inline in
``src/pipeline_orchestrator.py`` lines 335-355 and only checked one
sentinel: ``maps_candidate_registry.json.cognitive_failure``. The
fallback discovery path wrote to a *different* file
(``02_interim/dynamic_poi_registry.json``), so a degraded LLM stack
could bypass the breaker entirely and let ALNS / Monte Carlo consume
hallucinated data.

The new breaker checks four conditions:

  1. The approved registry (the canonical Phase-0 output) carries
     ``cognitive_failure: True`` or ``status: 'failed'``.

  2. The business-context registry exceeded the RAG miss budget
     (``rag_defaults_applied`` count > threshold). Anytime more than
     ``REOS_CIRCUIT_BREAKER_MAX_RAG_DEFAULTS`` (default 3) parameters
     came from ``config_default``, the downstream financial figures
     stop being defensible.

  3. The legacy ``poi_registry.json`` reports
     ``parsing.land_intel.mode == "error"`` — i.e. the inline fallback
     was used and the agent failed. Only applies during the migration
     window when ``REOS_REQUIRE_APPROVED_REGISTRY`` is off.

  4. The optional ``logs/llm_health.json`` reports a failure rate
     above ``REOS_CIRCUIT_BREAKER_MAX_LLM_FAILURE_RATE`` (default 0.5)
     on *both* primary providers. This kicks in when the workflow
     telemetry has aggregated enough llm.call events to make a verdict.

Failure of any one condition aborts the pipeline *before* ALNS. The
escape hatch ``REOS_CIRCUIT_BREAKER_DISABLE=1`` skips the abort and
emits a single CRITICAL log line warning the operator that downstream
artifacts may contain hallucinated data. This flag is for development
only.
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal


def _read_json(path: Path, default: Any = None) -> Any:
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError, OSError):
        return default if default is not None else {}


def _int_env(name: str, default: int) -> int:
    raw = os.getenv(name)
    if raw is None or not str(raw).strip():
        return default
    try:
        return int(raw)
    except ValueError:
        return default


def _float_env(name: str, default: float) -> float:
    raw = os.getenv(name)
    if raw is None or not str(raw).strip():
        return default
    try:
        return float(raw)
    except ValueError:
        return default


def _truthy_env(name: str) -> bool:
    return os.getenv(name, "0").strip().lower() in {"1", "true", "yes", "on", "enabled"}


@dataclass(frozen=True)
class CircuitBreakerInput:
    """File-path bundle the breaker consumes when it evaluates the run."""

    approved_registry: Path
    poi_registry: Path
    business_context_registry: Path
    # Optional inputs — when unset the corresponding check is skipped.
    dynamic_poi_registry: Path | None = None
    llm_health_log: Path | None = None


@dataclass
class CircuitBreakerVerdict:
    """Verdict returned by :meth:`CognitiveCircuitBreaker.evaluate`."""

    abort: bool
    severity: Literal["warning", "critical"] = "warning"
    reasons: list[str] = field(default_factory=list)
    detail: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "abort": bool(self.abort),
            "severity": self.severity,
            "reasons": list(self.reasons),
            "detail": dict(self.detail),
        }


class CognitiveCircuitBreaker:
    """Evaluate the cognitive-health signals before letting ALNS run.

    Construct it inside the orchestrator and call ``evaluate(inputs)``
    once after Sub-Phase 1.3 completes.
    """

    def __init__(self):
        self.max_rag_defaults = _int_env("REOS_CIRCUIT_BREAKER_MAX_RAG_DEFAULTS", 3)
        self.max_llm_failure_rate = _float_env("REOS_CIRCUIT_BREAKER_MAX_LLM_FAILURE_RATE", 0.5)
        # P5 — per-provider rolling failure-rate threshold. Tracks Brave,
        # BrightData, Overpass and Sentinel via the rolling emitter at
        # ``src/runtime/provider_health_emitter.py``. Default off (only
        # observed failures count; zero-call providers report 0.0).
        self.max_provider_failure_rate = _float_env(
            "REOS_CIRCUIT_BREAKER_MAX_PROVIDER_FAILURE_RATE", 0.5
        )
        # Per-provider check is OFF by default until enough rolling data
        # accumulates in production. Operators flip
        # ``REOS_CIRCUIT_BREAKER_PROVIDER_CHECK=1`` once the providers are
        # emitting outcomes; defaulting OFF keeps legacy runs green.
        self.provider_check_enabled = _truthy_env(
            "REOS_CIRCUIT_BREAKER_PROVIDER_CHECK"
        )
        # Minimum observations before the per-provider check is allowed
        # to trip. Avoids spurious aborts when a provider returned 1
        # error in the first 2 calls of a run.
        self.provider_min_observations = _int_env(
            "REOS_CIRCUIT_BREAKER_PROVIDER_MIN_OBSERVATIONS", 5
        )
        self.disabled = _truthy_env("REOS_CIRCUIT_BREAKER_DISABLE")

    # ── Per-check evaluators (split so they're individually testable) ────

    def _check_approved_registry(self, path: Path) -> list[str]:
        if not path.exists():
            return []
        payload = _read_json(path, default={})
        if not isinstance(payload, dict):
            return []
        reasons: list[str] = []
        if payload.get("cognitive_failure"):
            err = payload.get("error") or payload.get("message") or "unknown"
            reasons.append(f"approved_registry.cognitive_failure: {err}")
        if str(payload.get("status", "")).lower() == "failed":
            reasons.append(
                f"approved_registry.status=failed: {payload.get('message', 'unknown')}"
            )
        return reasons

    def _check_business_context(self, path: Path) -> list[str]:
        if not path.exists():
            return []
        payload = _read_json(path, default={})
        if not isinstance(payload, dict):
            return []
        rag_defaults = payload.get("rag_defaults_applied")
        if isinstance(rag_defaults, list) and len(rag_defaults) > self.max_rag_defaults:
            return [
                f"rag_defaults_applied_count={len(rag_defaults)} "
                f"exceeds threshold {self.max_rag_defaults} (params: "
                f"{[d.get('parameter') if isinstance(d, dict) else str(d) for d in rag_defaults[:5]]}...)."
            ]
        # Older versions stored the same information under
        # ``pricing_context.rag_assisted=False`` plus per-field flags;
        # we accept both shapes.
        pricing = payload.get("pricing_context", {}) if isinstance(payload.get("pricing_context"), dict) else {}
        miss_count = sum(
            1
            for key in (
                "electricity_price_eur_mwh",
                "corporate_tax_rate_pct",
                "heat_price_eur_mwh",
                "gas_price_eur_mwh",
                "co2_price_eur_ton",
            )
            if isinstance(pricing, dict) and pricing.get(f"{key}_source") == "config_default"
        )
        if miss_count > self.max_rag_defaults:
            return [
                f"pricing_context: {miss_count} fields fell back to config_default "
                f"(threshold {self.max_rag_defaults})."
            ]
        return []

    def _check_poi_registry(self, path: Path) -> list[str]:
        """Detect a failed inline LandIntel fallback.

        Only relevant during the migration window when
        ``REOS_REQUIRE_APPROVED_REGISTRY`` is off. Once strict mode is
        the default this check is a no-op because the fallback never
        runs.
        """
        if not path.exists():
            return []
        payload = _read_json(path, default={})
        if not isinstance(payload, dict):
            return []
        land_intel = payload.get("parsing", {}).get("land_intel", {})
        if not isinstance(land_intel, dict):
            return []
        if land_intel.get("mode") == "error":
            return [f"poi_registry.parsing.land_intel.mode=error: {land_intel.get('reason', 'unknown')}"]
        if land_intel.get("legacy_fallback") and land_intel.get("mode") in {"error", "disabled"}:
            return [
                f"poi_registry used the legacy inline LandIntel fallback with "
                f"mode={land_intel.get('mode')}. Migrate to Phase 0."
            ]
        return []

    def _check_llm_health(self, path: Path | None) -> list[str]:
        if path is None or not path.exists():
            return []
        payload = _read_json(path, default={})
        if not isinstance(payload, dict):
            return []
        anthropic = float(payload.get("anthropic_failure_rate", 0.0) or 0.0)
        openai_primary = float(payload.get("openai_primary_failure_rate", 0.0) or 0.0)
        if anthropic > self.max_llm_failure_rate and openai_primary > self.max_llm_failure_rate:
            return [
                f"Both primary LLM providers failing (Anthropic={anthropic:.0%}, "
                f"OpenAI primary={openai_primary:.0%}). All reasoning ran on the "
                "tertiary fallback model — outputs may be lower quality. Threshold: "
                f"{self.max_llm_failure_rate:.0%}."
            ]
        return []

    def _check_provider_health(self) -> list[str]:
        """P5 — flag any provider whose rolling failure rate exceeds the
        threshold. Reads the ``ProviderHealthEmitter`` singleton; if the
        emitter is empty (no provider has reported a result yet) this
        returns an empty list so legacy runs without the per-provider
        emit hooks remain green.
        """
        if not self.provider_check_enabled:
            return []
        try:
            from src.runtime.provider_health_emitter import (
                TRACKED_PROVIDERS,
                get_provider_health_emitter,
            )
        except Exception:
            return []
        emitter = get_provider_health_emitter()
        reasons: list[str] = []
        for provider in TRACKED_PROVIDERS:
            snap = emitter.snapshot(provider)
            if snap.total < self.provider_min_observations:
                continue
            if snap.failure_rate > self.max_provider_failure_rate:
                reasons.append(
                    f"provider_health[{provider}].failure_rate="
                    f"{snap.failure_rate:.0%} over rolling window "
                    f"({snap.failures}/{snap.total} failures); "
                    f"threshold {self.max_provider_failure_rate:.0%}."
                )
        return reasons

    # ── Public entry point ──────────────────────────────────────────────

    def evaluate(self, inputs: CircuitBreakerInput) -> CircuitBreakerVerdict:
        reasons: list[str] = []
        reasons.extend(self._check_approved_registry(inputs.approved_registry))
        reasons.extend(self._check_business_context(inputs.business_context_registry))
        reasons.extend(self._check_poi_registry(inputs.poi_registry))
        reasons.extend(self._check_llm_health(inputs.llm_health_log))
        reasons.extend(self._check_provider_health())

        if not reasons:
            return CircuitBreakerVerdict(abort=False, severity="warning")

        if self.disabled:
            return CircuitBreakerVerdict(
                abort=False,
                severity="critical",
                reasons=reasons,
                detail={
                    "escape_hatch": "REOS_CIRCUIT_BREAKER_DISABLE=1 — pipeline continuing despite "
                    "cognitive degradation. Outputs may contain hallucinated data."
                },
            )

        return CircuitBreakerVerdict(
            abort=True,
            severity="critical",
            reasons=reasons,
            detail={
                "max_rag_defaults": self.max_rag_defaults,
                "max_llm_failure_rate": self.max_llm_failure_rate,
            },
        )
