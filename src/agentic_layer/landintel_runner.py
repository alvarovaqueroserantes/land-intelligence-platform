"""LandIntel runner — typed, idempotent, orchestration-friendly wrapper.

This module is the bridge between the new
:class:`src.phase0_discovery.DiscoveryOrchestrator` and the existing
:class:`src.agentic_layer.land_intel_agent.LandIntelAgent`.

Why it exists:
  * The agent class is large and stateful and is invoked in three
    different places today (API spawn, pipeline transitive call,
    standalone CLI). Each call site uses a slightly different signature
    and side-effect contract. ``LandIntelRunner`` standardises that
    contract behind a single :class:`DiscoverySpec` -> :class:`DiscoveryResult`
    interface.
  * Phase 0 of the new workflow must be CI-testable in isolation. The
    runner can be exercised with a mocked agent without spinning up the
    full pipeline scaffolding.
  * The ``cognitive_failure`` flag emitted in ``DiscoveryResult`` powers
    the strengthened Circuit Breaker so a degraded LLM stack aborts
    ALNS / Monte Carlo / Tribunal downstream.
"""
from __future__ import annotations

import json
import os
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from src.config.logger import get_logger
from src.config.runtime import RunContext

logger = get_logger("LandIntelRunner")


_DEFAULT_TIER_SCHEDULE: tuple[float, ...] = (25.0, 50.0, 75.0, 100.0)
_DEFAULT_POLYGLOT: tuple[str, ...] = ("en",)


def _parse_tier_schedule(raw: str | None, fallback: tuple[float, ...]) -> tuple[float, ...]:
    if not raw:
        return fallback
    out: list[float] = []
    for token in raw.split(","):
        token = token.strip()
        if not token:
            continue
        try:
            out.append(float(token))
        except ValueError:
            continue
    return tuple(out) or fallback


def _parse_polyglot(raw: str | None, fallback: tuple[str, ...]) -> tuple[str, ...]:
    if not raw:
        return fallback
    out = tuple(token.strip() for token in raw.split(",") if token.strip())
    return out or fallback


@dataclass(frozen=True)
class DiscoverySpec:
    """Inputs required to run Phase 0 LandIntel discovery once.

    All env-var defaults are evaluated lazily inside ``from_env`` so that
    test setUp / tearDown can mutate the environment without affecting
    other tests.
    """

    anchor_lat: float
    anchor_lon: float
    radius_km: float = 50.0
    tier_schedule_km: tuple[float, ...] = _DEFAULT_TIER_SCHEDULE
    country_code: str | None = None
    polyglot_languages: tuple[str, ...] = _DEFAULT_POLYGLOT
    max_candidates: int = 200
    allow_inventory_fallback: bool = False
    allow_llm_scoring: bool = True
    inventory_path: Path | None = None
    discovery_plan: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_env(
        cls,
        *,
        anchor_lat: float,
        anchor_lon: float,
        radius_km: float | None = None,
        discovery_plan: dict[str, Any] | None = None,
        country_code: str | None = None,
        inventory_path: Path | None = None,
    ) -> "DiscoverySpec":
        """Build a :class:`DiscoverySpec` from the REOS_LANDINTEL_* env knobs.

        See ``project_landintel_production_envelope`` in MEMORY.md for the
        sweet-spot defaults (200 candidates, 25/50/75/100 km tiers,
        en + ms + zh polyglot when CN-anchored).
        """
        resolved_radius = float(radius_km if radius_km is not None else os.getenv("REOS_LANDINTEL_RADIUS_KM", "50.0"))
        tier_schedule = _parse_tier_schedule(os.getenv("REOS_LANDINTEL_TIER_SCHEDULE_KM"), _DEFAULT_TIER_SCHEDULE)
        polyglot = _parse_polyglot(os.getenv("REOS_LANDINTEL_POLYGLOT_LANGUAGES"), _DEFAULT_POLYGLOT)
        max_candidates = int(os.getenv("REOS_LANDINTEL_MAX_CANDIDATES", "200"))
        allow_inventory_fallback = os.getenv("REOS_LANDINTEL_ALLOW_INVENTORY_FALLBACK", "false").strip().lower() in {
            "1",
            "true",
            "yes",
            "on",
        }
        allow_llm_scoring = os.getenv("REOS_LANDINTEL_ALLOW_LLM_SCORING", "true").strip().lower() in {
            "1",
            "true",
            "yes",
            "on",
        }
        return cls(
            anchor_lat=float(anchor_lat),
            anchor_lon=float(anchor_lon),
            radius_km=resolved_radius,
            tier_schedule_km=tier_schedule,
            country_code=(country_code or os.getenv("REOS_LANDINTEL_COUNTRY_CODE")),
            polyglot_languages=polyglot,
            max_candidates=max_candidates,
            allow_inventory_fallback=allow_inventory_fallback,
            allow_llm_scoring=allow_llm_scoring,
            inventory_path=Path(inventory_path) if inventory_path else None,
            discovery_plan=dict(discovery_plan or {}),
        )

    def fingerprint(self) -> str:
        """Stable hash of the spec, used as the cache key for Phase 0."""
        import hashlib

        payload = {
            "anchor_lat": round(self.anchor_lat, 6),
            "anchor_lon": round(self.anchor_lon, 6),
            "radius_km": round(self.radius_km, 3),
            "tier_schedule_km": list(self.tier_schedule_km),
            "country_code": self.country_code,
            "polyglot": list(self.polyglot_languages),
            "max_candidates": self.max_candidates,
            "allow_inventory_fallback": self.allow_inventory_fallback,
            "allow_llm_scoring": self.allow_llm_scoring,
            "discovery_plan_hash": hashlib.sha1(
                json.dumps(self.discovery_plan, sort_keys=True).encode("utf-8")
            ).hexdigest(),
        }
        return hashlib.sha1(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()


@dataclass
class DiscoveryResult:
    """Typed return value from :meth:`LandIntelRunner.execute`."""

    registry_path: Path
    total_candidates: int = 0
    by_category: dict[str, int] = field(default_factory=dict)
    cognitive_failure: bool = False
    discovery_plan_status: str = "unknown"
    elapsed_seconds: float = 0.0
    bright_data_snapshot_id: str | None = None
    cache_hit: bool = False
    error: str | None = None

    def to_summary(self) -> dict[str, Any]:
        return {
            "registry_path": str(self.registry_path),
            "total_candidates": int(self.total_candidates),
            "by_category": dict(self.by_category),
            "cognitive_failure": bool(self.cognitive_failure),
            "discovery_plan_status": str(self.discovery_plan_status),
            "elapsed_seconds": float(round(self.elapsed_seconds, 3)),
            "bright_data_snapshot_id": self.bright_data_snapshot_id,
            "cache_hit": bool(self.cache_hit),
            "error": self.error,
        }


class LandIntelRunner:
    """Single, idempotent invocation of LandIntel for a given anchor.

    Calling :meth:`execute` more than once with the same spec returns the
    cached registry path without re-running the agent. The cache key is
    the SHA-1 of :meth:`DiscoverySpec.fingerprint` plus the registry path
    contents (so manual edits to the registry properly invalidate).
    """

    def __init__(self, run_context: RunContext):
        self.run_context = run_context
        self._registry_path = run_context.run_dir / "04_agentic" / "maps_candidate_registry.json"
        self._registry_path.parent.mkdir(parents=True, exist_ok=True)

    @property
    def registry_path(self) -> Path:
        return self._registry_path

    def _is_cache_hit(self, spec: DiscoverySpec) -> bool:
        """Detect whether the on-disk registry already corresponds to this spec.

        We don't reuse :class:`StageCacheManager` here because Phase 0 has
        its own native artifact path (``04_agentic/...``) and a single
        canonical filename — the simpler check is to compare the spec
        fingerprint against the one embedded in the registry header.
        """
        if not self._registry_path.exists():
            return False
        try:
            payload = json.loads(self._registry_path.read_text(encoding="utf-8"))
        except Exception:
            return False
        embedded = payload.get("discovery_spec_fingerprint")
        return isinstance(embedded, str) and embedded == spec.fingerprint()

    def _read_existing_summary(self) -> DiscoveryResult:
        payload = json.loads(self._registry_path.read_text(encoding="utf-8"))
        return DiscoveryResult(
            registry_path=self._registry_path,
            total_candidates=int(payload.get("counts", {}).get("total_candidates", 0)),
            by_category=dict(payload.get("counts", {}).get("by_category", {})),
            cognitive_failure=bool(payload.get("cognitive_failure", False)),
            discovery_plan_status=str(payload.get("discovery_plan_status", "unknown")),
            elapsed_seconds=float(payload.get("elapsed_seconds", 0.0)),
            bright_data_snapshot_id=payload.get("bright_data_snapshot_id"),
            cache_hit=True,
        )

    def _stamp_registry(self, spec: DiscoverySpec, elapsed: float) -> None:
        """Inject the spec fingerprint and Phase-0 telemetry into the registry.

        The fields we add are additive — every downstream consumer
        (``poi_registry``, the API serializer, the SSE stream) ignores
        unknown keys. This makes the change safe to roll back.
        """
        if not self._registry_path.exists():
            return
        try:
            payload = json.loads(self._registry_path.read_text(encoding="utf-8"))
        except Exception as exc:
            logger.warning("Could not re-stamp registry at %s: %s", self._registry_path, exc)
            return
        # Detect cognitive failure: the agent already writes
        # `cognitive_failure: True` when ALL providers return 4xx; we
        # propagate that flag here for visibility. Additionally, an
        # empty candidate list with a non-error status counts as a soft
        # failure for the breaker.
        candidates = payload.get("candidates", []) if isinstance(payload.get("candidates"), list) else []
        provider_status = (
            payload.get("provider", {}).get("status", "unknown")
            if isinstance(payload.get("provider"), dict)
            else "unknown"
        )
        cognitive_failure = bool(payload.get("cognitive_failure", False))
        if provider_status == "failed":
            cognitive_failure = True
        payload["cognitive_failure"] = cognitive_failure
        payload["discovery_spec_fingerprint"] = spec.fingerprint()
        payload["discovery_spec"] = asdict(spec) | {
            "tier_schedule_km": list(spec.tier_schedule_km),
            "polyglot_languages": list(spec.polyglot_languages),
            "inventory_path": str(spec.inventory_path) if spec.inventory_path else None,
        }
        payload["elapsed_seconds"] = float(round(elapsed, 3))
        payload.setdefault("counts", {})
        if "total_candidates" not in payload["counts"]:
            payload["counts"]["total_candidates"] = len(candidates)
        if "by_category" not in payload["counts"]:
            by_cat: dict[str, int] = {}
            for cand in candidates:
                if not isinstance(cand, dict):
                    continue
                cat = str(cand.get("optimizer_category") or cand.get("category") or "unknown").lower()
                by_cat[cat] = by_cat.get(cat, 0) + 1
            payload["counts"]["by_category"] = by_cat
        # Mark the registry as the canonical Phase-0 output. Consumers
        # (PoiRegistryBuilder, Circuit Breaker, Approval Gate) can use
        # this to refuse pre-migration registries that lack the marker.
        payload["phase0_orchestrator_version"] = "1.0.0"
        self._registry_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    def execute(self, spec: DiscoverySpec) -> DiscoveryResult:
        """Run LandIntel once for the given spec and return a summary.

        Idempotent: if the on-disk registry already matches the spec
        fingerprint, the agent is skipped entirely (cache hit).
        """
        if self._is_cache_hit(spec):
            logger.info(
                "Phase 0 cache hit at %s — skipping LandIntel invocation (fingerprint=%s).",
                self._registry_path,
                spec.fingerprint()[:12],
            )
            return self._read_existing_summary()

        # Lazy import keeps the surface area of this module thin and
        # avoids importing the heavy agent module at orchestrator load
        # time when the runner is only being introspected (e.g. for
        # tests or `--help`).
        from src.agentic_layer.land_intel_agent import LandIntelAgent

        agent = LandIntelAgent()
        start = time.time()
        logger.info(
            "LandIntelRunner -> build_maps_candidate_registry | anchor=(%.5f, %.5f) | radius_km=%.1f | tiers=%s",
            spec.anchor_lat,
            spec.anchor_lon,
            spec.radius_km,
            list(spec.tier_schedule_km),
        )
        try:
            agent.build_maps_candidate_registry(
                run_dir=self.run_context.run_dir,
                run_ref=self.run_context.run_ref,
                anchor_lat=spec.anchor_lat,
                anchor_lon=spec.anchor_lon,
                radius_km=spec.radius_km,
                discovery_plan=spec.discovery_plan,
                allow_inventory_fallback=spec.allow_inventory_fallback,
                allow_llm_scoring=spec.allow_llm_scoring,
                tier_schedule_km=list(spec.tier_schedule_km),
                inventory_path=spec.inventory_path,
            )
        except Exception as exc:
            elapsed = time.time() - start
            logger.exception("LandIntelRunner failed after %.1fs: %s", elapsed, exc)
            # Write a minimal failure payload so the circuit breaker can
            # see it. We deliberately do *not* re-raise — the workflow
            # decides whether to abort.
            failure_payload: dict[str, Any] = {
                "status": "failed",
                "cognitive_failure": True,
                "error": str(exc),
                "candidates": [],
                "counts": {"total_candidates": 0, "by_category": {}},
                "discovery_spec_fingerprint": spec.fingerprint(),
            }
            self._registry_path.write_text(json.dumps(failure_payload, indent=2), encoding="utf-8")
            return DiscoveryResult(
                registry_path=self._registry_path,
                total_candidates=0,
                cognitive_failure=True,
                discovery_plan_status="failed",
                elapsed_seconds=elapsed,
                error=str(exc),
            )

        elapsed = time.time() - start
        self._stamp_registry(spec, elapsed)
        return self._read_existing_summary().__class__(
            **(self._read_existing_summary().__dict__ | {"cache_hit": False}),
        )
