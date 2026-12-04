"""Platform LandIntel Asset-Class Swarm — live discovery executor (P2).

A desk in LIVE mode hands its plan to a ``DiscoveryFn``. The default one,
``JobBusDiscovery``, does **not** reimplement discovery — it enqueues a real
``pipeline`` (macro_discovery) ``RunJob`` onto the Academy ``JobBus``, exactly
like ``src/api/service.py`` does for the cockpit. The existing worker +
``executor.execute_job`` + ``service._start_pipeline_local`` +
``src.pipeline_orchestrator`` then run the real provider cascade, the real
per-asset-class specialists, and the automatic KG seed (``REOS_H2_KG_SEED_ON_LOAD``)
+ persist (``REOS_H2_KG_PERSIST``). The swarm is a *scheduler*, not a second
engine.

The run is constrained to the desk's single asset class via
``providerOverrides.perCategoryQuotas`` + ``quotaStrategy="strict"`` — the W5
quota mechanism, bridged into the run env by
``service._quota_env_from_overrides``. A single-target ``discoveryPlan`` supplies
the desk's queries.

This module imports nothing from ``src.api.service`` (avoids the heavy FastAPI
import + any cycle): it builds the lightweight ``RunJob`` directly and submits
it to the injected bus. The executor fills the canonical city slug when the
payload omits one.
"""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any, Protocol

from src.agentic_layer.config.keyword_corpus import get_target_id, get_asset_role
from src.config.logger import get_logger
from src.runtime.academy.schemas import RunJob
from src.runtime.swarm.schemas import DiscoveryPlan, WatchlistCell

logger = get_logger("Swarm.Discovery")


def _default_country_from_env() -> str:
    """Read the configured country from env before hard-falling back to MY.

    Priority: REOS_SWARM_COUNTRY (single) → first item in REOS_SWARM_COUNTRY_ALLOWLIST
    → "MY". Logs a WARNING when falling back so the operator notices.
    """
    import os
    single = os.getenv("REOS_SWARM_COUNTRY", "").strip().upper()[:2]
    if single:
        return single
    allowlist = os.getenv("REOS_SWARM_COUNTRY_ALLOWLIST", "").split(",")
    for c in allowlist:
        c = c.strip().upper()[:2]
        if c:
            return c
    logger.warning(
        "REOS_SWARM_COUNTRY / REOS_SWARM_COUNTRY_ALLOWLIST not set and cell has no country; "
        "defaulting to MY. Set REOS_SWARM_COUNTRY in .env to suppress this warning."
    )
    return "MY"


class JobSubmitter(Protocol):
    """The one bus method this module needs (duck-typed for tests)."""

    def submit(self, job: RunJob) -> RunJob: ...


def build_single_asset_class_discovery_plan(
    plan: DiscoveryPlan, cell: WatchlistCell
) -> dict[str, Any]:
    """A minimal, valid ``discoveryPlan`` scoped to one asset class.

    ``land_heuristics.normalize_land_plan`` fills the rest; we supply
    the target (asset class + queries) and the anchor so the run searches the
    desk's territory for its asset class only.
    """
    return {
        "version": "swarm_desk_v1",
        "status": "user_provided",
        "locality_label": cell.region_label,
        "anchor_site": {"lat": cell.latitude, "lon": cell.longitude},
        "radius_km": cell.radius_km,
        "location_context": {
            "country_code": cell.country_iso2,
            "region_label": cell.region_label,
        },
        "targets": [
            {
                "target_id": get_target_id(plan.asset_class),
                "asset_role": get_asset_role(plan.asset_class),
                "optimizer_category": plan.asset_class,
                "reference_parcel": plan.asset_class,
                "search_terms": list(plan.queries),
                "maps_queries": list(plan.queries),
                "rationale": "Platform LandIntel Asset-Class Swarm desk (single-asset-class).",
            }
        ],
    }


class JobBusDiscovery:
    """Default ``DiscoveryFn``: enqueue a real per-asset-class pipeline job."""

    def __init__(
        self,
        job_bus: JobSubmitter,
        *,
        city_slug: str | None = None,
        scenario_id: str | None = None,
        per_desk_quota: int = 50,
    ) -> None:
        self._bus = job_bus
        self._city_slug = city_slug
        self._scenario_id = scenario_id
        self._per_desk_quota = max(1, int(per_desk_quota))

    def __call__(self, plan: DiscoveryPlan, cell: WatchlistCell) -> dict[str, Any]:
        provider_overrides = {
            "discoveryPlan": build_single_asset_class_discovery_plan(plan, cell),
            # Scope the run to EXACTLY this desk's asset class (W5 strict quota).
            "perCategoryQuotas": {plan.asset_class: self._per_desk_quota},
            "quotaStrategy": "strict",
        }
        payload: dict[str, Any] = {
            "mode": "macro_discovery",
            "anchorSite": {"lat": cell.latitude, "lon": cell.longitude},
            "anchorLabel": cell.region_label,
            "searchRadiusKm": cell.radius_km,
            "providerOverrides": provider_overrides,
        }
        if self._city_slug:
            payload["citySlug"] = self._city_slug
        if self._scenario_id:
            payload["scenarioId"] = self._scenario_id

        day = datetime.now(UTC).strftime("%Y-%m-%d")
        idempotency_key = (
            f"swarm:{plan.asset_class}:{cell.country_iso2}:{cell.region_label}:"
            f"{cell.latitude:.4f},{cell.longitude:.4f}:{cell.radius_km}:{day}"
        )
        job = RunJob(
            job_type="pipeline",
            scenario_id=self._scenario_id,
            priority="normal",
            idempotency_key=idempotency_key,
            payload=payload,
        )
        submitted = self._bus.submit(job)
        logger.info(
            "Swarm enqueued pipeline job %s for %s @ %s",
            submitted.job_id,
            plan.asset_class,
            cell.region_label,
        )
        return {"jobId": submitted.job_id, "idempotencyKey": idempotency_key}


class LandPipelineDiscovery:
    """``DiscoveryFn`` that runs the LandIntel 5-step Discovery pipeline.

    Opt-in via ``REOS_SWARM_LAND_PIPELINE=1`` (wired in ``conductor`` only in LIVE
    mode). For the desk's (asset_class × cell) it invokes the
    ``LandDiscoveryOrchestrator`` directly — genuine land-hunting (catalyst →
    topological void → market sweep → geo-audit → Neo4j entity resolution) —
    instead of enqueuing the generic ``macro_discovery`` pipeline job.

    The control-flow contract with ``AssetClassDesk`` is identical to
    ``JobBusDiscovery``: this is only ever invoked in LIVE mode, after the desk
    has atomically gated-and-recorded the plan's spend (budget governance
    unchanged), and SHADOW mode never reaches here (plans only). The returned
    dict carries a ``runRef`` so the desk records the cycle as ``enqueued``.

    Graceful degradation: with no API keys the orchestrator returns an empty,
    valid staged result — the desk still records a (zero-candidate) run rather
    than crashing.
    """

    def __init__(self, *, country_iso2: str | None = None) -> None:
        self._country_iso2 = country_iso2

    def __call__(self, plan: DiscoveryPlan, cell: WatchlistCell) -> dict[str, Any]:
        import asyncio

        from src.agentic_layer.land_discovery_orchestrator import LandDiscoveryOrchestrator

        orchestrator = LandDiscoveryOrchestrator()
        anchor = {"lat": cell.latitude, "lon": cell.longitude, "project_name": cell.region_label}

        async def _run() -> dict[str, Any]:
            return await orchestrator.run(
                country_iso2=cell.country_iso2 or self._country_iso2 or _default_country_from_env(),
                region_label=cell.region_label,
                asset_class=plan.asset_class,
                anchor=anchor,
            )

        result = asyncio.run(_run())
        counts = result.get("counts", {})
        logger.info(
            "Swarm land pipeline ran for %s @ %s — %s anchors, %s voids, %s candidates",
            plan.asset_class,
            cell.region_label,
            counts.get("anchors", 0),
            counts.get("voids", 0),
            counts.get("candidates", 0),
        )

        # Cache the latest land run's void polygons so the cockpit Map can render
        # a "Voids" overlay. Fail-soft: a cache write must never abort the run.
        try:
            from src.runtime.swarm.voids import record_voids

            record_voids(
                str(result.get("run_ref") or ""),
                result.get("topological_void_polygons") or [],
                country_iso2=result.get("country_iso2"),
                region_label=result.get("region_label"),
                asset_class=result.get("asset_class"),
            )
        except Exception as exc:  # noqa: BLE001
            logger.debug("Swarm voids cache skipped: %s", exc)

        # Persist the full 24-stage result so the cockpit API can serve
        # portfolio, arbitrage, clusters, macro-regime, and all agent outputs.
        try:
            from src.runtime.swarm.land_run_store import write_land_run

            write_land_run(str(result.get("run_ref") or ""), result)
        except Exception as exc:  # noqa: BLE001
            logger.debug("Swarm land-run store write skipped: %s", exc)

        # Compute summary fields for DeskCycleReport + callers
        portfolio = list(result.get("optimal_portfolio") or [])
        clusters = list(result.get("clusters") or [])
        arbitrage = list(result.get("arbitrage_matrix") or [])
        top_spread = max(
            (float(c.get("arbitrage_spread_eur") or 0) for c in arbitrage),
            default=0.0,
        )
        macro = result.get("macro_regime") or {}
        fast_track_eligible = sum(
            1 for c in (result.get("land_candidates") or [])
            if (c.get("fast_track_profile") or {}).get("fast_track_eligible")
        )

        return {
            "runRef": result.get("run_ref"),
            "candidates": counts.get("candidates", 0),
            "activeCandidates": counts.get("active_candidates", 0),
            "stageStatus": result.get("stage_status", {}),
            "kgGraft": result.get("kg_graft_summary", {}),
            # Rich outputs — used by DeskCycleReport and cockpit surfaces
            "portfolioSites": len(portfolio),
            "clustersCount": len(clusters),
            "topArbitrageSpreadEur": round(top_spread, 0),
            "fastTrackEligibleCount": fast_track_eligible,
            "macroRegimeDemand": macro.get("demand_regime", "neutral"),
            "macroFeasible": bool(macro.get("feasibility_flag", True)),
            "waccAdjBps": int(macro.get("wacc_adjustment_bps", 0)),
            "portfolioSummary": result.get("portfolio_summary") or {},
            "topPortfolioSites": portfolio[:5],
            "topArbitrage": arbitrage[:5],
        }


__all__ = [
    "JobBusDiscovery",
    "LandPipelineDiscovery",
    "build_single_asset_class_discovery_plan",
]
