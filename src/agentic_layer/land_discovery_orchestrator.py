"""LandDiscoveryOrchestrator — the LandIntel 5-step Discovery engine.

This is the per-(asset_class × region cell) ENGINE the autonomous asset-class
swarm schedules. It sequences the doc's 5-step Discovery DAG over a single
LangGraph-style state dict, with per-stage token isolation (each stage owns its
rate-limiter + budget):

    1. CatalystScoutAgent     → state["predictive_anchors"]
    2. TopologyVoidAgent      → state["topological_void_polygons"]   (reuses src/topology)
    3. MarketSweepAgent       → state["land_candidates"]
    4. GeoAuditVisionAgent    → state["land_candidates"]  (annotated in place)
    5. RelationalKGGraftAgent → state["kg_graft_summary"] (Neo4j land KG)

Name note: this class is ``LandDiscoveryOrchestrator`` — NOT
``land_intel_agent.LandIntelAgent`` (the faithful single-shot maps engine used
by ``graph/tools/backend_tools.hunt_market``). The two are distinct and both
remain importable.

Graceful degradation is a first-class contract: ``run`` always returns a
structured, JSON-serialisable result with per-stage status, even with **no API
keys** — every stage degrades to an empty-but-valid output and the DAG continues
through non-fatal failures (accumulated in ``ctx.errors``). It never raises and
never makes a network call when keys are absent.
"""
from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any
from uuid import uuid4

from src.agentic_layer.agents.catalyst_scout import CatalystScoutAgent
from src.agentic_layer.agents.coordinate_enricher import CoordinateEnrichmentAgent
from src.agentic_layer.agents.geo_audit_vision import GeoAuditVisionAgent
from src.agentic_layer.agents.listing_deep_extractor import ListingDeepExtractor
from src.agentic_layer.agents.market_sweep import MarketSweepAgent
from src.agentic_layer.agents.competitor_site import CompetitorSiteAgent
from src.agentic_layer.agents.construction_cost_intelligence import ConstructionCostIntelligenceAgent
from src.agentic_layer.agents.demand_signal import DemandSignalAgent
from src.agentic_layer.agents.financing_structure import FinancingStructureAgent
from src.agentic_layer.agents.macro_regime import MacroRegimeAgent
from src.agentic_layer.agents.modular_clustering import ModularClusteringAgent
from src.agentic_layer.agents.modular_site_scout import ModularSiteScoutAgent
from src.agentic_layer.agents.owner_network_analyst import OwnerNetworkAnalystAgent
from src.agentic_layer.agents.tod_premium_analyst import TODPremiumAnalystAgent
from src.agentic_layer.agents.portfolio_assembly import PortfolioAssemblyAgent
from src.agentic_layer.agents.relational_kg_graft import RelationalKGGraftAgent
from src.agentic_layer.agents.spatial_arbitrage import SpatialArbitrageAgent
from src.agentic_layer.agents.spatial_microstructure import SpatialMicrostructureAgent
from src.agentic_layer.agents.street_view_audit import StreetViewAuditAgent
from src.agentic_layer.agents.temporal_change_detector import TemporalChangeDetector
from src.agentic_layer.agents.regulatory_zoning_fast_track import RegulatoryZoningFastTrackAgent
from src.agentic_layer.agents.title_encumbrance import TitleAndEncumbranceAgent
from src.agentic_layer.agents.utility_infrastructure import UtilityInfrastructureAgent
from src.agentic_layer.schemas.knowledge_graph import coerce_country_iso2
from src.config.logger import get_logger
from src.pipeline.spatial.topology_void_detector import TopologyVoidAgent
from src.runtime.discovery_circuit_breaker import DiscoveryCircuitBreaker
from src.runtime.swarm.cell_ledger import (
    cell_key,
    deterministic_run_ref,
    get_completed,
    mark_completed,
    try_claim,
)

logger = get_logger("LandDiscoveryOrchestrator")

# Stage execution order (key on state + agent attribute) ─────────────────────
_STAGES: tuple[str, ...] = (
    "macro_regime",              # Sprint 5 — macro overlay (OPR, HPI, policy); runs once per cycle
    "catalyst_scout",
    "modular_site_scout",        # Sprint 2 — modular-first discovery (Google Places + Brave)
    "spatial_microstructure",
    "topology_void",
    "market_sweep",
    "demand_signal",             # Sprint 2 — regional housing demand (World Bank + Brave)
    "listing_deep_extract",      # 3.5 — fetch listing pages + extract structured data
    "coordinate_enrichment",     # 5.5 — geocode entities via Google Geocoding
    "tod_premium_analyst",       # Sprint 2 — transit proximity → asymmetric GDV premium
    "geo_audit_vision",
    "street_view_audit",         # Sprint 3 — Google Street View + VLM visual audit
    "temporal_change_detector",
    "title_encumbrance",              # Sprint 3 — land title type + bankability assessment
    "regulatory_zoning_fast_track",  # Sprint 5 — IBS/DfMA/SNI fast-track eligibility per candidate
    "utility_infrastructure",    # Sprint 1 — per-parcel utility access via Overpass/OSM
    "construction_cost_intelligence",  # Sprint 3 — modular CAPEX market intelligence
    "modular_clustering",        # Sprint 1 — DBSCAN cluster formation for modular housing
    "competitor_site",           # Sprint 5 — competitive moat score per candidate
    "owner_network_analyst",     # Sprint 3 — ownership network + motivated seller detection
    "spatial_arbitrage",         # Sprint 4 — arbitrage spread + z-score ranking
    "financing_structure",       # Sprint 4 — capital stack / WACC / IRR / grants
    "portfolio_assembly",        # Sprint 4 — GA optimizer → optimal K-site portfolio
    "relational_kg_graft",
)


@dataclass
class DiscoveryRunContext:
    """Everything one LandIntel discovery run produces."""

    run_ref: str
    country_iso2: str = "MY"
    region_label: str = ""
    asset_class: str = ""
    macro_regime: dict[str, Any] = field(default_factory=dict)
    demand_profile: dict[str, Any] = field(default_factory=dict)
    predictive_anchors: list[dict[str, Any]] = field(default_factory=list)
    spatial_microstructure: dict[str, Any] = field(default_factory=dict)
    topological_void_polygons: list[dict[str, Any]] = field(default_factory=list)
    land_candidates: list[dict[str, Any]] = field(default_factory=list)
    clusters: list[dict[str, Any]] = field(default_factory=list)
    arbitrage_matrix: list[dict[str, Any]] = field(default_factory=list)
    optimal_portfolio: list[dict[str, Any]] = field(default_factory=list)
    portfolio_summary: dict[str, Any] = field(default_factory=dict)
    kg_graft_summary: dict[str, Any] = field(default_factory=dict)
    errors: list[str] = field(default_factory=list)
    agent_reports: dict[str, dict[str, Any]] = field(default_factory=dict)
    stage_status: dict[str, str] = field(default_factory=dict)
    circuit_breaker: dict[str, Any] = field(default_factory=dict)
    aborted: bool = False
    skipped_stages: list[str] = field(default_factory=list)

    def to_result(self) -> dict[str, Any]:
        """A flat, JSON-serialisable summary the swarm/desk + cockpit consume."""
        return {
            "run_ref": self.run_ref,
            "country_iso2": self.country_iso2,
            "region_label": self.region_label,
            "asset_class": self.asset_class,
            "macro_regime": self.macro_regime,
            "demand_profile": self.demand_profile,
            "predictive_anchors": self.predictive_anchors,
            "spatial_microstructure": self.spatial_microstructure,
            "topological_void_polygons": self.topological_void_polygons,
            "land_candidates": self.land_candidates,
            "clusters": self.clusters,
            "arbitrage_matrix": self.arbitrage_matrix,
            "optimal_portfolio": self.optimal_portfolio,
            "portfolio_summary": self.portfolio_summary,
            "kg_graft_summary": self.kg_graft_summary,
            "stage_status": self.stage_status,
            "agent_reports": self.agent_reports,
            "circuit_breaker": self.circuit_breaker,
            "aborted": self.aborted,
            "skipped_stages": self.skipped_stages,
            "errors": self.errors,
            "counts": {
                "anchors": len(self.predictive_anchors),
                "voids": len(self.topological_void_polygons),
                "candidates": len(self.land_candidates),
                "active_candidates": len(
                    [c for c in self.land_candidates if not c.get("dropped_by_geo_audit")]
                ),
                "clusters": len(self.clusters),
                "portfolio_sites": len(self.optimal_portfolio),
            },
        }


class LandDiscoveryOrchestrator:
    """Chains the 5-step LandIntel Discovery DAG over a shared state dict.

    Usage::

        orch = LandDiscoveryOrchestrator()
        result = await orch.run(country_iso2="MY", region_label="Region A",
                                asset_class="industrial_land")
        print(result["counts"], result["stage_status"])

    A custom ``kg_store`` (e.g. a test stub) can be injected; it is forwarded to
    Stage 5 so entity resolution writes against it instead of a live Neo4j."""

    def __init__(self, *, kg_store: Any | None = None, cell_state_dir: Any | None = None) -> None:
        self._macro_regime = MacroRegimeAgent()
        self._catalyst_scout = CatalystScoutAgent()
        self._modular_site_scout = ModularSiteScoutAgent()
        self._demand_signal = DemandSignalAgent()
        self._tod_premium_analyst = TODPremiumAnalystAgent()
        self._spatial_microstructure = SpatialMicrostructureAgent()
        self._topology_void = TopologyVoidAgent()
        self._market_sweep = MarketSweepAgent()
        self._listing_deep_extract = ListingDeepExtractor()
        self._coordinate_enrichment = CoordinateEnrichmentAgent()
        self._geo_audit_vision = GeoAuditVisionAgent()
        self._temporal_change_detector = TemporalChangeDetector()
        self._street_view_audit = StreetViewAuditAgent()
        self._title_encumbrance = TitleAndEncumbranceAgent()
        self._regulatory_zoning_fast_track = RegulatoryZoningFastTrackAgent()
        self._utility_infrastructure = UtilityInfrastructureAgent()
        self._construction_cost_intelligence = ConstructionCostIntelligenceAgent()
        self._modular_clustering = ModularClusteringAgent()
        self._competitor_site = CompetitorSiteAgent()
        self._owner_network_analyst = OwnerNetworkAnalystAgent()
        self._spatial_arbitrage = SpatialArbitrageAgent()
        self._financing_structure = FinancingStructureAgent()
        self._portfolio_assembly = PortfolioAssemblyAgent()
        self._relational_kg_graft = RelationalKGGraftAgent(kg_store=kg_store)
        self._cell_state_dir = cell_state_dir
        self._agents = {
            "macro_regime": self._macro_regime,
            "catalyst_scout": self._catalyst_scout,
            "modular_site_scout": self._modular_site_scout,
            "demand_signal": self._demand_signal,
            "tod_premium_analyst": self._tod_premium_analyst,
            "spatial_microstructure": self._spatial_microstructure,
            "topology_void": self._topology_void,
            "market_sweep": self._market_sweep,
            "listing_deep_extract": self._listing_deep_extract,
            "coordinate_enrichment": self._coordinate_enrichment,
            "geo_audit_vision": self._geo_audit_vision,
            "temporal_change_detector": self._temporal_change_detector,
            "street_view_audit": self._street_view_audit,
            "title_encumbrance": self._title_encumbrance,
            "regulatory_zoning_fast_track": self._regulatory_zoning_fast_track,
            "utility_infrastructure": self._utility_infrastructure,
            "construction_cost_intelligence": self._construction_cost_intelligence,
            "modular_clustering": self._modular_clustering,
            "competitor_site": self._competitor_site,
            "owner_network_analyst": self._owner_network_analyst,
            "spatial_arbitrage": self._spatial_arbitrage,
            "financing_structure": self._financing_structure,
            "portfolio_assembly": self._portfolio_assembly,
            "relational_kg_graft": self._relational_kg_graft,
        }
        # Phase 2 — flag-gated catalog governance (REOS_CATALOG_GOVERNS_DISCOVERY).
        # Inject each stage's (tier, role, system_prompt) definition so a stage's
        # `_resolve_llm` / `_with_role` can honour it. Never reorders `_STAGES` and
        # never touches topology — a stage without a `LandStageAgent` base (e.g.
        # TopologyVoidAgent) is simply skipped. Flag OFF → no injection → legacy.
        self._inject_catalog_definitions()

    def _inject_catalog_definitions(self) -> None:
        """Feed each stage its catalog (tier, role, system_prompt) when the flag
        is on. Fail-soft: any catalog error leaves the stages on their legacy
        builders/prompts, so discovery is never blocked by governance."""
        from src.runtime.backbone_flags import backbone_flag_enabled

        if not backbone_flag_enabled("REOS_CATALOG_GOVERNS_DISCOVERY"):
            return
        try:
            from src.agentic_layer.assistant.swarm.registry import load_stage_agents

            stage_defs = load_stage_agents()
        except Exception as exc:  # noqa: BLE001 — governance must never abort a run
            logger.warning("catalog stage definitions unavailable (%s); legacy stages.", exc)
            return
        for stage, agent in self._agents.items():
            spec = stage_defs.get(stage)
            if spec is None or not hasattr(agent, "apply_catalog_definition"):
                continue
            tier, role, system_prompt = spec
            try:
                agent.apply_catalog_definition(tier, role, system_prompt)
            except Exception as exc:  # noqa: BLE001
                logger.warning("failed to inject catalog def for stage %s (%s).", stage, exc)

    # ── Public API ──────────────────────────────────────────────────────────

    async def run(
        self,
        country_iso2: str = "MY",
        region_label: str = "",
        asset_class: str = "",
        anchor: dict[str, Any] | tuple[float, float] | None = None,
        *,
        run_ref: str = "",
        user_prompt: str = "",
    ) -> dict[str, Any]:
        """Execute the 5-step DAG for one (asset_class × region cell).

        Returns ``DiscoveryRunContext.to_result()`` — a structured, never-None
        dict with per-stage status. ``anchor`` (optional) seeds Stage 1 with a
        known catalyst/coordinate (e.g. when the swarm cell already carries a
        provided anchor site) so discovery can skip macro-scouting."""
        country = coerce_country_iso2(country_iso2, default="MY")
        ac = (asset_class or "").strip().lower()
        # Tier-1.4 — derive the cell's deterministic identity from its location
        # (anchor coords → H3 cell, falling back to rounded lat/lon). When
        # idempotency is enabled and the caller didn't pin a run_ref, the run
        # adopts the deterministic per-cell run_ref so same-day re-runs collapse.
        cell_lat, cell_lon = _anchor_latlon(anchor)
        cell_h3 = _h3_cell_for(cell_lat, cell_lon)
        self._cell_lookup_key = cell_key(
            country_iso2=country,
            asset_class=ac,
            h3_cell=cell_h3,
            latitude=cell_lat,
            longitude=cell_lon,
        )
        if not run_ref and _truthy_env("REOS_DISCOVERY_CELL_IDEMPOTENCY"):
            run_ref = deterministic_run_ref(
                country_iso2=country,
                asset_class=ac,
                h3_cell=cell_h3,
                latitude=cell_lat,
                longitude=cell_lon,
            )
        ctx = DiscoveryRunContext(
            run_ref=run_ref or _generate_run_ref(),
            country_iso2=country,
            region_label=region_label,
            asset_class=ac,
        )

        state: dict[str, Any] = {
            "run_ref": ctx.run_ref,
            "country_iso2": country,
            "region_label": region_label,
            "asset_class": ctx.asset_class,
            "user_prompt": user_prompt,
        }
        seeded = _seed_anchor(anchor, country)
        if seeded is not None:
            # A provided anchor pre-populates Stage 1's output; the scout still
            # runs and merges any it finds.
            state["seed_anchor"] = seeded

        # Tier-1.4 — cell-level idempotency: if this (asset_class, h3_cell, day)
        # cell already completed today, skip re-running it and return the marker.
        done = self._completed_cell_result(ctx)
        if done is not None:
            logger.info(
                "LandIntel discovery cell already completed today (run_ref=%s) — skipping.",
                done.get("run_ref"),
            )
            return done

        # Tier-1.4 — atomic claim closes the check→execute→mark TOCTOU gap: if a
        # concurrent worker already owns this cell, skip instead of double-running
        # it (duplicate provider/LLM spend). No-op unless idempotency is enabled.
        if _truthy_env("REOS_DISCOVERY_CELL_IDEMPOTENCY") and not self._claim_cell(ctx):
            logger.info(
                "LandIntel discovery cell claimed by a concurrent worker "
                "(run_ref=%s) — skipping to avoid duplicate spend.",
                ctx.run_ref,
            )
            return self._skip_result(ctx, "skipped_claimed")

        # Tier-2 — durable, resumable execution via the LangGraph checkpointer
        # (opt-in REOS_DISCOVERY_DURABLE=1). Graceful fallback to the in-memory
        # loop when langgraph/checkpointer can't build, so the offline default is
        # unaffected. The circuit-breaker + adaptive routing run inside the stage
        # path either way.
        self._breaker = DiscoveryCircuitBreaker()
        ran_durable = False
        try:
            from src.runtime.discovery_durable_runtime import (
                DurableDiscoveryRuntime,
                durable_enabled,
            )

            if durable_enabled():
                ran_durable = await DurableDiscoveryRuntime(self, ctx, state).run()
        except Exception as exc:  # noqa: BLE001 — durable wrapper must never abort the run
            logger.warning("Durable discovery runtime failed (%s) — in-memory fallback.", exc)
            ran_durable = False

        if not ran_durable:
            await self._execute_stages_inmemory(ctx, state)

        # Tier-1.4 — stamp the completed-cell marker so a same-day re-run skips.
        if not ctx.aborted:
            self._mark_cell_done(ctx)

        logger.info(
            "LandIntel discovery complete (run_ref=%s, %s/%s): %d anchors, %d voids, %d candidates%s",
            ctx.run_ref, country, ctx.asset_class or "any", len(ctx.predictive_anchors),
            len(ctx.topological_void_polygons), len(ctx.land_candidates),
            " [ABORTED by circuit breaker]" if ctx.aborted else "",
        )
        return ctx.to_result()

    # ── in-memory stage loop (default; durable runtime falls back to this) ────

    async def _execute_stages_inmemory(
        self, ctx: DiscoveryRunContext, state: dict[str, Any]
    ) -> None:
        """Run the 5 stages sequentially with adaptive routing + the per-stage
        circuit-breaker check. This is the default path and the fallback the
        durable runtime drops to when langgraph/checkpointer is unavailable."""
        for stage in _STAGES:
            # Tier-2 — adaptive stage routing: skip a stage whose upstream signal
            # makes it a no-op (e.g. TDA on a trivially-sparse anchor set).
            skip_reason = self._adaptive_skip_reason(stage, ctx)
            if skip_reason is not None:
                ctx.skipped_stages.append(stage)
                ctx.stage_status[stage] = "skipped"
                logger.info("LandIntel DAG [%s] skipped (adaptive routing): %s", stage, skip_reason)
                continue

            await self._run_stage(ctx, stage, state)

            # Tier-1.1 — live discovery circuit breaker: between stages, abort the
            # run cleanly if a provider's rolling failure rate spiked.
            if self._check_breaker_after_stage(ctx, stage):
                break

    def _check_breaker_after_stage(self, ctx: DiscoveryRunContext, stage: str) -> bool:
        """Evaluate the per-run discovery breaker after ``stage``. Returns True
        when the run should abort (sets ``ctx.aborted`` + records the verdict).
        Shared by the in-memory loop and the durable graph node."""
        breaker = getattr(self, "_breaker", None)
        if breaker is None:
            breaker = self._breaker = DiscoveryCircuitBreaker()
        verdict = breaker.evaluate()
        if not (verdict.trip or verdict.disabled_escape_hatch):
            return False
        ctx.circuit_breaker = verdict.to_dict()
        if verdict.trip:
            ctx.aborted = True
            ctx.errors.append("discovery_circuit_breaker: " + "; ".join(verdict.reasons))
            logger.error(
                "LandIntel discovery ABORTED after [%s] — provider breaker tripped: %s",
                stage, "; ".join(verdict.reasons),
            )
            return True
        logger.critical(
            "LandIntel discovery breaker would have tripped after [%s] but "
            "REOS_DISCOVERY_CIRCUIT_BREAKER_DISABLE=1 — continuing (flagged): %s",
            stage, "; ".join(verdict.reasons),
        )
        return False

    # ── adaptive stage routing (Tier-2) ──────────────────────────────────────

    #: Below this anchor count, persistent-homology void detection is meaningless
    #: (the TopologyVoid engine itself needs ≥8 density points), so Stage 2 is
    #: skipped when there are too few anchors to seed a usable point cloud.
    _MIN_ANCHORS_FOR_TDA = 1

    def _adaptive_skip_reason(self, stage: str, ctx: DiscoveryRunContext) -> str | None:
        """Return a human reason to skip ``stage`` by upstream signal, else None.

        Opt-in via ``REOS_DISCOVERY_ADAPTIVE_ROUTING=1`` (off by default so the
        empty/offline run executes all 5 stages exactly as before). Conservative:
        only skips when the stage is provably a no-op given upstream output."""
        if not _truthy_env("REOS_DISCOVERY_ADAPTIVE_ROUTING"):
            return None
        if stage == "topology_void":
            anchors = len(ctx.predictive_anchors)
            if anchors < self._MIN_ANCHORS_FOR_TDA:
                return f"trivially-sparse anchor set ({anchors} anchors) — no point cloud to analyse"
        return None

    # ── cell-level idempotency (Tier-1.4) ────────────────────────────────────

    def _completed_cell_result(self, ctx: DiscoveryRunContext) -> dict[str, Any] | None:
        """Return a recorded result if this cell already completed today, else None.

        Off by default; opt-in via ``REOS_DISCOVERY_CELL_IDEMPOTENCY=1`` so the
        empty/offline run is unchanged. Fail-soft: a ledger read error returns
        None (re-run rather than skip)."""
        if not _truthy_env("REOS_DISCOVERY_CELL_IDEMPOTENCY"):
            return None
        key = getattr(self, "_cell_lookup_key", "")
        if not key:
            return None
        marker = get_completed(key, state_dir=self._cell_state_dir)
        if not marker:
            return None
        # Re-surface the recorded summary as a structured skip result so the
        # desk records the (already-done) cell rather than re-discovering it.
        return self._skip_result(
            ctx,
            "skipped_idempotent",
            run_ref=marker.get("run_ref", ctx.run_ref),
            counts=dict(
                marker.get(
                    "counts",
                    {"anchors": 0, "voids": 0, "candidates": 0, "active_candidates": 0},
                )
            ),
        )

    def _skip_result(
        self,
        ctx: DiscoveryRunContext,
        stage_status: str,
        *,
        run_ref: str | None = None,
        counts: dict[str, int] | None = None,
    ) -> dict[str, Any]:
        """Structured no-op result for a cell that was skipped (already completed
        today, or claimed by a concurrent worker) — same shape as a real run so
        the desk records it uniformly."""
        return {
            "run_ref": run_ref or ctx.run_ref,
            "country_iso2": ctx.country_iso2,
            "region_label": ctx.region_label,
            "asset_class": ctx.asset_class,
            "macro_regime": {},
            "demand_profile": {},
            "predictive_anchors": [],
            "topological_void_polygons": [],
            "land_candidates": [],
            "clusters": [],
            "arbitrage_matrix": [],
            "optimal_portfolio": [],
            "portfolio_summary": {},
            "kg_graft_summary": {},
            "stage_status": {s: stage_status for s in _STAGES},
            "agent_reports": {},
            "circuit_breaker": {},
            "aborted": False,
            "skipped_stages": list(_STAGES),
            "errors": [],
            "idempotent_skip": True,
            "counts": counts
            or {"anchors": 0, "voids": 0, "candidates": 0, "active_candidates": 0},
        }

    def _claim_cell(self, ctx: DiscoveryRunContext) -> bool:
        """Atomically claim this cell (idempotency path). True iff we may run it."""
        key = getattr(self, "_cell_lookup_key", "")
        if not key:
            return True  # no key → can't dedupe; run (at-least-once)
        return try_claim(key, state_dir=self._cell_state_dir)

    def _mark_cell_done(self, ctx: DiscoveryRunContext) -> None:
        """Stamp the completed-cell marker (no-op unless idempotency is on)."""
        if not _truthy_env("REOS_DISCOVERY_CELL_IDEMPOTENCY"):
            return
        key = getattr(self, "_cell_lookup_key", "")
        if not key:
            return
        result = ctx.to_result()
        mark_completed(
            key,
            {
                "run_ref": ctx.run_ref,
                "asset_class": ctx.asset_class,
                "country_iso2": ctx.country_iso2,
                "region_label": ctx.region_label,
                "counts": result.get("counts", {}),
            },
            state_dir=self._cell_state_dir,
        )

    # ── valuation (pre-graft) ────────────────────────────────────────────────

    def _specialist_for(self, asset_class: str) -> Any | None:
        """The valuation specialist for ``asset_class`` (cached, per orchestrator)."""
        cache = getattr(self, "_specialist_cache", None)
        if cache is None:
            cache = self._specialist_cache = {}
        key = (asset_class or "").strip().lower()
        if key not in cache:
            try:
                from src.agentic_layer.specialists._factory import get_specialist_for

                cache[key] = get_specialist_for(key)
            except Exception as exc:  # noqa: BLE001 — valuation must never abort a run
                logger.debug("No valuation specialist for %r: %s", key, exc)
                cache[key] = None
        return cache[key]

    def _value_candidates(self, ctx: DiscoveryRunContext, state: dict[str, Any]) -> None:
        """Score each discovered candidate with the asset-class valuation specialist,
        writing ``gdv`` / ``investment_score`` / ``valuation_reasoning`` /
        ``valuation_tier`` onto the candidate dict so the downstream KG-graft
        persists real economics (previously always ``None``).

        Uses ``verdict.inputs["investment_score"]`` — the computed score — not
        ``verdict.confidence`` (the desk block's bug). Fail-soft per candidate;
        opt out entirely with ``REOS_DISCOVERY_VALUATION=0``."""
        if os.getenv("REOS_DISCOVERY_VALUATION", "1").strip().lower() in {
            "0", "false", "no", "off",
        }:
            return
        candidates = ctx.land_candidates
        if not candidates:
            return
        specialist = self._specialist_for(ctx.asset_class)
        if specialist is None:
            return
        valued = 0
        for c in candidates:
            if not isinstance(c, dict):
                continue
            try:
                verdict = specialist.estimate_land_value(c)
            except Exception as exc:  # noqa: BLE001 — one bad valuation must not break the run
                logger.debug("Valuation failed for a candidate: %s", exc)
                continue
            c["gdv"] = verdict.estimated_gdv
            score = (verdict.inputs or {}).get("investment_score")
            c["investment_score"] = score if score is not None else verdict.confidence
            if verdict.reasoning:
                c["valuation_reasoning"] = verdict.reasoning
            if verdict.tier is not None:
                c["valuation_tier"] = getattr(verdict.tier, "value", str(verdict.tier))
            valued += 1
        if valued:
            state["land_candidates"] = candidates
            ctx.agent_reports["valuation"] = {
                "agent_name": "valuation",
                "status": "ok",
                "summary": f"scored {valued}/{len(candidates)} candidates",
            }
            logger.info(
                "LandIntel valuation: scored %d/%d candidates for %s.",
                valued, len(candidates), ctx.asset_class or "any",
            )

    # ── stage runner ───────────────────────────────────────────────────────

    def _skip_known_candidates(self, ctx: DiscoveryRunContext, state: dict[str, Any]) -> None:
        """Drop candidates already persisted in the KG before the paid Google
        enrichment stages — the single biggest discovery cost saver on overlapping
        sweeps.

        A candidate's parcel identity fields (``h3_index`` / ``lot_id`` /
        ``candidate_id`` / ``listing_url``) are **frozen** after
        ``listing_deep_extract`` — coordinate_enrichment only fills missing
        lat/lon and geo_audit_vision only adds elevation/routing/vision — so the
        ``parcel_uuid5`` computed here is byte-identical to the one Stage 5
        (relational_kg_graft) will compute. A ``get_entity`` hit therefore means
        *this exact parcel* is already in the KG (persisted by an earlier
        overlapping cell or a prior run), so paying Google to geocode + audit it
        again is pure waste — skip it.

        Opt-in via ``REOS_DISCOVERY_PREENRICH_DEDUP=1`` (off by default so the
        offline/empty path is unchanged). Fail-soft throughout: no store, a not-
        ready store, or any per-candidate error keeps the candidate (at-least-once
        — we never drop a parcel we can't prove is a duplicate)."""
        if not _truthy_env("REOS_DISCOVERY_PREENRICH_DEDUP"):
            return
        candidates = list(state.get("land_candidates") or [])
        if not candidates:
            return
        try:
            store = self._relational_kg_graft._get_store()
        except Exception:  # noqa: BLE001 — never fail the DAG on store init
            store = None
        if not RelationalKGGraftAgent._store_ready(store):
            return
        kept: list[dict[str, Any]] = []
        skipped = 0
        for c in candidates:
            try:
                c.setdefault("country_iso2", ctx.country_iso2)
                entity_id = RelationalKGGraftAgent._parcel_entity_id(c)
                if store.get_entity(entity_id) is not None:
                    skipped += 1
                    continue
            except Exception:  # noqa: BLE001 — fail-soft: keep the candidate
                pass
            kept.append(c)
        if skipped:
            ctx.land_candidates = kept
            state["land_candidates"] = kept
            logger.info(
                "LandIntel pre-enrichment dedup: %d/%d candidate(s) already in the KG "
                "— skipping their Google geocode + vision-audit; %d new to enrich.",
                skipped,
                len(candidates),
                len(kept),
            )

    def _cadastre_adapter_for(self, country_iso2: str | None) -> Any:
        """The country's cadastre adapter (cached per run), or None. Country-agnostic
        + fail-soft: no pack / no cadastre config / build error → None (no-op)."""
        cache = getattr(self, "_cadastre_cache", None)
        if cache is None:
            cache = self._cadastre_cache = {}
        key = (country_iso2 or "").upper()
        if key in cache:
            return cache[key]
        adapter = None
        try:
            from src.agentic_layer.services.cadastre import adapter_for_country
            from src.agentic_layer.services.country_pack import load_country_pack

            pack = load_country_pack(key) if key else None
            adapter = adapter_for_country(pack) if pack is not None else None
        except Exception as exc:  # noqa: BLE001 — cadastre is optional, never fatal
            logger.debug("Cadastre adapter build failed for %s: %s", key, exc)
        cache[key] = adapter
        return adapter

    def _enrich_with_cadastre(self, ctx: DiscoveryRunContext, state: dict[str, Any]) -> None:
        """Resolve candidates to authoritative government parcels before the paid
        vision audit + persistence (opt-in ``REOS_CADASTRE_ENABLED``). Uses whatever
        cadastre the country declares; unconfigured countries are a silent no-op."""
        if not _truthy_env("REOS_CADASTRE_ENABLED"):
            return
        candidates = state.get("land_candidates") or []
        if not candidates:
            return
        adapter = self._cadastre_adapter_for(ctx.country_iso2)
        if adapter is None:
            return
        from src.agentic_layer.services.cadastre.enrichment import enrich_candidate

        enriched = 0
        for c in candidates:
            try:
                if enrich_candidate(c, adapter):
                    enriched += 1
            except Exception:  # noqa: BLE001 — one bad parcel can't halt the pass
                pass
        if enriched:
            logger.info(
                "LandIntel cadastre: resolved %d/%d candidate(s) to authoritative parcels (%s).",
                enriched,
                len(candidates),
                adapter.authority or adapter.protocol,
            )

    def _score_modular(self, ctx: DiscoveryRunContext, state: dict[str, Any]) -> None:
        """Deterministic modular-home suitability score + reasons per candidate
        (opt-in ``REOS_MODULAR_FOCUS``) — the guiding business framing, feeding both
        ranking and the investment-thesis reasoning. No LLM, no money."""
        if not _truthy_env("REOS_MODULAR_FOCUS"):
            return
        candidates = state.get("land_candidates") or []
        if not candidates:
            return
        from src.agentic_layer.services.modular_suitability import score_modular_suitability

        for c in candidates:
            try:
                s = score_modular_suitability(c)
                c["modular_suitability_score"] = s.score
                c["modular_suitability_reasons"] = s.reasons
                c["modular_suitable"] = s.suitable
            except Exception:  # noqa: BLE001 — scoring must never halt the pass
                pass

    def _write_theses(self, ctx: DiscoveryRunContext, state: dict[str, Any]) -> None:
        """Attach a modular-home investment thesis to each candidate (opt-in
        ``REOS_DISCOVERY_THESIS``). The thesis EXPLAINS the deterministic figures
        (money read-only) — the coherent 'why here', not a fact list. Fail-soft."""
        if not _truthy_env("REOS_DISCOVERY_THESIS"):
            return
        candidates = state.get("land_candidates") or []
        if not candidates:
            return
        agent = getattr(self, "_thesis_agent", None)
        if agent is None:
            from src.agentic_layer.agents.modular_investment_thesis_agent import (
                ModularInvestmentThesisAgent,
            )

            agent = self._thesis_agent = ModularInvestmentThesisAgent()
        written = 0
        for c in candidates:
            try:
                thesis = agent.generate_thesis(c)
            except Exception:  # noqa: BLE001 — reasoning must never halt the pass
                thesis = None
            if thesis:
                c["investment_thesis"] = thesis
                c["assessment_summary"] = thesis  # richer than the deterministic string
                written += 1
        if written:
            logger.info(
                "LandIntel thesis: wrote %d/%d modular-home investment thesis(es).",
                written,
                len(candidates),
            )

    async def _run_stage(self, ctx: DiscoveryRunContext, stage: str, state: dict[str, Any]) -> None:
        agent = self._agents[stage]
        try:
            logger.info("LandIntel DAG [%s] starting (run_ref=%s).", stage, ctx.run_ref)
            # Pre-enrichment dedup: drop candidates already in the KG BEFORE the
            # two paid Google stages (coordinate_enrichment + geo_audit_vision) so
            # we never re-geocode / re-vision-audit a parcel a prior overlapping
            # cell or run already persisted.
            if stage == "coordinate_enrichment":
                self._skip_known_candidates(ctx, state)
            # Cadastre enrich+verify: right after coordinate_enrichment, resolve each
            # candidate to its authoritative government parcel (boundary/area/use/ref)
            # and snap to the parcel centroid (geocode_source="cadastre") — the
            # authority + accuracy layer over listing data. Opt-in, country-agnostic.
            if stage == "geo_audit_vision":
                self._enrich_with_cadastre(ctx, state)
                self._score_modular(ctx, state)
            # Value candidates immediately BEFORE the KG-graft stage persists them,
            # so the graft writes real GDV/investment scores (it reads c["gdv"] /
            # c["investment_score"]). This is the correct home for valuation: the
            # desk-level block never fired (the live discovery result returns a
            # candidate *count*, not the list, and ran after the graft anyway).
            if stage == "relational_kg_graft":
                self._value_candidates(ctx, state)
                # Investment-thesis reasoning runs AFTER valuation (needs the
                # deterministic gdv/investment_score) and BEFORE the graft persists.
                self._write_theses(ctx, state)
            result = await agent.execute(state)

            if stage == "macro_regime":
                ctx.macro_regime = dict(result.get("macro_regime", {}))
                state["macro_regime"] = ctx.macro_regime
                # Propagate demand_regime so downstream agents read it from state
                if ctx.macro_regime.get("demand_regime"):
                    state["demand_regime"] = ctx.macro_regime["demand_regime"]
            elif stage == "modular_site_scout":
                # Merges modular-specific candidates into the shared pool
                ctx.land_candidates = list(result.get("land_candidates", ctx.land_candidates))
                state["land_candidates"] = ctx.land_candidates
            elif stage == "demand_signal":
                # Demand profile: used by spatial_arbitrage and financing_structure
                ctx.demand_profile = dict(result.get("demand_profile", ctx.demand_profile))
                state["demand_profile"] = ctx.demand_profile
                if ctx.demand_profile.get("demand_regime"):
                    state["demand_regime"] = ctx.demand_profile["demand_regime"]
            elif stage == "tod_premium_analyst":
                # TOD premium annotated on each candidate in-place
                ctx.land_candidates = list(result.get("land_candidates", ctx.land_candidates))
                state["land_candidates"] = ctx.land_candidates
            elif stage == "catalyst_scout":
                anchors = list(result.get("predictive_anchors", []))
                seed = state.get("seed_anchor")
                if seed is not None and seed not in anchors:
                    anchors.insert(0, seed)
                ctx.predictive_anchors = anchors
                state["predictive_anchors"] = anchors
            elif stage == "spatial_microstructure":
                ctx.spatial_microstructure = dict(result)
                state["spatial_microstructure"] = result
                # Merge accessibility density seeds into the TDA point cloud
                seeds = result.get("density_seeds", [])
                if seeds:
                    state.setdefault("tda_seed_points", []).extend(seeds)
            elif stage == "topology_void":
                ctx.topological_void_polygons = list(result.get("topological_void_polygons", []))
                state["topological_void_polygons"] = ctx.topological_void_polygons
            elif stage == "market_sweep":
                candidates = list(result.get("land_candidates", []))
                # Tag provenance so the KG graft keeps only genuine market
                # listings. A candidate is a `real_listing` only if it carries a
                # per-parcel economic signal (price/area/asking price) OR is an
                # individual listing detail page that is NOT an aggregator/index
                # page. Aggregator/search-results pages (e.g. "4695 Industrial
                # Lands for Sale…") and dataless void points → `synthetic_void`,
                # which the graft filters — they no longer pollute the KG.
                for c in candidates:
                    c["provenance"] = _classify_provenance(c)
                    if c["provenance"] == "synthetic_void":
                        c["warning"] = (
                            "No per-parcel market signal (aggregator/index page or "
                            "TDA-derived void point) — excluded from KG persistence."
                        )
                ctx.land_candidates = candidates
                state["land_candidates"] = candidates
            elif stage == "listing_deep_extract":
                ctx.land_candidates = list(result.get("land_candidates", ctx.land_candidates))
                # Promote: a page that gained real economics via the deep extractor
                # (price/area) is upgraded to `real_listing` even if the pre-extract
                # tag was conservative.
                for c in ctx.land_candidates:
                    if c.get("provenance") == "synthetic_void" and (
                        _coerce_pos(c.get("price_per_sqm")) or _coerce_pos(c.get("area_sqm"))
                        or _coerce_pos(c.get("total_asking_price"))
                    ):
                        c["provenance"] = "real_listing"
                        c.pop("warning", None)
                state["land_candidates"] = ctx.land_candidates
            elif stage == "coordinate_enrichment":
                ctx.land_candidates = list(result.get("land_candidates", ctx.land_candidates))
                state["land_candidates"] = ctx.land_candidates
            elif stage == "geo_audit_vision":
                ctx.land_candidates = list(result.get("land_candidates", ctx.land_candidates))
                state["land_candidates"] = ctx.land_candidates
            elif stage == "temporal_change_detector":
                ctx.land_candidates = list(result.get("land_candidates", ctx.land_candidates))
                state["land_candidates"] = ctx.land_candidates
            elif stage == "street_view_audit":
                ctx.land_candidates = list(result.get("land_candidates", ctx.land_candidates))
                state["land_candidates"] = ctx.land_candidates
            elif stage == "title_encumbrance":
                ctx.land_candidates = list(result.get("land_candidates", ctx.land_candidates))
                state["land_candidates"] = ctx.land_candidates
            elif stage == "regulatory_zoning_fast_track":
                ctx.land_candidates = list(result.get("land_candidates", ctx.land_candidates))
                state["land_candidates"] = ctx.land_candidates
            elif stage == "utility_infrastructure":
                ctx.land_candidates = list(result.get("land_candidates", ctx.land_candidates))
                state["land_candidates"] = ctx.land_candidates
            elif stage == "construction_cost_intelligence":
                ctx.land_candidates = list(result.get("land_candidates", ctx.land_candidates))
                state["land_candidates"] = ctx.land_candidates
                if result.get("country_capex_profile"):
                    state["country_capex_profile"] = result["country_capex_profile"]
            elif stage == "modular_clustering":
                ctx.land_candidates = list(result.get("land_candidates", ctx.land_candidates))
                state["land_candidates"] = ctx.land_candidates
                ctx.clusters = list(result.get("clusters", ctx.clusters))
                state["clusters"] = ctx.clusters
            elif stage == "competitor_site":
                ctx.land_candidates = list(result.get("land_candidates", ctx.land_candidates))
                state["land_candidates"] = ctx.land_candidates
            elif stage == "owner_network_analyst":
                ctx.land_candidates = list(result.get("land_candidates", ctx.land_candidates))
                state["land_candidates"] = ctx.land_candidates
                if result.get("owner_network"):
                    state["owner_network"] = result["owner_network"]
            elif stage == "spatial_arbitrage":
                ctx.land_candidates = list(result.get("land_candidates", ctx.land_candidates))
                state["land_candidates"] = ctx.land_candidates
                ctx.arbitrage_matrix = list(result.get("arbitrage_matrix", ctx.arbitrage_matrix))
                state["arbitrage_matrix"] = ctx.arbitrage_matrix
            elif stage == "financing_structure":
                ctx.land_candidates = list(result.get("land_candidates", ctx.land_candidates))
                state["land_candidates"] = ctx.land_candidates
                ctx.clusters = list(result.get("clusters", ctx.clusters))
                state["clusters"] = ctx.clusters
                if result.get("country_financing_profile"):
                    state["country_financing_profile"] = result["country_financing_profile"]
            elif stage == "portfolio_assembly":
                ctx.optimal_portfolio = list(result.get("optimal_portfolio", ctx.optimal_portfolio))
                state["optimal_portfolio"] = ctx.optimal_portfolio
                ctx.portfolio_summary = dict(result.get("portfolio_summary", ctx.portfolio_summary))
                state["portfolio_summary"] = ctx.portfolio_summary
                # Passthrough: annotated candidates (portfolio_rank, in_optimal_portfolio)
                ctx.land_candidates = list(result.get("land_candidates", ctx.land_candidates))
                state["land_candidates"] = ctx.land_candidates
            elif stage == "relational_kg_graft":
                ctx.kg_graft_summary = dict(result.get("kg_graft_summary", {}))

            report = (result.get("agent_reports", {}) or {}).get(stage, {})
            if report:
                ctx.agent_reports[stage] = report
            ctx.stage_status[stage] = str(report.get("status", "ok"))
            logger.info("LandIntel DAG [%s] complete (status=%s).", stage, ctx.stage_status[stage])
        except Exception as exc:  # noqa: BLE001 — DAG continues through non-fatal failures
            logger.error("LandIntel DAG [%s] FAILED: %s", stage, exc)
            ctx.errors.append(f"{stage}: {exc}")
            ctx.stage_status[stage] = "error"
            ctx.agent_reports[stage] = {
                "agent_name": stage,
                "status": "error",
                "summary": str(exc),
            }


# ── helpers ──────────────────────────────────────────────────────────────────

def _coerce_pos(value: Any) -> float | None:
    """A positive float from a candidate economic field, else None."""
    try:
        f = float(value)
    except (TypeError, ValueError):
        return None
    return f if f > 0 else None


# Titles that betray an aggregator / search-results / index page rather than a
# single parcel: a leading result count ("4695 Industrial Lands …"), or plural
# "…for sale/rent" phrasing over listings/properties/results.
_AGGREGATOR_TITLE_RE = re.compile(
    r"(^\s*[\d,]{2,}\s)|(\b(lands|properties|listings|results|homes)\b.{0,40}\bfor\s+(sale|rent)\b)",
    re.IGNORECASE,
)
# URL paths that are search/index rather than a listing detail (detail pages
# carry a numeric listing id token).
_INDEX_URL_RE = re.compile(r"(/search|[?&]q=|/property-for-sale|/for-sale/?$|/listings?/?$)", re.IGNORECASE)
_LISTING_ID_RE = re.compile(r"/\d{5,}(?:[/\-_.]|$)")


def _is_aggregator_page(cand: dict[str, Any]) -> bool:
    """Heuristic: is this candidate an aggregator/index/search page (not a parcel)?

    Keys only on data already present on the candidate (title/url) — no new fetch.
    Conservative: a candidate with a real per-parcel economic signal is never an
    aggregator, and a detail URL carrying a listing-id is treated as individual.
    """
    if _coerce_pos(cand.get("price_per_sqm")) or _coerce_pos(cand.get("area_sqm")) or _coerce_pos(cand.get("total_asking_price")):
        return False
    title = str(cand.get("title") or "")
    url = str(cand.get("listing_url") or "")
    if _LISTING_ID_RE.search(url):
        return False
    return bool(_AGGREGATOR_TITLE_RE.search(title) or _INDEX_URL_RE.search(url))


def _classify_provenance(cand: dict[str, Any]) -> str:
    """`real_listing` iff a genuine per-parcel signal OR an individual listing
    detail page (not an aggregator/index page); else `synthetic_void`."""
    has_economics = bool(
        _coerce_pos(cand.get("price_per_sqm"))
        or _coerce_pos(cand.get("area_sqm"))
        or _coerce_pos(cand.get("total_asking_price"))
    )
    if has_economics:
        return "real_listing"
    if cand.get("listing_url") and not _is_aggregator_page(cand):
        return "real_listing"
    return "synthetic_void"


def _generate_run_ref() -> str:
    # Salt the UTC-second timestamp with a short random suffix. Without the salt,
    # the swarm's concurrent fan-out (up to region_concurrency × desks desks
    # firing in the same wall-clock second) produced *identical* run_refs — a
    # collision that corrupted every downstream consumer keying on run_ref as
    # unique (void cache, cell ledger, KG-graft attribution, artifact dirs).
    return f"{datetime.now(UTC).strftime('%Y%m%dT%H%M%SZ')}-{uuid4().hex[:8]}"


def _truthy_env(name: str) -> bool:
    return os.getenv(name, "0").strip().lower() in {"1", "true", "yes", "on", "enabled"}


def _anchor_latlon(
    anchor: dict[str, Any] | tuple[float, float] | None,
) -> tuple[float | None, float | None]:
    """Best-effort (lat, lon) from a provided anchor (tuple or dict)."""
    if anchor is None:
        return None, None
    lat = lon = None
    if isinstance(anchor, (tuple, list)) and len(anchor) >= 2:
        lat, lon = anchor[0], anchor[1]
    elif isinstance(anchor, dict):
        lat = anchor.get("lat", anchor.get("latitude"))
        lon = anchor.get("lon", anchor.get("longitude"))
    try:
        return (float(lat), float(lon)) if lat is not None and lon is not None else (None, None)
    except (TypeError, ValueError):
        return None, None


def _h3_cell_for(lat: float | None, lon: float | None, res: int = 7) -> str | None:
    """Coarse H3 cell (res 7 ≈ region) for the cell key; None when unavailable."""
    if lat is None or lon is None:
        return None
    try:
        import h3

        try:
            return h3.latlng_to_cell(float(lat), float(lon), res)
        except Exception:  # noqa: BLE001 — older h3 API
            return h3.geo_to_h3(float(lat), float(lon), res)
    except Exception:  # noqa: BLE001 — h3 optional
        return None


def _seed_anchor(
    anchor: dict[str, Any] | tuple[float, float] | None, country_iso2: str
) -> dict[str, Any] | None:
    """Normalise an optional provided anchor into a CatalystAnchor-shaped dict.

    Accepts a (lat, lon) tuple or a partial dict. Returns None when nothing
    usable is supplied."""
    if anchor is None:
        return None
    lat = lon = None
    extra: dict[str, Any] = {}
    if isinstance(anchor, (tuple, list)) and len(anchor) >= 2:
        lat, lon = anchor[0], anchor[1]
    elif isinstance(anchor, dict):
        lat = anchor.get("lat", anchor.get("latitude"))
        lon = anchor.get("lon", anchor.get("longitude"))
        extra = {k: v for k, v in anchor.items() if k not in ("lat", "lon", "latitude", "longitude")}
    if lat is None or lon is None:
        return None
    try:
        lat, lon = float(lat), float(lon)
    except (TypeError, ValueError):
        return None
    seed = {
        "anchor_id": extra.get("anchor_id") or f"seed::{lat:.4f},{lon:.4f}",
        "project_name": extra.get("project_name") or "Provided anchor site",
        "catalyst_type": extra.get("catalyst_type", "other"),
        "latitude": lat,
        "longitude": lon,
        "country_iso2": country_iso2,
        "confidence": float(extra.get("confidence", 1.0)),
        "source_urls": list(extra.get("source_urls", [])),
    }
    return seed


__all__ = ["LandDiscoveryOrchestrator", "DiscoveryRunContext"]
