"""Platform LandIntel Asset-Class Swarm — the Conductor.

The platform already ships every building block for autonomous operation
(per-asset-class specialists, a cross-run KG, the Academy job bus + worker, the
RLAIF writeback loop, the cron-shaped training scheduler). What it lacked was a
*conductor*: something that loops over ``(asset_class × region)`` territory and
runs a desk per cell on a cadence. This module is that conductor.

Phase 1 is deliberately single-cycle and **shadow by default** — it runs the
full loop, reads KG priors, builds discovery plans, and reports what it *would*
do, without spending a cent or submitting a job. An external scheduler (cron /
systemd timer / Cloud Scheduler) invokes the CLI repeatedly, exactly like
``src.agentic_layer.training.scheduler``; the always-on daemon + Cloud
Scheduler wiring is a later phase.

CLI (``python -m src.runtime.swarm``)::

    python -m src.runtime.swarm              # one shadow cycle, human summary
    python -m src.runtime.swarm --json       # + machine-readable report
    python -m src.runtime.swarm --mode live  # opt into the live path (still budget-gated)
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
import threading
import time
from dataclasses import replace
from typing import Any
from uuid import uuid4

from src.agentic_layer.config.keyword_corpus import get_priority_weight
from src.config.logger import get_logger
from src.runtime.academy.schemas import utc_now_iso
from src.runtime.llm_telemetry import llm_context
from src.runtime.swarm.asset_class_desk import AssetClassDesk, DiscoveryFn, KGHintSource
from src.runtime.swarm.budget import BudgetGovernor
from src.runtime.swarm.config import SwarmConfig, SwarmMode
from src.runtime.swarm.region_planner import RegionPlanner
from src.runtime.swarm.schemas import DeskCycleReport, SwarmCycleReport, WatchlistCell

logger = get_logger("Swarm.Conductor")


def _default_kg_store() -> KGHintSource | None:
    """Best-effort default KG read surface. Returns None if the store can't be
    constructed (the desk degrades to zero priors rather than crashing).

    Uses the backend factory so the swarm honours `REOS_KG_STORE`
    (json / postgres / neo4j) — the same store the rest of the platform sees,
    with the JSON fallback baked into the factory."""
    try:
        from src.agentic_layer.services.kg_store import get_default_kg_store

        return get_default_kg_store()
    except Exception as exc:  # noqa: BLE001
        logger.warning("KG store unavailable — running with no priors: %s", exc)
        return None


def _default_live_discovery(config: SwarmConfig) -> DiscoveryFn | None:
    """In LIVE mode, the real discovery executor. Returns None if it can't be
    built — the desk then plans only, never silently dropping work.

    Two executors, selected by ``REOS_SWARM_LAND_PIPELINE``:
      • land_pipeline ON  → ``LandPipelineDiscovery``: run the LandIntel 5-step
        Discovery pipeline (genuine land-hunting) for the (asset_class × cell).
      • land_pipeline OFF → ``JobBusDiscovery``: enqueue the generic
        ``macro_discovery`` pipeline job on the Academy bus (the existing P2
        path). Unchanged default.
    """
    if config.land_pipeline:
        try:
            from src.runtime.swarm.discovery import LandPipelineDiscovery

            logger.info("Swarm LIVE discovery → LandIntel 5-step pipeline (REOS_SWARM_LAND_PIPELINE=1).")
            return LandPipelineDiscovery(country_iso2=config.country_iso2)
        except Exception as exc:  # noqa: BLE001
            logger.warning("Land pipeline discovery unavailable — desks will plan only: %s", exc)
            return None
    try:
        from src.config.settings import config as app_config
        from src.runtime.academy.job_bus import build_job_bus
        from src.runtime.swarm.discovery import JobBusDiscovery

        bus = build_job_bus(data_root=app_config.Paths.BASE_DIR / "data")
        return JobBusDiscovery(
            bus,
            city_slug=config.city_slug,
            scenario_id=config.scenario_id,
            per_desk_quota=config.per_desk_quota,
        )
    except Exception as exc:  # noqa: BLE001
        logger.warning("Live discovery bus unavailable — desks will plan only: %s", exc)
        return None


class SwarmConductor:
    """Loops over swarm territory and runs one desk per cell."""

    def __init__(
        self,
        config: SwarmConfig,
        *,
        kg_store: KGHintSource | None = None,
        budget: BudgetGovernor | None = None,
        discovery_fn: DiscoveryFn | None = None,
        type_detector: Any = None,
        expert_factory: Any = None,
    ) -> None:
        self._config = config
        self._type_detector = type_detector
        self._expert_factory = expert_factory
        self._kg_store = kg_store if kg_store is not None else _default_kg_store()
        self._budget = budget or BudgetGovernor(
            daily_ceiling_units=config.daily_budget_units,
            state_dir=config.budget_dir,
            daily_usd_ceiling=config.daily_budget_usd,
            usd_per_cost_unit=config.usd_per_cost_unit,
        )
        # Live mode wires the real Academy-bus discovery executor unless the
        # caller injected one (tests inject a stub). Shadow mode never discovers,
        # so we don't build the bus there.
        if discovery_fn is not None:
            self._discovery_fn = discovery_fn
        elif config.mode is SwarmMode.LIVE:
            self._discovery_fn = _default_live_discovery(config)
        else:
            self._discovery_fn = None
        self._desks: dict[str, AssetClassDesk] = {}
        self._desk_lock = threading.Lock()  # M3 — guards the desk cache under parallel fan-out
        self._cycle_unsupported: set[str] = set()
        # USD kill-switch wiring: baseline the cumulative LLM $ AND cost-units so
        # every sync records only its own delta (never double-counts) — the
        # baselines start at the current totals so a daemon that inherits prior-run
        # spend from the shared ledger doesn't re-charge it. Guarded by a lock so
        # per-cell syncs under the parallel fan-out don't race the read-modify.
        self._llm_usd_synced: float = self._current_llm_usd()
        self._units_usd_synced: float = self._budget.spent_today()
        self._spend_sync_lock = threading.Lock()

    # ── asset-class detection (A2) ─────────────────────────────────────────────

    def _get_type_detector(self):
        detector = getattr(self, "_type_detector", None)
        if detector is None:
            from src.runtime.swarm.region_asset_class_detector import (
                RegionAssetClassDetector,
            )

            detector = RegionAssetClassDetector(
                top_k=self._config.types_per_region,
                use_llm=self._config.type_detection_llm,
            )
            self._type_detector = detector
        return detector

    def _get_expert_factory(self):
        factory = getattr(self, "_expert_factory", None)
        if factory is None:
            from src.agentic_layer.specialists.dynamic_factory import ExpertFactory

            factory = ExpertFactory(use_llm=self._config.type_detection_llm)
            self._expert_factory = factory
        return factory

    def _create_missing_experts(self) -> list[str]:
        """A3 — for the types detected this cycle with no specialist, generate
        one each (guardrailed + capped), so the next cycle runs them. Never
        fatal; returns the categories created."""
        pending = sorted(self._cycle_unsupported)[: max(0, self._config.max_new_experts_per_cycle)]
        if not pending:
            return []
        factory = self._get_expert_factory()
        created: list[str] = []
        context = {"country": self._config.country_iso2}
        for category in pending:
            try:
                spec = factory.create(category, region_context=context)
            except Exception as exc:  # noqa: BLE001 — expert creation must not halt the cycle
                logger.warning("Expert creation failed for %s: %s", category, exc)
                continue
            if spec is not None:
                created.append(category)
        return created

    def _asset_classes_for(
        self, *, latitude: float, longitude: float, country_iso2: str, continent: str | None
    ) -> list[str]:
        """Asset classes to run for a territory. With A2 type-detection on, this
        is the region's detected *supported* asset classes (novel ones are
        recorded for A3); otherwise the configured fixed list."""
        if not self._config.type_detection:
            return list(self._config.asset_classes)
        detected = self._get_type_detector().detect(
            latitude=latitude,
            longitude=longitude,
            country_iso2=country_iso2,
            continent=continent,
        )
        from src.agentic_layer.specialists._factory import is_supported_asset_class

        supported: list[str] = []
        for d in detected:
            # Live check (not the possibly-stale cached flag): an A3 expert may
            # have been created since this detection was cached.
            if is_supported_asset_class(d.category):
                supported.append(d.category)
            else:
                self._cycle_unsupported.add(d.category)
        configured = list(self._config.asset_classes)
        if self._config.asset_class_union:
            # Exhaustive + self-extending: run every configured specialist in
            # this region, PLUS any detected supported asset classes, while novel
            # (unsupported) detections still flow to the A3 auto-create queue.
            return list(dict.fromkeys(configured + supported))
        return supported or configured

    # ── territory ─────────────────────────────────────────────────────────────

    def default_watchlist(self) -> list[WatchlistCell]:
        """The cells to run this cycle.

        ``region_source="global"`` (A1) walks the planet continent-by-continent
        via the H3 :class:`RegionSampler` — each region × each configured
        asset class becomes a cell. Otherwise the legacy single-anchor watchlist
        (one cell per asset class at the default anchor) is used.
        """
        if self._config.region_source == "global":
            return self._global_watchlist()
        asset_classes = self._asset_classes_for(
            latitude=self._config.default_latitude,
            longitude=self._config.default_longitude,
            country_iso2=self._config.country_iso2,
            continent=None,
        )
        cells = [
            WatchlistCell(
                asset_class=asset_class,
                country_iso2=self._config.country_iso2,
                region_label=self._config.default_region,
                latitude=self._config.default_latitude,
                longitude=self._config.default_longitude,
                radius_km=self._config.default_radius_km,
                languages=self._config.languages,
            )
            for asset_class in asset_classes
        ]
        cells.sort(
            key=lambda c: get_priority_weight(c.asset_class, c.country_iso2),
            reverse=True,
        )
        return cells

    def _get_region_sampler(self):
        """Lazily build + cache the global H3 region sampler (A1), with the A4
        Google land/country filter when configured + keyed (else bbox)."""
        sampler = getattr(self, "_region_sampler", None)
        if sampler is None:
            from src.runtime.swarm.region_sampler import RegionSampler, google_land_filter

            land_filter = None
            country_resolver = None
            if self._config.land_filter == "google":
                try:
                    from src.agentic_layer.services.google_geocode import GoogleReverseGeocoder

                    geocoder = GoogleReverseGeocoder()
                    if geocoder.available():
                        country_resolver = geocoder.country_of
                        land_filter = google_land_filter(country_resolver)
                    else:
                        logger.warning(
                            "REOS_SWARM_LAND_FILTER=google but no Google key — "
                            "falling back to the offline bbox land filter."
                        )
                except Exception as exc:  # noqa: BLE001
                    logger.warning("Google land filter unavailable (%s) — using bbox.", exc)
            elif self._config.land_filter == "nominatim":
                from src.runtime.swarm.region_sampler import nominatim_country_of

                country_resolver = nominatim_country_of
                land_filter = google_land_filter(country_resolver)
                logger.info("Using Nominatim (free OSM) for country detection — 1 req/sec.")

            # Sub-region focus: restrict the walk to an ISO-2 country allowlist
            # (e.g. Southeast Asia) instead of the whole continent. A cell is kept
            # only if its reverse-geocoded country is in the allowlist; everything
            # else is dropped like ocean. Needs the Google resolver (the country
            # source); with the bbox filter there is no country, so we warn + no-op.
            allow = self._config.country_allowlist
            cells_by_continent: dict[str, list[str]] | None = None
            cell_radius_km: dict[str, float] | None = None
            continent_order = self._config.continent_order
            if allow:
                if country_resolver is None:
                    logger.warning(
                        "REOS_SWARM_COUNTRY_ALLOWLIST set (%s) but land_filter!=google / "
                        "no Google key — cannot resolve per-cell country; allowlist is a "
                        "no-op and the full continent will be walked.",
                        ",".join(sorted(allow)),
                    )
                else:
                    _base_resolver = country_resolver

                    def _allowlisted_country(lat: float, lon: float) -> str | None:
                        c = _base_resolver(lat, lon)
                        return c if (c and c.upper() in allow) else None

                    country_resolver = _allowlisted_country
                    land_filter = google_land_filter(country_resolver)

                    # Focus-aware bounded generation: for known countries, build
                    # cells inside each country's bbox at a per-country resolution
                    # + radius scaled to its size (city-state → fine cells/local
                    # radius; continent → coarse/broad). Fixes both the
                    # wrong-continent and too-small-for-res-2 failure modes, and
                    # bounds the geocoding to the focus set (not the whole globe).
                    from src.runtime.swarm import country_geo

                    codes = sorted(allow)
                    if all(country_geo.known(c) for c in codes):
                        cells_by_continent, cell_radius_km = country_geo.cells_for_countries(
                            codes,
                            country_of=_base_resolver,
                            base_res=self._config.region_resolution,
                            base_radius_km=self._config.region_radius_km,
                        )
                        continent_order = (
                            country_geo.continent_order_for(cells_by_continent)
                            or continent_order
                        )
                        logger.info(
                            "Country focus (bounded) → %d countries, continents=%s, cells=%d",
                            len(codes),
                            ",".join(continent_order),
                            sum(len(v) for v in cells_by_continent.values()),
                        )
                    else:
                        logger.info(
                            "Region walk restricted to %d allowlisted countries: %s "
                            "(global walk — some codes lack a bbox)",
                            len(allow),
                            ",".join(codes),
                        )

            sampler = RegionSampler(
                resolution=self._config.region_resolution,
                radius_km=self._config.region_radius_km,
                state_dir=self._config.runtime_dir / "regions",
                continent_order=continent_order,
                land_filter=land_filter,
                country_resolver=country_resolver,
                cells_by_continent=cells_by_continent,
                cell_radius_km=cell_radius_km,
            )
            self._region_sampler = sampler
        return sampler

    def _global_watchlist(self) -> list[WatchlistCell]:
        """A1 — the next batch of global regions × configured asset classes.

        Each region (an H3 cell center walked continent-by-continent, never
        repeating) becomes one cell per asset class. Country/asset-class
        detection per region is A2/A3; for now every region runs the configured
        desks, tagged with the region's continent + H3 index.
        """
        sampler = self._get_region_sampler()
        regions = sampler.next_regions(self._config.region_batch)
        cells: list[WatchlistCell] = []
        for region in regions:
            country = region.country_iso2 or self._config.country_iso2
            asset_classes = self._asset_classes_for(
                latitude=region.latitude,
                longitude=region.longitude,
                country_iso2=country,
                continent=region.continent,
            )
            for asset_class in asset_classes:
                cells.append(
                    WatchlistCell(
                        asset_class=asset_class,
                        country_iso2=country,
                        region_label=f"{region.continent}/{region.h3_index}",
                        latitude=region.latitude,
                        longitude=region.longitude,
                        radius_km=region.radius_km,
                        languages=self._config.languages,
                    )
                )
        # P4.1 — when bandit allocation is active, sort cells by expected reward
        # so high-value (country, asset_class) arms get processed first.
        bandit_arms = getattr(self, "_bandit_arms", None)
        if bandit_arms:
            arm_rank: dict[str, int] = {}
            for i, arm_key in enumerate(bandit_arms):
                arm_rank[arm_key] = i

            def _bandit_priority(cell: WatchlistCell) -> int:
                key = f"{(cell.country_iso2 or '').upper()}::{cell.asset_class}"
                return arm_rank.get(key, 9999)

            cells.sort(key=_bandit_priority)
        return cells

    def _desk_for(self, asset_class: str) -> AssetClassDesk:
        # M3 — the desk cache is shared across the parallel fan-out; build-once
        # under a lock so two regions can't race to construct the same desk.
        with self._desk_lock:
            desk = self._desks.get(asset_class)
            if desk is None:
                desk = AssetClassDesk(
                    asset_class,
                    config=self._config,
                    budget=self._budget,
                    kg_store=self._kg_store,
                    discovery_fn=self._discovery_fn,
                )
                self._desks[asset_class] = desk
            return desk

    # ── learning loop + model telemetry (P5) ──────────────────────────────────

    def _ingest_lessons(self) -> int:
        """Read operator-correction lessons for the swarm's country and return
        the count (read-only). Closes the loop visibly: desks "see" prior
        corrections every cycle. Country `_overrides` already apply
        automatically inside each run; lessons-into-plan-weights is a later
        refinement. Never fatal."""
        if not self._config.ingest_lessons:
            return 0
        try:
            from src.agentic_layer.services.reflexion_writeback import lessons_for_country

            return len(lessons_for_country(self._config.country_iso2))
        except Exception as exc:  # noqa: BLE001
            logger.warning("Lessons ingestion failed (non-fatal): %s", exc)
            return 0

    def _active_gatv2_version(self) -> str | None:
        """The GATv2 checkpoint the swarm's live runs will warm-start from
        (the registry's `latest` pointer). Surfaced so the operator can see
        which model is in force. Lazy + exception-safe (torch-free read)."""
        try:
            from src.neural_graphs.model_registry import GATv2ModelRegistry

            return GATv2ModelRegistry().latest_version()
        except Exception as exc:  # noqa: BLE001
            logger.debug("GATv2 version probe skipped: %s", exc)
            return None

    # ── run ─────────────────────────────────────────────────────────────────

    def _run_one_desk(self, cell: WatchlistCell) -> DeskCycleReport:
        """Run a single desk for one cell. Owns the per-desk error boundary so a
        single bad cell can't halt the sweep, and tags LLM telemetry with the
        region (M2 context) so spend is attributable per region."""
        # Per-cell real-$ gate: sync spend recorded so far and stop BEFORE this
        # cell spends if the daily USD cap is already reached. The cycle-start
        # kill-switch + cycle-end sync only bound spend per *cycle*; checking here
        # bounds a cap crossing to the in-flight cells instead of a whole cycle.
        # Live-only (shadow/planned never spend); gate off when no USD cap is set.
        if self._config.mode is SwarmMode.LIVE and self._budget.usd_ceiling > 0:
            self._sync_spend_to_budget()
            if self._budget.kill_switch_tripped():
                return DeskCycleReport(
                    asset_class=cell.asset_class,
                    region_label=cell.region_label,
                    country_iso2=cell.country_iso2,
                    mode=self._config.mode.value,
                    specialist=None,
                    action="skipped_usd_cap",
                    notes=[
                        f"daily USD cap reached "
                        f"(${self._budget.spent_usd_today():.2f}/"
                        f"${self._budget.usd_ceiling:.0f}) — skipping cell to hold the line"
                    ],
                    started_at=utc_now_iso(),
                    finished_at=utc_now_iso(),
                )
        desk = self._desk_for(cell.asset_class)
        try:
            with llm_context(region=cell.region_label):
                return desk.run_cycle(cell)
        except Exception as exc:  # noqa: BLE001 — one bad cell can't halt the sweep
            logger.exception("Desk %s failed on %s", cell.asset_class, cell.region_label)
            return DeskCycleReport(
                asset_class=cell.asset_class,
                region_label=cell.region_label,
                country_iso2=cell.country_iso2,
                mode=self._config.mode.value,
                specialist=None,
                action="error",
                notes=[f"desk raised: {exc}"],
                started_at=utc_now_iso(),
                finished_at=utc_now_iso(),
            )

    def _run_cells_parallel(self, cells: list[WatchlistCell]) -> list[DeskCycleReport]:
        """M3 — Swarm Master fan-out: group cells by region, run regions
        concurrently (`region_concurrency`), each Region Planner running its
        desks concurrently (`desk_concurrency`). Report order is preserved
        (region order, then cell order) so output is deterministic."""
        groups: dict[str, list[WatchlistCell]] = {}
        for cell in cells:
            groups.setdefault(cell.region_label, []).append(cell)
        planners = [
            RegionPlanner(
                region_label=label,
                cells=group,
                desk_runner=self._run_one_desk,
                desk_concurrency=self._config.desk_concurrency,
            )
            for label, group in groups.items()
        ]

        async def _orchestrate() -> list[DeskCycleReport]:
            region_sem = asyncio.Semaphore(max(1, self._config.region_concurrency))

            async def _run_planner(planner: RegionPlanner) -> list[DeskCycleReport]:
                async with region_sem:
                    return await planner.run()

            per_region = await asyncio.gather(*[_run_planner(p) for p in planners])
            return [report for region_reports in per_region for report in region_reports]

        return asyncio.run(_orchestrate())

    @staticmethod
    def _current_llm_usd() -> float:
        """Cumulative process-wide LLM $ from telemetry (0.0 if unavailable)."""
        try:
            from src.runtime.llm_telemetry import get_llm_metrics_snapshot

            return float(get_llm_metrics_snapshot().get("totals", {}).get("cost_usd", 0.0))
        except Exception:  # noqa: BLE001 — telemetry must never break the loop
            return 0.0

    def _sync_spend_to_budget(self) -> None:
        """Feed real money into the budget's USD ledger so the kill-switch can
        trip: the LLM-$ delta since the last sync (provider=llm) and the
        cost-unit delta since the last sync converted to $ (provider=google).

        **Idempotent** — both deltas are measured against internal baselines that
        advance on every call, so repeated syncs within a cycle (the cycle-end
        sync, the extra sync after the geo-enrich pass, and the per-cell gate)
        each record only the *new* spend. This closes a double-count bug: the two
        cycle-end calls previously passed the same ``units_before``, charging that
        cycle's Google units to the USD ledger twice (~1.5× inflated spend, which
        tripped the kill-switch on phantom dollars). Lock-guarded so parallel
        per-cell syncs can't race the read-modify-write of the baselines."""
        with self._spend_sync_lock:
            try:
                total_llm = self._current_llm_usd()
                llm_delta = max(0.0, total_llm - self._llm_usd_synced)
                if llm_delta > 0:
                    self._budget.record_usd(llm_delta, provider="llm")
                self._llm_usd_synced = total_llm
                total_units = self._budget.spent_today()
                units_delta = max(0.0, total_units - self._units_usd_synced)
                provider_usd = units_delta * float(self._config.usd_per_cost_unit)
                if provider_usd > 0:
                    self._budget.record_usd(provider_usd, provider="google")
                self._units_usd_synced = total_units
            except Exception as exc:  # noqa: BLE001 — accounting must never break a run
                logger.warning("USD spend sync skipped: %s", exc)

    def _update_bandit(self, reports: list[DeskCycleReport]) -> None:
        """Feed cycle outcomes into the Thompson-sampling posterior so region /
        asset-class priority learns from realised efficiency.

        Reward = ``candidates / (candidates + cost_units)`` ∈ [0, 1) per live desk
        (higher = more candidates per unit spend; a live desk that found nothing
        correctly earns ~0). Only ``enqueued`` desks that actually spent inform the
        posterior — shadow / skipped / errored cells don't. Fail-soft."""
        try:
            from src.runtime.swarm.bandit_allocator import BanditAllocator, bandit_enabled

            if not bandit_enabled():
                return
            bandit = BanditAllocator()
            updated = 0
            for r in reports:
                if r.action != "enqueued":
                    continue
                cost = float(r.estimated_cost_units or 0.0)
                if cost <= 0:
                    continue
                cand = float(r.candidates_discovered or 0)
                reward = cand / (cand + cost)  # efficiency in [0, 1)
                bandit.update(r.country_iso2, r.asset_class, reward)
                updated += 1
            if updated:
                logger.info("Bandit: updated %d arm(s) from cycle outcomes.", updated)
        except Exception as exc:  # noqa: BLE001 — learning must never break a run
            logger.debug("Bandit update skipped: %s", exc)

    def _geo_enrich_pass(self) -> int:
        """M6 — after a live cycle, enrich up to `geo_enrich_max` geocoded KG
        entities (Elevation/AirQuality/Solar/Address) and persist the geo-context.
        Budget-gated per entity; a no-op when the flag is off, no providers are
        available, or the store lacks the read/write surface. Never fatal."""
        if not self._config.geo_enrich:
            return 0
        try:
            from src.agentic_layer.services.google_geo_enricher import (
                get_google_geo_enricher,
            )

            enricher = get_google_geo_enricher()
            store = self._kg_store
            if not enricher.available() or store is None:
                return 0
            if not (hasattr(store, "all_entities") and hasattr(store, "upsert_entity")):
                return 0
            estimate = max(0.0, enricher.max_cost_units)
            enriched = 0
            for entity in store.all_entities():
                if enriched >= self._config.geo_enrich_max:
                    break
                # Only geocoded entities not yet geo-enriched.
                if entity.latitude is None or entity.longitude is None:
                    continue
                if entity.elevation_m is not None:
                    continue
                if estimate > 0 and not self._budget.can_spend(estimate):
                    break  # budget exhausted — stop enriching
                updated = enricher.enrich_entity(entity)
                if updated is None:
                    continue
                self._budget.record(estimate)
                store.upsert_entity(updated, run_ref="geo-enrich")
                enriched += 1
            return enriched
        except Exception as exc:  # noqa: BLE001 — enrichment must never break a run
            logger.warning("Geo-enrichment pass skipped: %s", exc)
            return 0

    @staticmethod
    def _entity_to_parcel_dict(e: Any) -> dict[str, Any]:
        """KGEntity parcel → the dict shape the clustering/thesis services read."""
        score = getattr(e, "modular_suitability_score", None)
        return {
            "entity_id": e.entity_id,
            "latitude": e.latitude,
            "longitude": e.longitude,
            "country_iso2": e.country_iso2,
            "cadastral_reference": getattr(e, "cadastral_reference", None),
            "area_sqm": e.area_sqm,
            "registered_area_sqm": getattr(e, "registered_area_sqm", None),
            "gdv": e.gdv,
            "land_use_official": getattr(e, "land_use_official", None),
            "current_zoning_type": e.current_zoning_type,
            "modular_suitability_score": score,
            "modular_suitable": (score or 0.0) >= 0.5,
        }

    def _cluster_thesis_pass(self) -> int:
        """Group nearby modular-suitable parcels across the KG into assemblies and
        attach a combined investment thesis + structured ADJACENT_TO triplets
        (opt-in ``REOS_CLUSTER_THESIS``). No-op when off / no store / too few parcels."""
        import os as _os

        if _os.getenv("REOS_CLUSTER_THESIS", "0").strip().lower() not in ("1", "true", "yes"):
            return 0
        store = self._kg_store
        if store is None or not (hasattr(store, "all_entities") and hasattr(store, "upsert_entity")):
            return 0
        try:
            from src.agentic_layer.services.cluster_theses import (
                build_cluster_theses,
                persist_clusters,
            )
            from src.agentic_layer.services.modular_suitability import load_modular_profile

            cl = load_modular_profile().get("cluster", {}) or {}
            min_parcels = int(cl.get("min_parcels", 3))
            parcels = [
                self._entity_to_parcel_dict(e)
                for e in store.all_entities()
                if getattr(e, "entity_type", None) == "parcel"
                and e.latitude is not None
                and e.longitude is not None
            ]
            if len(parcels) < min_parcels:
                return 0
            clusters = build_cluster_theses(
                parcels,
                max_spacing_km=float(cl.get("max_spacing_km", 5.0)),
                min_parcels=min_parcels,
            )
            return persist_clusters(store, clusters, run_ref="cluster-thesis")
        except Exception as exc:  # noqa: BLE001 — clustering must never break a run
            logger.warning("Cluster-thesis pass skipped: %s", exc)
            return 0

    def run_cycle(self, watchlist: list[WatchlistCell] | None = None) -> SwarmCycleReport:
        self._cycle_unsupported = set()  # A2 — reset per cycle (populated by detection)
        # Daily $ kill-switch: once the day's spend crosses the ceiling, pause —
        # the daemon keeps looping but the cycle plans/spends nothing until the
        # UTC-day ledger resets. The cost-unit ceiling still gates each call too.
        if self._budget.kill_switch_tripped():
            logger.warning(
                "Daily USD kill-switch tripped (%.4f spent / %.4f cap) — pausing this cycle.",
                self._budget.spent_usd_today(),
                self._budget.usd_ceiling,
            )
            paused = SwarmCycleReport(
                cycle_id=uuid4().hex[:12],
                mode=self._config.mode.value,
                enabled=self._config.enabled,
                started_at=utc_now_iso(),
                finished_at=utc_now_iso(),
                paused=True,
                spent_usd_today=round(self._budget.spent_usd_today(), 6),
                budget_remaining_units=self._budget.remaining(),
            )
            self._emit_telemetry(paused)
            return paused

        # Query LLM Wiki for general heuristics & regional details.
        # P0.3 — also build the WikiPrincipleInjector so discovery agents
        # receive learned principles as prompt prefixes.
        try:
            from src.runtime.swarm.consolidation_daemon import LLMWikiStore
            from src.runtime.swarm.wiki_injection import WikiPrincipleInjector

            wiki = LLMWikiStore()
            heuristics = wiki.get_section("root", "heuristics")
            region_tips = wiki.get_section("regions", self._config.country_iso2.upper())
            if heuristics or region_tips:
                logger.info("Mem-EM: Conductor loaded active LLM Wiki guidelines to optimize swarm priors.")
                # Build the injector and cache it on the conductor for this cycle.
                # Each desk reads self._wiki_injector to prepend principles.
                self._wiki_injector = WikiPrincipleInjector()
        except Exception as exc:  # noqa: BLE001
            logger.debug("Swarm Conductor: could not load LLM Wiki guidelines: %s", exc)
            self._wiki_injector = None

        # P4.1 — when bandit allocation is enabled, weight region sampling by
        # expected reward instead of uniform random.
        try:
            from src.runtime.swarm.bandit_allocator import BanditAllocator, bandit_enabled

            if bandit_enabled():
                bandit = BanditAllocator()
                top_arms = bandit.sample_arms(self._config.region_batch * 2)
                if top_arms:
                    self._bandit_arms = top_arms
                    logger.info("Bandit: prioritising %d arms by expected reward.", len(top_arms))
        except Exception:
            pass

        cells = watchlist if watchlist is not None else self.default_watchlist()
        cycle = SwarmCycleReport(
            cycle_id=uuid4().hex[:12],
            mode=self._config.mode.value,
            enabled=self._config.enabled,
            started_at=utc_now_iso(),
            cells_total=len(cells),
            lessons_ingested=self._ingest_lessons(),
            active_gatv2_version=self._active_gatv2_version(),
        )
        # Default (1/1) keeps the exact sequential sweep; >1 opts into parallelism.
        parallel = self._config.region_concurrency > 1 or self._config.desk_concurrency > 1
        if parallel and cells:
            reports = self._run_cells_parallel(cells)
        else:
            reports = [self._run_one_desk(cell) for cell in cells]
        for report in reports:
            cycle.reports.append(report)
            cycle.desks_run += 1
            cycle.total_estimated_cost_units += report.estimated_cost_units
            cycle.total_kg_priors += report.kg_prior_count

        cycle.total_estimated_cost_units = round(cycle.total_estimated_cost_units, 2)
        # P4.1 — feed this cycle's outcomes back into the bandit posterior so the
        # (country, asset_class) priority actually LEARNS. Previously the conductor
        # only *sampled* the bandit and never called .update(), so every arm stayed
        # at the Beta(1,1) prior forever (sampling was effectively uniform-random).
        self._update_bandit(reports)
        # Feed real spend into the USD ledger, then surface the day's total.
        self._sync_spend_to_budget()
        cycle.spent_usd_today = round(self._budget.spent_usd_today(), 6)
        cycle.budget_remaining_units = self._budget.remaining()
        cycle.unsupported_types = sorted(self._cycle_unsupported)
        # A3 — create experts for the unsupported types (next cycle runs them).
        if self._config.auto_create_experts and cycle.unsupported_types:
            cycle.created_experts = self._create_missing_experts()
        # M6 — enrich geocoded KG entities with Google geo-context (budget-gated).
        cycle.geo_enriched = self._geo_enrich_pass()
        # The enrichment pass may have spent units → refresh the $ ledger + totals.
        if cycle.geo_enriched:
            self._sync_spend_to_budget()
            cycle.spent_usd_today = round(self._budget.spent_usd_today(), 6)
            cycle.budget_remaining_units = self._budget.remaining()
        # Cluster investment theses: group nearby modular-suitable parcels across
        # the KG into assemblies + a combined "why here" thesis (opt-in).
        self._cluster_thesis_pass()
        cycle.finished_at = utc_now_iso()
        self._emit_telemetry(cycle)

        # P1.2 — Wiki principle feedback loop: update confidence weights based
        # on whether this cycle's discoveries match the injected principles.
        self._update_wiki_principle_weights(cycle)

        return cycle

    def _update_wiki_principle_weights(self, cycle: SwarmCycleReport) -> None:
        """After each cycle, boost/decay Wiki principle confidence weights based
        on discovery outcomes. Principles that led to successful discoveries
        (candidates found > 0) get boosted; empty cells get decayed."""
        injector = getattr(self, "_wiki_injector", None)
        if injector is None:
            return
        try:
            for report in cycle.reports:
                candidates = report.candidates_total
                asset_class = report.asset_class or ""
                # If this desk found candidates, the injected principles were useful
                was_useful = candidates > 0
                # Update the principle weights for the matching asset class
                principles = injector._principles_for_agent(
                    agent="market_sweep", country="", asset_class=asset_class,
                )
                for p in principles:
                    injector.record_outcome(p.principle_id, was_useful)
        except Exception:
            pass

    def _emit_telemetry(self, cycle: SwarmCycleReport) -> None:
        """Append one JSON line to ``swarm.jsonl`` (consumed later by SSE/cockpit)."""
        try:
            path = self._config.telemetry_path
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(cycle.to_dict()) + "\n")
        except Exception as exc:  # noqa: BLE001 — telemetry must never break a run
            logger.warning("Could not write swarm telemetry: %s", exc)


# ── CLI ─────────────────────────────────────────────────────────────────────


def _format_summary(cycle: SwarmCycleReport) -> str:
    lines = [
        f"Swarm cycle {cycle.cycle_id} — mode={cycle.mode} enabled={cycle.enabled}",
        f"  cells={cycle.cells_total} desks_run={cycle.desks_run} "
        f"est_cost={cycle.total_estimated_cost_units} units "
        f"kg_priors={cycle.total_kg_priors} budget_left={cycle.budget_remaining_units} "
        f"lessons={cycle.lessons_ingested} gatv2={cycle.active_gatv2_version or 'none'}",
    ]
    for r in cycle.reports:
        lines.append(
            f"  • {r.asset_class:<22} {r.region_label:<12} "
            f"[{r.action}] queries={r.planned_query_count} "
            f"est={r.estimated_cost_units}u priors={r.kg_prior_count} "
            f"specialist={r.specialist}"
        )
    return "\n".join(lines)


def _emit_session_heartbeat(cycle_count: int) -> None:
    """Write a session heartbeat so the ledger's TTL-based crash detection works.

    Uses ``REOS_SWARM_SESSION_ID`` (set by the launcher) or the latest open
    session. Without this call the heartbeat mechanism was dead — a crashed daemon
    would show "running" forever (or a live long run would be falsely crash-closed
    once past the TTL, since nothing refreshed it). Fail-soft."""
    try:
        from src.runtime.swarm.sessions import (
            latest_open_session_id,
            record_session_heartbeat,
        )

        sid = os.getenv("REOS_SWARM_SESSION_ID", "").strip() or latest_open_session_id()
        if sid:
            record_session_heartbeat(sid, cycle_count=cycle_count)
    except Exception as exc:  # noqa: BLE001 — telemetry must never break the loop
        logger.debug("Session heartbeat skipped: %s", exc)


def _cycle_found_nothing(cycle: SwarmCycleReport) -> bool:
    """A cycle that discovered no new territory or data — the exhaustion signal.

    True when the region walk handed out no cells (``cells_total == 0`` → all land
    cells at the resolution visited) OR every desk that ran discovered zero
    candidates this cycle. Used by the daemon's ``stop_when_exhausted`` mode.
    """
    if cycle.cells_total == 0:
        return True
    new_candidates = sum(int(getattr(r, "candidates_discovered", 0) or 0) for r in cycle.reports)
    return new_candidates == 0


def run_daemon(
    conductor: SwarmConductor,
    *,
    interval_seconds: float,
    max_cycles: int | None = None,
    max_runtime_seconds: float | None = None,
    stop_when_exhausted: bool = False,
    max_empty_cycles: int = 2,
    sleep_fn=time.sleep,
    clock=time.monotonic,
) -> int:
    """Run cycles on a loop until interrupted, `max_cycles`, `max_runtime_seconds`,
    or (when `stop_when_exhausted`) the discovery walk is exhausted.

    This is the P5 always-on heartbeat. An external scheduler (Cloud Scheduler
    / systemd timer / cron) can call ``main`` once per tick instead; the daemon
    is the in-process equivalent for hosts that prefer a long-lived worker.
    `max_runtime_seconds` is the wall-clock "stop by time" guardrail — it stops
    cleanly at a cycle boundary (never mid-cycle), so all state is persisted and
    reports are complete. `stop_when_exhausted` adds the "stop when there's no
    more data" autonomy mode: after `max_empty_cycles` consecutive cycles that
    found no new cells/candidates, the daemon stops cleanly (whichever guardrail
    fires first). `max_cycles` + injectable `sleep_fn`/`clock` keep it test-friendly.
    """
    completed = 0
    empty_streak = 0
    start = clock()
    try:
        while True:
            if max_runtime_seconds is not None and (clock() - start) >= max_runtime_seconds:
                logger.info(
                    "Swarm daemon reached max runtime (%.1fh) after %d cycle(s) — stopping cleanly.",
                    max_runtime_seconds / 3600.0, completed,
                )
                return 0
            cycle = conductor.run_cycle()
            completed += 1
            _emit_session_heartbeat(completed)
            print(_format_summary(cycle), flush=True)
            if max_cycles is not None and completed >= max_cycles:
                return 0
            if stop_when_exhausted:
                empty_streak = empty_streak + 1 if _cycle_found_nothing(cycle) else 0
                if empty_streak >= max(1, max_empty_cycles):
                    logger.info(
                        "Swarm daemon: discovery walk exhausted (%d consecutive empty "
                        "cycle(s)) after %d cycle(s) — stopping cleanly.",
                        empty_streak, completed,
                    )
                    return 0
            sleep_fn(max(1.0, float(interval_seconds)))
    except KeyboardInterrupt:  # pragma: no cover - operator Ctrl-C
        logger.info("Swarm daemon stopped after %d cycle(s).", completed)
        return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run the Platform LandIntel Asset-Class Swarm.")
    parser.add_argument(
        "--mode",
        choices=(SwarmMode.SHADOW.value, SwarmMode.LIVE.value),
        default=None,
        help="Override REOS_SWARM_MODE for this invocation.",
    )
    parser.add_argument("--json", action="store_true", help="Print the full report as JSON.")
    parser.add_argument(
        "--daemon",
        action="store_true",
        help="Run continuously on REOS_SWARM_INTERVAL_SECONDS instead of one cycle.",
    )
    parser.add_argument(
        "--interval-seconds",
        type=float,
        default=None,
        help="Override the daemon loop interval (seconds).",
    )
    parser.add_argument(
        "--max-cycles",
        type=int,
        default=None,
        help="Stop the daemon after N cycles (mainly for testing).",
    )
    parser.add_argument(
        "--max-hours",
        type=float,
        default=None,
        help="Stop the daemon cleanly after N wall-clock hours (overrides "
        "REOS_SWARM_MAX_RUNTIME_HOURS). State is persisted; reports stay complete.",
    )
    parser.add_argument(
        "--stop-when-exhausted",
        action="store_true",
        help="Stop the daemon cleanly once the discovery walk is exhausted "
        "(no new cells/candidates for a few cycles). Overrides "
        "REOS_SWARM_STOP_WHEN_EXHAUSTED=1.",
    )
    args = parser.parse_args(argv)

    config = SwarmConfig.from_env()
    if args.mode is not None:
        config = replace(config, mode=SwarmMode.coerce(args.mode))

    conductor = SwarmConductor(config)

    if args.daemon:
        interval = args.interval_seconds if args.interval_seconds is not None else config.interval_seconds
        max_hours = args.max_hours if args.max_hours is not None else config.max_runtime_hours
        max_runtime_seconds = max_hours * 3600.0 if max_hours and max_hours > 0 else None
        stop_when_exhausted = args.stop_when_exhausted or config.stop_when_exhausted
        logger.info(
            "Swarm daemon starting — interval=%.0fs mode=%s max_runtime=%s stop_when_exhausted=%s",
            interval, config.mode.value,
            f"{max_hours:.1f}h" if max_runtime_seconds else "unbounded",
            stop_when_exhausted,
        )
        return run_daemon(
            conductor,
            interval_seconds=interval,
            max_cycles=args.max_cycles,
            max_runtime_seconds=max_runtime_seconds,
            stop_when_exhausted=stop_when_exhausted,
            max_empty_cycles=config.max_empty_cycles,
        )

    cycle = conductor.run_cycle()
    print(_format_summary(cycle))
    if args.json:
        print(json.dumps(cycle.to_dict(), indent=2))
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())


__all__ = ["SwarmConductor", "main", "run_daemon"]
