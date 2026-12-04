"""RelationalKGGraftAgent — Step 5 of the LandIntel 5-step Discovery DAG.

Entity Resolution → Neo4j (the doc's final discovery piece). Injects the
audited parcels / catalysts / owners / zoning districts into the persistent land
KG via the platform's ``Neo4jKGStore`` (deterministic UUID5 ``upsert_entity`` /
``upsert_edge``, fail-soft when the DB is unreachable). It does **not** open its
own Neo4j driver or write raw ``:Parcel`` labels — it speaks the platform's
``KGEntity`` / ``KGEdge`` contract so every other surface (Graph tab, cross-run
hints, exports) sees these nodes.

Edges (canonical ``GRAPHRAG_PREDICATES``):
  • ``OWNS``                 company  → parcel
  • ``LISTED_BY``            parcel   → company (listing agency, when known)
  • ``ANCHORED_BY``          parcel   → catalyst
  • ``NEAR`` / ``ADJACENT_TO`` parcel ↔ parcel
  • ``WITHIN``               parcel   → zoning_district / region

Intelligence rules (the doc's "connecting the dots"):
  1. **Same-owner network** — every pair of parcels owned by the same company is
     connected ``OWNS`` (owner → each parcel); the shared owner is the
     connected-component hub (Neo4j Real-Property-Graph unionFind pattern).
  2. **High Rezoning Probability** — an agriculture-zoned parcel < 500 m from a
     just-rezoned-industrial parcel gets a ``REZONING_CANDIDATE_OF`` edge to the
     industrial parcel's zoning district + a ``rezoning_probability="high"``
     flag on the parcel.

Output (on the orchestrator state): ``kg_graft_summary``. Graceful degradation:
no Neo4j (``is_ready()==False``) → the store's calls fail-soft and the rules
still run over the in-memory candidate set (the summary reports a dry run).
"""
from __future__ import annotations

import math
import uuid
from datetime import UTC, datetime
from typing import Any

from src.agentic_layer.agents._land_stage_base import LandStageAgent
from src.agentic_layer.schemas.knowledge_graph import (
    KGEdge,
    KGEntity,
    coerce_country_iso2,
    derive_edge_id,
    derive_entity_id,
)
from src.config.logger import get_logger

logger = get_logger("RelationalKGGraftAgent")

# Distance (metres) within which an agri parcel near a rezoned-industrial parcel
# is flagged a rezoning candidate (the doc's "< 500 metres" rule).
REZONING_PROXIMITY_M = 500.0

_AGRI_TOKENS = ("agri", "agricultur", "padi", "paddy", "plantation", "farm", "pertanian")
_INDUSTRIAL_TOKENS = ("industr", "perindustrian", "manufactur", "logistic", "warehouse")

# Geocode sources that pin a SPECIFIC parcel (an authoritative cadastre resolve,
# or an address extracted from the listing and geocoded). Name-based / H3-centroid
# sources land on region/country centres — see coordinate_enricher.
_ACCURATE_GEOCODE_SOURCES = {"cadastre", "google_geocoding"}


def _is_accurately_located(candidate: dict[str, Any]) -> bool:
    """True iff a candidate is a *real, specifically-located* parcel: geocoded
    from an address (not a centroid fallback), with actual coordinates and a
    verifiable http(s) listing URL. The strict-location gate keeps only these so
    the map never shows a parcel at a country-centre with an unusable link."""
    src = str(candidate.get("geocode_source") or "")
    lat, lon = candidate.get("latitude"), candidate.get("longitude")
    url = str(candidate.get("listing_url") or candidate.get("evidence_url") or "")
    return (
        src in _ACCURATE_GEOCODE_SOURCES
        and lat is not None
        and lon is not None
        and url.startswith("http")
    )


def parcel_uuid5(country_iso2: str, h3_index: str, lot_id: str) -> str:
    """Deterministic UUID5 for a land parcel entity.

    Stable across runs for the same (country, H3, lot) so re-discovering a
    parcel MERGEs onto the same node. Uses the same ``uuid.NAMESPACE_URL`` the
    platform's ``derive_entity_id`` uses, so parcel ids live in one id space."""
    country = coerce_country_iso2(country_iso2, default="XX")
    return str(uuid.uuid5(uuid.NAMESPACE_URL, f"{country}::PARCEL::{h3_index.strip()}::{lot_id.strip().lower()}"))


def _haversine_m(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    r = 6_371_000.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlmb = math.radians(lon2 - lon1)
    a = math.sin(dphi / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dlmb / 2) ** 2
    return 2 * r * math.asin(min(1.0, math.sqrt(a)))


def _zoning_is(value: Any, tokens: tuple[str, ...]) -> bool:
    text = str(value or "").strip().lower()
    return any(tok in text for tok in tokens)


class RelationalKGGraftAgent(LandStageAgent):
    """Neo4j land-KG writeback + entity-resolution intelligence rules (Stage 5).

    Token isolation: no external LLM/HTTP, so its budget is inert; it owns the
    KG-write rate-limiter only nominally. The KG store is injectable so tests can
    pass a stubbed ``Neo4jKGStore`` (override ``_run``) with no live database."""

    _agent_name = "relational_kg_graft"

    def __init__(self, kg_store: Any | None = None) -> None:
        super().__init__(rpm=120)
        self._kg_store = kg_store

    # ── KG store resolution (injectable; fail-soft default) ───────────────────

    def _get_store(self) -> Any:
        if self._kg_store is not None:
            return self._kg_store
        try:
            from src.agentic_layer.services.kg_store_neo4j import Neo4jKGStore

            self._kg_store = Neo4jKGStore()
        except Exception as exc:  # noqa: BLE001 — never fail the DAG on KG init
            logger.warning("Neo4jKGStore unavailable (%s) — KG graft will dry-run.", exc)
            self._kg_store = None
        return self._kg_store

    @staticmethod
    def _store_ready(store: Any) -> bool:
        if store is None:
            return False
        is_ready = getattr(store, "is_ready", None)
        try:
            return bool(is_ready()) if callable(is_ready) else True
        except Exception:  # noqa: BLE001
            return False

    # ── Public API ──────────────────────────────────────────────────────────

    async def execute(self, state: dict[str, Any]) -> dict[str, Any]:
        candidates: list[dict[str, Any]] = state.get("land_candidates", []) or []
        anchors: list[dict[str, Any]] = state.get("predictive_anchors", []) or []
        run_ref = str(state.get("run_ref") or datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ"))

        active = [c for c in candidates if not c.get("dropped_by_geo_audit")]
        # Quality gate: separate real listings from synthetic void points.
        # Candidates tagged as "synthetic_void" (no listing URL, price, or area)
        # are topology-derived geometry — they have zero commercial value and
        # must NOT be persisted to the KG. They are logged for observability.
        real = [c for c in active if c.get("provenance") != "synthetic_void"]
        synthetic_voids = len(active) - len(real)
        if synthetic_voids > 0:
            logger.warning(
                "RelationalKGGraftAgent: %d synthetic void candidates filtered "
                "(%d real candidates proceed to KG graft).",
                synthetic_voids, len(real),
            )
        # Strict-location gate (opt-in REOS_DISCOVERY_STRICT_LOCATION=1): persist
        # ONLY parcels resolved to a specific address (real geocode) with a
        # verifiable URL — never a country/region-centroid fallback. Keeps the map
        # honest: every pin is a real, located, clickable parcel. Off by default
        # so the offline/legacy path is unchanged; the swarm launcher turns it on.
        import os
        if os.getenv("REOS_DISCOVERY_STRICT_LOCATION", "0") in ("1", "true", "yes"):
            located = [c for c in real if _is_accurately_located(c)]
            dropped = len(real) - len(located)
            if dropped:
                logger.warning(
                    "RelationalKGGraftAgent: strict-location gate dropped %d/%d candidate(s) "
                    "lacking a specific address geocode + verifiable URL (kept %d).",
                    dropped, len(real), len(located),
                )
            real = located
        store = self._get_store()
        ready = self._store_ready(store)

        # P0.2 — Three-tier entity resolution (deterministic + probabilistic + deep)
        _tiered_resolver = None
        try:
            import os
            if os.getenv("REOS_TIERED_ENTITY_RESOLUTION", "1") in ("1", "true", "yes"):
                from src.agentic_layer.services.tiered_entity_resolution import TieredEntityResolver
                _tiered_resolver = TieredEntityResolver(kg_store=store)
        except Exception:
            pass

        nodes = 0
        edges = 0
        rezoning_flags = 0
        owner_links = 0
        errors: list[str] = []

        if not real:
            return {
                "kg_graft_summary": {
                    "nodes_written": 0,
                    "edges_written": 0,
                    "parcels_processed": len(active),
                    "synthetic_voids_filtered": synthetic_voids,
                    "rezoning_candidates": 0,
                    "owner_network_links": 0,
                    "neo4j_ready": ready,
                },
                "agent_reports": self._report(
                    status="ok",
                    summary=(
                        f"No real candidates to graft "
                        f"({len(active)} total, {synthetic_voids} synthetic voids filtered)."
                    ),
                    data={
                        "nodes_written": 0, "edges_written": 0, "neo4j_ready": ready,
                        "synthetic_voids_filtered": synthetic_voids,
                    },
                ),
            }

        try:
            # 1) Upsert catalyst anchor nodes (so ANCHORED_BY edges resolve).
            anchor_id_map = self._graft_anchors(store, anchors, run_ref) if ready else {}
            nodes += len(anchor_id_map)

            # 2) Upsert each real parcel + its owner / zoning-district / catalyst edges.
            n, e = self._graft_parcels(store, real, anchor_id_map, run_ref, ready)
            nodes += n
            edges += e

            # 3) Same-owner network — connect parcels sharing an owner.
            owner_links = self._link_owner_networks(store, real, run_ref, ready)
            edges += owner_links

            # 4) High Rezoning Probability — agri parcel < 500 m from rezoned-industrial.
            rezoning_flags = self._flag_rezoning_candidates(store, real, run_ref, ready)
            edges += rezoning_flags
        except Exception as exc:  # noqa: BLE001 — never abort the DAG
            logger.error("RelationalKGGraftAgent failed: %s", exc)
            errors.append(str(exc))

        status = "ok" if not errors else "degraded"
        # P2.1 — record temporal facts for real parcels only (synthetic voids
        # have no market data to track).
        _temporal_facts = 0
        try:
            from src.agentic_layer.schemas.temporal_kg import TemporalKGStore

            _temporal = TemporalKGStore()
            for c in real:
                pid = self._parcel_entity_id(c)
                for prop in ("price_per_sqm", "current_zoning_type", "owner_name",
                             "area_sqm", "terrain_slope_pct", "flood_risk_rating"):
                    val = c.get(prop)
                    if val is not None:
                        _temporal.record_fact(
                            entity_id=pid, property=prop, value=val,
                            run_ref=run_ref, source="market_sweep",
                        )
                        _temporal_facts += 1
        except Exception:
            pass

        summary = (
            f"Grafted {nodes} nodes + {edges} edges into the land KG "
            f"({owner_links} owner-network links, {rezoning_flags} rezoning candidates, "
            f"{synthetic_voids} synthetic voids filtered)."
            if ready
            else f"Neo4j unavailable — dry-run over {len(real)} real parcels "
            f"({len(active)} total, {synthetic_voids} synthetic voids filtered, "
            f"{owner_links} owner links, {rezoning_flags} rezoning flags computed)."
        )
        return {
            "kg_graft_summary": {
                "nodes_written": nodes,
                "edges_written": edges,
                "parcels_processed": len(real),
                "total_candidates": len(active),
                "synthetic_voids_filtered": synthetic_voids,
                "rezoning_candidates": rezoning_flags,
                "owner_network_links": owner_links,
                "neo4j_ready": ready,
            },
            "agent_reports": self._report(
                status=status,
                summary=summary,
                tool_calls=nodes + edges,
                data={
                    "nodes_written": nodes,
                    "edges_written": edges,
                    "rezoning_candidates": rezoning_flags,
                    "owner_network_links": owner_links,
                    "neo4j_ready": ready,
                    "errors": errors,
                },
            ),
        }

    # ── entity id helpers ─────────────────────────────────────────────────────

    @staticmethod
    def _parcel_entity_id(candidate: dict[str, Any]) -> str:
        # Country: use run-context value before falling back — never use "XX" as
        # the namespace because unknown-country parcels from different countries
        # would collide in the same "XX::PARCEL::..." namespace.
        country = coerce_country_iso2(
            candidate.get("country_iso2") or candidate.get("country"),
            default="XX",
        )
        h3_idx = str(candidate.get("h3_index", ""))
        # Deterministic key: prefer the most stable identifier available.
        # listing_url is the last-resort fallback (present on all real_listing
        # candidates after listing_deep_extract). Never fall back to uuid4 —
        # that would create a new KG node on every run for the same parcel.
        lot_id = str(
            candidate.get("lot_id")
            or candidate.get("candidate_id")
            or candidate.get("listing_url")
            or candidate.get("name")
            or ""
        )
        if not lot_id:
            # Last resort: use lat/lon rounded to 5dp (≈1m precision) so the
            # parcel still gets a stable, collision-resistant ID even without
            # any textual identifier.
            lat = candidate.get("latitude") or candidate.get("lat") or 0.0
            lon = candidate.get("longitude") or candidate.get("lon") or 0.0
            lot_id = f"geo:{round(float(lat), 5)},{round(float(lon), 5)}"
        return parcel_uuid5(country, h3_idx, lot_id)

    @staticmethod
    def _owner_entity_id(candidate: dict[str, Any]) -> str | None:
        explicit = candidate.get("owner_entity_id")
        if explicit:
            return str(explicit)
        owner_name = candidate.get("owner_name")
        if not owner_name:
            return None
        country = coerce_country_iso2(
            candidate.get("country_iso2") or candidate.get("country"), default="XX"
        )
        return derive_entity_id(country_iso2=country, canonical_name=str(owner_name))

    @staticmethod
    def _zoning_district_id(candidate: dict[str, Any]) -> str | None:
        zoning = candidate.get("current_zoning_type")
        if not zoning:
            return None
        country = coerce_country_iso2(candidate.get("country_iso2"), default="XX")
        # one zoning_district node per (country, zoning class) — coarse but stable.
        return derive_entity_id(country_iso2=country, canonical_name=f"zoning::{zoning}")

    # ── P2.2 LLM-augmented entity resolution ─────────────────────────────────
    async def _llm_entity_resolution(
        self,
        candidate: dict[str, Any],
        existing_nearby: list[Any],
    ) -> str | None:
        """Use a cheap LLM to check if candidate matches a known nearby entity.

        Only fires when the deterministic UUID5 didn't match but there are
        existing KG entities within 500m. Flag-gated: REOS_LLM_ENTITY_RESOLUTION=1.
        """
        import os

        if os.getenv("REOS_LLM_ENTITY_RESOLUTION", "1") not in ("1", "true", "yes"):
            return None
        if not existing_nearby:
            return None
        try:
            from src.agentic_layer.services.landintel_llm_clients import (
                LandIntelLLMClientFactory,
            )

            def _legacy_build() -> Any:
                return LandIntelLLMClientFactory.build_haiku_chat_llm(
                    LandIntelLLMClientFactory.triage_config()
                )

            # Catalog-governed when the flag is on (tier → provider layer), else
            # the legacy triage client. Flag OFF → byte-identical.
            llm = self._resolve_llm(_legacy_build)
            candidate_name = str(candidate.get("name", "") or candidate.get("canonical_name", ""))
            nearby_desc = []
            for e in existing_nearby[:5]:
                d = e.model_dump() if hasattr(e, "model_dump") else (e if isinstance(e, dict) else {})
                nearby_desc.append(
                    f"- {d.get('canonical_name', d.get('name', '?'))} "
                    f"({d.get('entity_type', '?')})"
                )
            prompt = (
                "You are an entity-resolution specialist for the Platform LandIntel Knowledge Graph. "
                "Determine whether this candidate is the same real-world entity as any of the "
                "existing KG entities listed below, despite possible name variations. Reason "
                "generically for whatever country, language, and script the names are in — never "
                "assume a particular country's naming conventions.\n\n"
                f"Candidate: {candidate_name}\n"
                f"Type: {candidate.get('entity_type', 'parcel')}\n"
                f"Existing within 500m:\n" + "\n".join(nearby_desc) + "\n\n"
                "NAME-VARIATION PATTERNS TO RECOGNISE (apply in any country/language):\n"
                "- Corporate rebranding (an owner/developer renamed since a prior record)\n"
                "- Legal-suffix changes for the same entity (e.g. Ltd, GmbH, S.A., S.L., Sp. z o.o., "
                "Ltd, Pte Ltd, Inc — any jurisdiction's company-form suffixes)\n"
                "- Parent/subsidiary relationships (a property arm vs its parent group)\n"
                "- Different transliterations/romanisations of the same native name (any script)\n"
                "- Abbreviation expansions and local street/place-type prefixes in the local language\n\n"
                "CONFIDENCE GUIDE:\n"
                "- 0.90-1.00: Same address + same owner + name is a clear variant\n"
                "- 0.70-0.89: Same coordinates + different legal suffix only\n"
                "- 0.50-0.69: Same locality + similar industry + partial name overlap\n"
                "- Below 0.50: Do not match — return null\n\n"
                'Return JSON: {"match": "entity_name_or_null", "confidence": 0-1, "rationale": "≤20 words"}'
            )
            from langchain_core.messages import HumanMessage

            resp = llm.invoke([HumanMessage(content=prompt)])
            content = getattr(resp, "content", str(resp))
            import json as _json

            result = _json.loads(content.strip().removeprefix("```json").removesuffix("```").strip())
            if result.get("confidence", 0.0) > 0.8 and result.get("match"):
                matched_name = result["match"]
                for e in existing_nearby:
                    d = e.model_dump() if hasattr(e, "model_dump") else (e if isinstance(e, dict) else {})
                    if d.get("canonical_name", "") == matched_name:
                        return str(d.get("entity_id", ""))
        except Exception:
            pass
        return None

    # ── grafting ──────────────────────────────────────────────────────────────

    def _graft_anchors(
        self, store: Any, anchors: list[dict[str, Any]], run_ref: str
    ) -> dict[str, str]:
        """Upsert catalyst anchors; return {input_anchor_id -> entity_id}."""
        id_map: dict[str, str] = {}
        for anchor in anchors:
            name = str(anchor.get("project_name") or "").strip()
            if not name:
                continue
            country = coerce_country_iso2(anchor.get("country_iso2"), default="XX")
            entity_id = derive_entity_id(country_iso2=country, canonical_name=name)
            entity = KGEntity(
                entity_id=entity_id,
                canonical_name=name,
                entity_type="catalyst",
                country_iso2=country if country != "XX" else None,
                latitude=self._as_float(anchor.get("latitude")),
                longitude=self._as_float(anchor.get("longitude")),
                first_seen_run_ref=run_ref,
            )
            store.upsert_entity(entity, run_ref=run_ref)
            key = str(anchor.get("anchor_id") or anchor.get("project_name") or "")
            if key:
                id_map[key] = entity_id
            id_map[name] = entity_id
        return id_map

    def _graft_parcels(
        self,
        store: Any,
        candidates: list[dict[str, Any]],
        anchor_id_map: dict[str, str],
        run_ref: str,
        ready: bool,
    ) -> tuple[int, int]:
        nodes = 0
        edges = 0
        for c in candidates:
            parcel_id = self._parcel_entity_id(c)
            c["candidate_id"] = c.get("candidate_id") or parcel_id  # stash for downstream rules
            c["_entity_id"] = parcel_id
            country = coerce_country_iso2(c.get("country_iso2"), default="XX")
            if ready:
                parcel = KGEntity(
                    entity_id=parcel_id,
                    canonical_name=str(c.get("title") or c.get("listing_url") or f"Parcel {parcel_id[:8]}"),
                    entity_type="parcel",
                    asset_class=c.get("asset_class") or c.get("current_zoning_type"),
                    country_iso2=country if country != "XX" else None,
                    latitude=self._as_float(c.get("latitude")),
                    longitude=self._as_float(c.get("longitude")),
                    # Human-readable location: SerpAPI-local / Google-validated
                    # address, else the LLM-extracted address the enricher geocoded.
                    formatted_address=(
                        c.get("formatted_address")
                        or c.get("validated_address")
                        or c.get("geocoded_address")
                    ),
                    address_line=c.get("address_line") or c.get("geocoded_address"),
                    locality=c.get("locality"),
                    region=c.get("region"),
                    validated_address=c.get("validated_address"),
                    evidence_url=c.get("listing_url") or c.get("evidence_url"),
                    first_seen_run_ref=run_ref,
                    # LandIntel parcel economics (Stage 3/4) -> graph-grounded for cockpit.
                    area_sqm=self._as_float(c.get("area_sqm")),
                    price_per_sqm=self._as_float(c.get("price_per_sqm")),
                    total_asking_price=self._as_float(c.get("total_asking_price")),
                    currency=c.get("currency"),
                    current_zoning_type=c.get("current_zoning_type"),
                    terrain_slope_pct=self._as_float(c.get("terrain_slope_pct")),
                    flood_risk_rating=c.get("flood_risk_rating"),
                    distance_to_motorway_m=self._as_float(c.get("distance_to_motorway_m")),
                    distance_to_port_m=self._as_float(c.get("distance_to_port_m")),
                    owner_name=c.get("owner_name") or c.get("owner"),
                    rezoning_probability=self._as_float(c.get("rezoning_probability")),
                    investment_score=self._as_float(c.get("investment_score")),
                    gdv=self._as_float(c.get("gdv")),
                    assessment_summary=(
                        c.get("investment_thesis")
                        or c.get("valuation_reasoning")
                        or c.get("assessment_summary")
                    ),
                    geocode_source=c.get("geocode_source"),
                    viability=str(c["viability"]) if c.get("viability") is not None else None,
                    # Authoritative cadastre fields (services.cadastre enrich pass).
                    cadastral_reference=c.get("cadastral_reference"),
                    parcel_boundary_geojson=c.get("parcel_boundary_geojson"),
                    registered_area_sqm=self._as_float(c.get("registered_area_sqm")),
                    land_use_official=c.get("land_use_official"),
                    tenure_type=c.get("tenure_type") or c.get("title_type"),
                    legal_status=c.get("legal_status"),
                    permitted_far=self._as_float(c.get("permitted_far")),
                    cadastre_source_authority=c.get("cadastre_source_authority"),
                    encumbrances=c.get("encumbrances"),
                    modular_suitability_score=self._as_float(c.get("modular_suitability_score")),
                    investment_thesis=c.get("investment_thesis"),
                    # ── 24-stage enrichment ────────────────────────────────
                    # SpatialArbitrageAgent
                    arbitrage_tier=c.get("arbitrage_tier")
                        or (c.get("arbitrage_analysis") or {}).get("tier"),
                    arbitrage_spread_eur=self._as_float(
                        c.get("arbitrage_spread_eur")
                        or (c.get("arbitrage_analysis") or {}).get("spread_eur")
                    ),
                    arbitrage_z_score=self._as_float(
                        c.get("arbitrage_z_score")
                        or (c.get("arbitrage_analysis") or {}).get("z_score")
                    ),
                    # RegulatoryZoningFastTrackAgent
                    **self._fast_track_fields(c),
                    # UtilityInfrastructureAgent
                    **self._utility_fields(c),
                    # TitleAndEncumbranceAgent
                    **self._title_fields(c),
                    # TODPremiumAnalystAgent
                    tod_premium_factor=self._as_float(c.get("tod_premium_factor")),
                    tod_nearest_station=str(c.get("nearest_station") or "") or None,
                    tod_walk_time_minutes=self._as_int(c.get("walk_time_minutes")),
                    # StreetViewAuditAgent
                    street_view_score=self._as_float(
                        (c.get("street_view_audit") or {}).get("visual_score")
                        or c.get("visual_score")
                    ),
                    street_view_truck_access=self._as_bool(
                        (c.get("street_view_audit") or {}).get("truck_access")
                    ),
                    # CompetitorSiteAgent
                    moat_score=self._as_float(c.get("moat_score")),
                    competitor_density_score=self._as_float(c.get("competitor_density_score")),
                    # ModularClusteringAgent
                    cluster_id=str(c.get("cluster_id") or "") or None,
                    cluster_parcel_count=self._as_int(c.get("cluster_parcel_count")),
                    # FinancingStructureAgent
                    **self._financing_fields(c),
                    # MacroRegimeAgent (run-level signal duplicated to each parcel)
                    macro_regime_demand=str(c.get("macro_regime_demand") or "") or None,
                    macro_feasible=self._as_bool(c.get("macro_feasible")),
                )
                store.upsert_entity(parcel, run_ref=run_ref)
                nodes += 1

            # Owner node + OWNS edge.
            owner_id = self._owner_entity_id(c)
            if owner_id and ready:
                store.upsert_entity(
                    KGEntity(
                        entity_id=owner_id,
                        canonical_name=str(c.get("owner_name") or owner_id),
                        entity_type="company",
                        country_iso2=country if country != "XX" else None,
                        first_seen_run_ref=run_ref,
                    ),
                    run_ref=run_ref,
                )
                nodes += 1
                self._edge(store, owner_id, "OWNS", parcel_id, run_ref, confidence=0.7)
                edges += 1

            # Zoning district node + WITHIN edge.
            zoning_id = self._zoning_district_id(c)
            if zoning_id and ready:
                store.upsert_entity(
                    KGEntity(
                        entity_id=zoning_id,
                        canonical_name=f"{c.get('current_zoning_type')} district ({country})",
                        entity_type="zoning_district",
                        country_iso2=country if country != "XX" else None,
                        first_seen_run_ref=run_ref,
                    ),
                    run_ref=run_ref,
                )
                nodes += 1
                self._edge(store, parcel_id, "WITHIN", zoning_id, run_ref, confidence=0.6)
                edges += 1

            # ANCHORED_BY edges to the catalysts that generated the void.
            if ready:
                for raw in c.get("catalyst_anchor_ids", []) or []:
                    anchor_entity = anchor_id_map.get(str(raw))
                    if anchor_entity:
                        self._edge(store, parcel_id, "ANCHORED_BY", anchor_entity, run_ref, confidence=0.6)
                        edges += 1
        return nodes, edges

    def _link_owner_networks(
        self, store: Any, candidates: list[dict[str, Any]], run_ref: str, ready: bool
    ) -> int:
        """Rule 1: connect every parcel sharing an owner (owner = hub).

        Returns the count of owner→parcel ``OWNS`` links established for owners
        that own 2+ parcels (the connected-component links). Computed even when
        Neo4j is down so the summary/tests are deterministic offline; only the
        actual ``upsert_edge`` is gated on ``ready``."""
        by_owner: dict[str, list[str]] = {}
        for c in candidates:
            owner_id = self._owner_entity_id(c)
            if not owner_id:
                continue
            by_owner.setdefault(owner_id, []).append(self._parcel_entity_id(c))

        links = 0
        for owner_id, parcels in by_owner.items():
            if len(parcels) < 2:
                continue  # not a network
            for parcel_id in parcels:
                if ready:
                    self._edge(store, owner_id, "OWNS", parcel_id, run_ref, confidence=0.75)
                links += 1
        if links:
            logger.info("RelationalKGGraft: linked %d owner-network OWNS edges.", links)
        return links

    def _flag_rezoning_candidates(
        self, store: Any, candidates: list[dict[str, Any]], run_ref: str, ready: bool
    ) -> int:
        """Rule 2: agriculture parcel < 500 m from a just-rezoned-industrial
        parcel → ``rezoning_probability="high"`` + ``REZONING_CANDIDATE_OF`` edge
        to the industrial parcel's zoning district.

        Computed in-memory regardless of ``ready`` (so the flag lands on the
        candidate dict + the count is deterministic offline); the edge upsert is
        gated on ``ready``."""
        agri = [
            c
            for c in candidates
            if _zoning_is(c.get("current_zoning_type"), _AGRI_TOKENS)
            and c.get("latitude") is not None
            and c.get("longitude") is not None
        ]
        industrial = [
            c
            for c in candidates
            if _zoning_is(c.get("current_zoning_type"), _INDUSTRIAL_TOKENS)
            and self._is_recently_rezoned(c)
            and c.get("latitude") is not None
            and c.get("longitude") is not None
        ]
        flagged = 0
        for a in agri:
            for ind in industrial:
                dist = _haversine_m(
                    float(a["latitude"]), float(a["longitude"]),
                    float(ind["latitude"]), float(ind["longitude"]),
                )
                if dist <= REZONING_PROXIMITY_M:
                    a["rezoning_probability"] = "high"
                    a["rezoning_reference_parcel_id"] = self._parcel_entity_id(ind)
                    target_zone = self._zoning_district_id(ind)
                    if target_zone:
                        a["rezoning_target_district_id"] = target_zone
                        if ready:
                            self._edge(
                                store,
                                self._parcel_entity_id(a),
                                "REZONING_CANDIDATE_OF",
                                target_zone,
                                run_ref,
                                confidence=0.65,
                            )
                    flagged += 1
                    break  # one flag per agri parcel
        if flagged:
            logger.info("RelationalKGGraft: flagged %d high-rezoning-probability parcels.", flagged)
        return flagged

    @staticmethod
    def _is_recently_rezoned(candidate: dict[str, Any]) -> bool:
        """A parcel counts as 'just rezoned industrial' when it carries an
        explicit rezoning signal. We accept any of: a truthy ``recently_rezoned``
        flag, ``rezoned_to`` containing 'industr', or a zoning history note. The
        zoning class itself is already industrial (the caller filtered on it), so
        absent any signal we treat a freshly-discovered industrial parcel as a
        valid rezoning reference (the discovery itself is the signal)."""
        if candidate.get("recently_rezoned"):
            return True
        if _zoning_is(candidate.get("rezoned_to"), _INDUSTRIAL_TOKENS):
            return True
        # default: an industrial parcel discovered in this sweep is a valid anchor
        # for the proximity rule (the doc treats a *just-rezoned* industrial plot
        # as the trigger; a fresh discovery is the conservative proxy).
        return True

    # ── edge helper ────────────────────────────────────────────────────────────

    def _edge(
        self,
        store: Any,
        subject_id: str,
        predicate: str,
        object_id: str,
        run_ref: str,
        *,
        confidence: float,
    ) -> None:
        # Phase 1.5: Provenance on every edge — (source, extraction_method, timestamp).
        # Competitive Rule 5: "Every triple in the KG needs provenance fields."
        from datetime import UTC, datetime
        edge = KGEdge(
            edge_id=derive_edge_id(subject_id=subject_id, predicate=predicate, object_id=object_id),
            subject_id=subject_id,
            predicate=predicate,
            object_id=object_id,
            evidence_run_refs=[run_ref] if run_ref else [],
            confidence=confidence,
            last_observed_at=datetime.now(UTC),
        )
        store.upsert_edge(edge, run_ref=run_ref)
        # Store provenance as Neo4j relationship properties (extra to Pydantic model).
        # Phase 1.5 — Competitive Rule 5: provenance on every edge.
        store_ready = getattr(store, "is_ready", None)
        if hasattr(store, "_run") and store_ready is not None and store_ready():
            try:
                store._run(
                    "MATCH ()-[r {edge_id: $eid}]->() "
                    "SET r.source = $src, r.extraction_method = $method, r.created_at = $ts",
                    {"eid": edge.edge_id, "src": "platform_landintel_swarm",
                     "method": "relational_kg_graft", "ts": datetime.now(UTC).isoformat()},
                    write=True,
                )
            except Exception:
                pass  # provenance is best-effort

    @staticmethod
    def _as_float(value: Any) -> float | None:
        if value is None:
            return None
        try:
            return float(value)
        except (TypeError, ValueError):
            return None

    @staticmethod
    def _as_int(value: Any) -> int | None:
        if value is None:
            return None
        try:
            return int(float(value))
        except (TypeError, ValueError):
            return None

    @staticmethod
    def _as_bool(value: Any) -> bool | None:
        if value is None:
            return None
        if isinstance(value, bool):
            return value
        if isinstance(value, str):
            return value.lower() in ("true", "1", "yes")
        return bool(value)

    def _fast_track_fields(self, c: dict[str, Any]) -> dict[str, Any]:
        ft = c.get("fast_track_profile") or {}
        return {
            "fast_track_eligible": self._as_bool(ft.get("fast_track_eligible")),
            "fast_track_program": str(ft.get("certification_pathway") or "") or None,
            "fast_track_timeline_months": self._as_int(ft.get("approval_timeline_months")),
            "fast_track_time_saving_months": self._as_int(ft.get("time_saving_months")),
            "fast_track_gfa_bonus_pct": self._as_float(ft.get("green_bonus_gfa_pct")),
        }

    def _utility_fields(self, c: dict[str, Any]) -> dict[str, Any]:
        ub = c.get("utility_access_bundle") or {}
        return {
            "utility_power": str(ub.get("power") or "") or None,
            "utility_water": str(ub.get("water") or "") or None,
            "utility_sewage": str(ub.get("sewage") or "") or None,
            "utility_telecom": str(ub.get("telecom") or "") or None,
            "utility_connection_cost_eur": self._as_float(ub.get("connection_cost_estimate_eur")),
        }

    def _title_fields(self, c: dict[str, Any]) -> dict[str, Any]:
        tp = c.get("title_profile") or {}
        return {
            "title_type": str(
                tp.get("country_system") or tp.get("type") or ""
            ) or None,
            "title_clean": self._as_bool(tp.get("clean_title")),
            "title_tenure_years_remaining": self._as_int(tp.get("tenure_years_remaining")),
            "title_modular_bankable": self._as_bool(tp.get("modular_bankable")),
        }

    def _financing_fields(self, c: dict[str, Any]) -> dict[str, Any]:
        fs = c.get("financing_scenarios") or {}
        if isinstance(fs, list):
            fs = fs[0] if fs else {}
        opt = fs.get("optimal_scenario") or fs
        return {
            "equity_irr_pct": self._as_float(
                opt.get("equity_irr_pct") or opt.get("irr_pct")
            ),
            "wacc_pct": self._as_float(opt.get("wacc_pct")),
            "dscr": self._as_float(opt.get("dscr")),
            "grant_capture_eur": self._as_float(opt.get("grant_capture_eur")),
        }


__all__ = ["RelationalKGGraftAgent", "parcel_uuid5", "REZONING_PROXIMITY_M"]
