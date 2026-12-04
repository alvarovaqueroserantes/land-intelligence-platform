"""Neo4jKGStore — native graph-database backbone for the persistent KG (B0).

This is the third `KGStoreInterface` backend (alongside the JSON-on-disk
`KGStore` and the `PostgresKGStore`). It is the chosen production path for the
autonomous Flow-1 swarm: a native graph database gives lock-per-node concurrent
writes (via `MERGE`) for the parallel Region Planners, first-class relationship
queries for cross-run hints, and a native visual surface (Neo4j Browser/Bloom).

Selection is via `REOS_KG_STORE=neo4j` (see `kg_store.get_default_kg_store`).
Credentials come from `NEO4J_URI` / `NEO4J_USERNAME` / `NEO4J_PASSWORD`
(Neo4j AuraDB uses a `neo4j+s://…` URI, which carries TLS in the scheme — the
official driver manages its own TLS, so `runtime.net.tls_verify` does not apply
here). When the driver is unreachable the adapter reports `is_ready()=False` and
the factory falls back to the JSON store, keeping the offline default green.

Schema:
  (:Entity {entity_id UNIQUE, canonical_name, entity_type, country_iso2,
            asset_class, latitude, longitude, location POINT,
            name_prefix, …KGEntity fields…})
  (:Entity)-[:<PREDICATE> {edge_id, confidence, evidence_run_refs,
                           last_observed_at}]->(:Entity)
where `<PREDICATE>` is one of the four canonical `GRAPHRAG_PREDICATES`.

Merge semantics mirror `KGStore`/`PostgresKGStore` exactly (aliases/source_ids
union capped at 32; first_seen preserved, last_seen refreshed; newer location
metadata overrides stale; edge confidence as a run-ref-weighted running mean).

Reference: docs/technical/swarm-multiagent-architecture.md (KG backbone),
docs/technical/knowledge-graph.md, docs-vault:docs/08-knowledge/wtb/improvement-plan/2026-05-09_sitescout-improvement-plan.md §8.
"""

from __future__ import annotations

import hashlib
import json
import logging
from datetime import UTC, datetime
from typing import Any

from src.agentic_layer.schemas.knowledge_graph import (
    KGEdge,
    KGEntity,
    KGHint,
    normalize_canonical_name,
)
from src.agentic_layer.schemas.provenance import GRAPHRAG_PREDICATES

logger = logging.getLogger(__name__)

# KGEntity scalar/list field names that round-trip through the node property
# map. `location` (a Neo4j point) and `name_prefix` (the blocking index) are
# internal node properties and are deliberately excluded from this set so they
# never leak into a `KGEntity(**props)` reconstruction (the model is
# `extra="forbid"`).
_ENTITY_FIELDS: tuple[str, ...] = (
    "entity_id",
    "canonical_name",
    "entity_type",
    "country_iso2",
    "asset_class",
    "first_seen_run_ref",
    "last_seen_run_ref",
    "aliases",
    "industry_code",
    "industry_label",
    "latitude",
    "longitude",
    "address_line",
    "locality",
    "region",
    "formatted_address",
    "place_id",
    "volume_gdv_known",
    "source_ids",
    # M6 Google geo-context.
    "elevation_m",
    "air_quality_aqi",
    "solar_yearly_kwh",
    "validated_address",
    # Curated cockpit/report assessment fields (latest discovery signal).
    "estimated_gdv",
    "valuation_citation",
    "website",
    "phone",
    "evidence_url",
    "land_relevance_score",
    "confidence_score",
    "assessment_summary",
    "rating",
    "reviews_count",
    # LandIntel parcel economics (graph-grounded for the Map popup + Report land columns).
    "area_sqm",
    "price_per_sqm",
    "total_asking_price",
    "currency",
    "current_zoning_type",
    "terrain_slope_pct",
    "flood_risk_rating",
    "distance_to_motorway_m",
    "distance_to_port_m",
    "owner_name",
    "rezoning_probability",
    "investment_score",
    "gdv",
    "viability",
    # Coordinate provenance (strict-location gate reads this cross-run).
    "geocode_source",
    "nonlinear_viability",
    # Modular-home reasoning (single-parcel thesis + suitability).
    "modular_suitability_score",
    "investment_thesis",
    # Authoritative cadastre attributes (present only for cadastre-enriched parcels).
    "cadastral_reference",
    "parcel_boundary_geojson",
    "registered_area_sqm",
    "land_use_official",
    "tenure_type",
    "legal_status",
    "permitted_far",
    "cadastre_source_authority",
    "encumbrances",
)

# Constraints + indexes. All `IF NOT EXISTS` → idempotent on every startup.
_SCHEMA_DDL: tuple[str, ...] = (
    "CREATE CONSTRAINT entity_id_unique IF NOT EXISTS FOR (e:Entity) REQUIRE e.entity_id IS UNIQUE",
    "CREATE INDEX entity_country IF NOT EXISTS FOR (e:Entity) ON (e.country_iso2)",
    "CREATE INDEX entity_category IF NOT EXISTS FOR (e:Entity) ON (e.asset_class)",
    "CREATE INDEX entity_type IF NOT EXISTS FOR (e:Entity) ON (e.entity_type)",
    "CREATE INDEX entity_name_prefix IF NOT EXISTS FOR (e:Entity) ON (e.name_prefix)",
    # Bonus geo index for proximity hints (Neo4j point index).
    "CREATE POINT INDEX entity_location IF NOT EXISTS FOR (e:Entity) ON (e.location)",
)


def _name_prefix(canonical_name: str) -> str:
    """The documented 2-token normalized blocking prefix (mirrors the JSON +
    Postgres stores so cross-backend blocking keys are identical)."""
    from src.agentic_layer.services.entity_resolver import _normalized_name_prefix

    return _normalized_name_prefix(normalize_canonical_name(canonical_name), n_tokens=2)


class Neo4jKGStore:
    """Neo4j-backed KG conforming to `KGStoreInterface` (+ `all_entities()`).

    All Cypher execution funnels through the single `_run` seam, which makes
    the adapter hermetically testable: a test can subclass and override `_run`
    to record queries and return canned rows, with no `neo4j` package or live
    database required.
    """

    # E7 — OSI Semantic Data Labeling: field metadata so LLMs understand
    # what each property means (Cotality OSI standard pattern, 2026).
    FIELD_METADATA: dict[str, dict[str, str]] = {
        "price_per_sqm": {
            "description": "Price per square meter in local currency",
            "unit": "currency/m²",
            "source": "extracted from property listing pages via LLM",
        },
        "area_sqm": {
            "description": "Land area in square meters",
            "unit": "m²",
            "source": "extracted from property listing pages via LLM",
        },
        "current_zoning_type": {
            "description": "Current zoning classification of the land parcel",
            "values": "industrial, residential, commercial, agricultural, mixed_use, transit_oriented",
            "source": "extracted from property listing pages or government records",
        },
        "owner_name": {
            "description": "Legal entity or individual that owns the land parcel",
            "source": "extracted from property listing pages",
        },
        "total_asking_price": {
            "description": "Total asking price in local currency",
            "unit": "currency",
            "source": "extracted from property listing pages",
        },
        "currency": {
            "description": "ISO 4217 currency code for prices",
            "values": "MYR, SGD, VND, THB, USD, IDR, PHP",
            "source": "extracted from listing or inferred from country",
        },
        "gdv": {
            "description": "Gross Development Value — area_sqm × price_per_sqm",
            "unit": "currency",
            "source": "calculated from extracted fields",
        },
        "investment_score": {
            "description": "Composite investment quality score [0-1], weighted blend of tier prior, GDV magnitude, catalyst proximity, rezoning upside, country confidence",
            "unit": "probability",
            "source": "LandValuationSpecialist deterministic scoring",
        },
        "catalyst_proximity": {
            "description": "Normalised proximity to nearest infrastructure catalyst [0-1]",
            "source": "calculated from ANCHORED_BY edge distance",
        },
        "rezoning_probability": {
            "description": "Probability of rezoning from agricultural to higher-value use",
            "source": "RelationalKGGraftAgent rezoning candidate detection",
        },
        "terrain_slope_pct": {
            "description": "Terrain slope percentage at the parcel location",
            "unit": "%",
            "source": "elevation data (Google Elevation API or SRTM)",
        },
        "flood_risk_rating": {
            "description": "Flood risk assessment for the parcel location",
            "values": "low, medium, high, severe",
            "source": "flood zone data or terrain analysis",
        },
        "needs_review": {
            "description": "Flag indicating parcel requires human review before final decision",
            "source": "Human-in-the-Loop approval gate (E3)",
        },
    }

    def __init__(
        self,
        *,
        uri: str | None = None,
        username: str | None = None,
        password: str | None = None,
        database: str | None = None,
        driver: Any | None = None,
        ensure_schema: bool = True,
    ) -> None:
        import os

        self._uri = uri or os.getenv("NEO4J_URI")
        self._username = username or os.getenv("NEO4J_USERNAME") or os.getenv("NEO4J_USER")
        self._password = password or os.getenv("NEO4J_PASSWORD")
        self._database = database or os.getenv("NEO4J_DATABASE") or "neo4j"
        self._driver: Any = driver
        self._ready = driver is not None
        if driver is None and self._uri and self._username and self._password:
            self._connect()
        elif driver is None:
            logger.info("Neo4jKGStore constructed without URI/credentials; calls will fail-soft.")
        if ensure_schema and self._ready:
            self._ensure_schema()

    # ── Connection management ─────────────────────────────────────────

    def _connect(self) -> None:
        if not (self._uri and self._username and self._password):
            self._ready = False
            return
        try:
            from neo4j import GraphDatabase
        except ImportError as exc:  # pragma: no cover — optional dep
            logger.warning(
                "neo4j driver not installed (pip install neo4j); Neo4jKGStore not ready: %s",
                exc,
            )
            self._driver = None
            self._ready = False
            return
        try:
            self._driver = GraphDatabase.driver(self._uri, auth=(self._username, self._password))
            self._driver.verify_connectivity()
            self._ready = True
            logger.info("Neo4jKGStore connected (database=%s).", self._database)
        except Exception as exc:  # noqa: BLE001 — defensive, fail-soft
            logger.warning("Neo4jKGStore connect failed: %s. Falling back.", exc)
            self._driver = None
            self._ready = False

    def is_ready(self) -> bool:
        return bool(self._ready and self._driver is not None)

    def close(self) -> None:
        if self._driver is not None:
            try:
                self._driver.close()
            except Exception as exc:  # noqa: BLE001
                logger.debug("Neo4jKGStore close failed: %s", exc)

    def _ensure_schema(self) -> None:
        """Best-effort constraint + index creation. Schema commands run in
        auto-commit (not a managed transaction). A failure on any single
        statement (e.g. an AuraDB tier that lacks point indexes) is logged
        and does not block the rest of the adapter."""
        if not self.is_ready():
            return
        try:
            with self._driver.session(database=self._database) as session:
                for stmt in _SCHEMA_DDL:
                    try:
                        session.run(stmt).consume()
                    except Exception as exc:  # noqa: BLE001
                        logger.warning("Neo4jKGStore schema stmt skipped (%s): %s", stmt, exc)
            logger.info("Neo4jKGStore schema ensured.")
        except Exception as exc:  # noqa: BLE001
            logger.warning("Neo4jKGStore schema init failed: %s", exc)

    # ── Execution seam (overridable in tests) ─────────────────────────

    def _run(
        self, cypher: str, params: dict[str, Any] | None = None, *, write: bool = False
    ) -> list[dict[str, Any]]:
        """Execute a Cypher statement and return rows as plain dicts.

        This is the single point every read/write goes through; tests subclass
        and override it to assert on query shape without a live database.
        Transient errors (deadlocks, DNS, connection drops) are retried with
        exponential backoff so concurrent swarm desks don't lose KG writes."""
        if not self.is_ready():
            return []
        params = params or {}

        def _work(tx: Any) -> list[dict[str, Any]]:
            result = tx.run(cypher, **params)
            return [dict(record) for record in result]

        import time as _time
        _MAX_RETRIES = 3
        _BASE_DELAY = 0.5  # seconds, doubles each retry

        for attempt in range(_MAX_RETRIES + 1):
            try:
                with self._driver.session(database=self._database) as session:
                    if write:
                        return session.execute_write(_work)
                    return session.execute_read(_work)
            except Exception as exc:  # noqa: BLE001 — fail-soft with retry
                _msg = str(exc).lower()
                _transient = any(tok in _msg for tok in (
                    "deadlock", "transient", "session expired",
                    "service unavailable", "dns", "connection",
                    "connectivity", "timeout", "leader not available",
                ))
                if _transient and attempt < _MAX_RETRIES:
                    delay = _BASE_DELAY * (2 ** attempt)
                    logger.warning(
                        "Neo4jKGStore transient error (attempt %d/%d, retry in %.1fs): %s",
                        attempt + 1, _MAX_RETRIES, delay,
                        cypher.split("\n", 1)[0],
                    )
                    _time.sleep(delay)
                    continue
                logger.warning(
                    "Neo4jKGStore query failed (%s): %s", cypher.split("\n", 1)[0], exc
                )
                return []

    # ── Param / row mappers ───────────────────────────────────────────

    @staticmethod
    def _entity_to_params(entity: KGEntity, run_ref: str) -> dict[str, Any]:
        return {
            "entity_id": entity.entity_id,
            "canonical_name": entity.canonical_name,
            "entity_type": entity.entity_type,
            "country_iso2": entity.country_iso2,
            "asset_class": entity.asset_class,
            "first_seen_run_ref": entity.first_seen_run_ref,
            "run_ref": run_ref or "unknown",
            "aliases": list(dict.fromkeys(entity.aliases or []))[:32],
            "source_ids": list(dict.fromkeys(entity.source_ids or []))[:32],
            "industry_code": entity.industry_code,
            "industry_label": entity.industry_label,
            "latitude": entity.latitude,
            "longitude": entity.longitude,
            "address_line": entity.address_line,
            "locality": entity.locality,
            "region": entity.region,
            "formatted_address": entity.formatted_address,
            "place_id": entity.place_id,
            "volume_gdv_known": entity.volume_gdv_known,
            "elevation_m": entity.elevation_m,
            "air_quality_aqi": entity.air_quality_aqi,
            "solar_yearly_kwh": entity.solar_yearly_kwh,
            "validated_address": entity.validated_address,
            "estimated_gdv": entity.estimated_gdv,
            "valuation_citation": entity.valuation_citation,
            "website": entity.website,
            "phone": entity.phone,
            "evidence_url": entity.evidence_url,
            "land_relevance_score": entity.land_relevance_score,
            "confidence_score": entity.confidence_score,
            "assessment_summary": entity.assessment_summary,
            "rating": entity.rating,
            "reviews_count": entity.reviews_count,
            "area_sqm": entity.area_sqm,
            "price_per_sqm": entity.price_per_sqm,
            "total_asking_price": entity.total_asking_price,
            "currency": entity.currency,
            "current_zoning_type": entity.current_zoning_type,
            "terrain_slope_pct": entity.terrain_slope_pct,
            "flood_risk_rating": entity.flood_risk_rating,
            "distance_to_motorway_m": entity.distance_to_motorway_m,
            "distance_to_port_m": entity.distance_to_port_m,
            "owner_name": entity.owner_name,
            "rezoning_probability": entity.rezoning_probability,
            "investment_score": entity.investment_score,
            "gdv": entity.gdv,
            "viability": entity.viability,
            "geocode_source": entity.geocode_source,
            "nonlinear_viability": entity.nonlinear_viability,
            "modular_suitability_score": entity.modular_suitability_score,
            "investment_thesis": entity.investment_thesis,
            "cadastral_reference": entity.cadastral_reference,
            "parcel_boundary_geojson": entity.parcel_boundary_geojson,
            "registered_area_sqm": entity.registered_area_sqm,
            "land_use_official": entity.land_use_official,
            "tenure_type": entity.tenure_type,
            "legal_status": entity.legal_status,
            "permitted_far": entity.permitted_far,
            "cadastre_source_authority": entity.cadastre_source_authority,
            "encumbrances": entity.encumbrances,
            "name_prefix": _name_prefix(entity.canonical_name),
        }

    @staticmethod
    def _node_to_entity(props: dict[str, Any] | None) -> KGEntity | None:
        if not props:
            return None
        filtered = {k: props[k] for k in _ENTITY_FIELDS if k in props and props[k] is not None}
        if "entity_id" not in filtered or "canonical_name" not in filtered:
            return None
        try:
            return KGEntity(**filtered)
        except Exception as exc:  # noqa: BLE001
            logger.warning("Neo4jKGStore: skipping invalid node %r: %s", props, exc)
            return None

    @staticmethod
    def _row_to_edge(row: dict[str, Any]) -> KGEdge | None:
        try:
            last_observed = row.get("last_observed_at")
            return KGEdge(
                edge_id=str(row["edge_id"]),
                subject_id=str(row["subject_id"]),
                predicate=str(row["predicate"]),
                object_id=str(row["object_id"]),
                evidence_run_refs=list(row.get("evidence_run_refs") or []),
                confidence=float(row.get("confidence") or 0.0),
                **({"last_observed_at": last_observed} if last_observed else {}),
            )
        except Exception as exc:  # noqa: BLE001
            logger.warning("Neo4jKGStore: skipping invalid edge row %r: %s", row, exc)
            return None

    # ── KGStoreInterface surface ──────────────────────────────────────

    def upsert_entity(self, entity: KGEntity, *, run_ref: str) -> KGEntity:
        """Idempotent MERGE-by-entity_id. Concurrent regions are safe: MERGE
        takes a node lock. Merge semantics mirror the JSON/Postgres stores."""
        if not self.is_ready():
            return entity
        cypher = """
        MERGE (e:Entity {entity_id: $entity_id})
        ON CREATE SET e.first_seen_run_ref = coalesce($first_seen_run_ref, $run_ref)
        SET e.last_seen_run_ref = $run_ref,
            e.canonical_name = coalesce($canonical_name, e.canonical_name),
            e.entity_type = coalesce($entity_type, e.entity_type),
            e.country_iso2 = coalesce($country_iso2, e.country_iso2),
            e.asset_class = coalesce($asset_class, e.asset_class),
            e.industry_code = coalesce($industry_code, e.industry_code),
            e.industry_label = coalesce($industry_label, e.industry_label),
            e.latitude = coalesce($latitude, e.latitude),
            e.longitude = coalesce($longitude, e.longitude),
            e.address_line = coalesce($address_line, e.address_line),
            e.locality = coalesce($locality, e.locality),
            e.region = coalesce($region, e.region),
            e.formatted_address = coalesce($formatted_address, e.formatted_address),
            e.place_id = coalesce($place_id, e.place_id),
            e.volume_gdv_known = coalesce($volume_gdv_known, e.volume_gdv_known),
            e.elevation_m = coalesce($elevation_m, e.elevation_m),
            e.air_quality_aqi = coalesce($air_quality_aqi, e.air_quality_aqi),
            e.solar_yearly_kwh = coalesce($solar_yearly_kwh, e.solar_yearly_kwh),
            e.validated_address = coalesce($validated_address, e.validated_address),
            e.estimated_gdv = coalesce($estimated_gdv, e.estimated_gdv),
            e.valuation_citation = coalesce($valuation_citation, e.valuation_citation),
            e.website = coalesce($website, e.website),
            e.phone = coalesce($phone, e.phone),
            e.evidence_url = coalesce($evidence_url, e.evidence_url),
            e.land_relevance_score = coalesce($land_relevance_score, e.land_relevance_score),
            e.confidence_score = coalesce($confidence_score, e.confidence_score),
            e.assessment_summary = coalesce($assessment_summary, e.assessment_summary),
            e.rating = coalesce($rating, e.rating),
            e.reviews_count = coalesce($reviews_count, e.reviews_count),
            e.area_sqm = coalesce($area_sqm, e.area_sqm),
            e.price_per_sqm = coalesce($price_per_sqm, e.price_per_sqm),
            e.total_asking_price = coalesce($total_asking_price, e.total_asking_price),
            e.currency = coalesce($currency, e.currency),
            e.current_zoning_type = coalesce($current_zoning_type, e.current_zoning_type),
            e.terrain_slope_pct = coalesce($terrain_slope_pct, e.terrain_slope_pct),
            e.flood_risk_rating = coalesce($flood_risk_rating, e.flood_risk_rating),
            e.distance_to_motorway_m = coalesce($distance_to_motorway_m, e.distance_to_motorway_m),
            e.distance_to_port_m = coalesce($distance_to_port_m, e.distance_to_port_m),
            e.owner_name = coalesce($owner_name, e.owner_name),
            e.rezoning_probability = coalesce($rezoning_probability, e.rezoning_probability),
            e.investment_score = coalesce($investment_score, e.investment_score),
            e.gdv = coalesce($gdv, e.gdv),
            e.viability = coalesce($viability, e.viability),
            e.geocode_source = coalesce($geocode_source, e.geocode_source),
            e.nonlinear_viability = coalesce($nonlinear_viability, e.nonlinear_viability),
            e.modular_suitability_score = coalesce($modular_suitability_score, e.modular_suitability_score),
            e.investment_thesis = coalesce($investment_thesis, e.investment_thesis),
            e.cadastral_reference = coalesce($cadastral_reference, e.cadastral_reference),
            e.parcel_boundary_geojson = coalesce($parcel_boundary_geojson, e.parcel_boundary_geojson),
            e.registered_area_sqm = coalesce($registered_area_sqm, e.registered_area_sqm),
            e.land_use_official = coalesce($land_use_official, e.land_use_official),
            e.tenure_type = coalesce($tenure_type, e.tenure_type),
            e.legal_status = coalesce($legal_status, e.legal_status),
            e.permitted_far = coalesce($permitted_far, e.permitted_far),
            e.cadastre_source_authority = coalesce($cadastre_source_authority, e.cadastre_source_authority),
            e.encumbrances = coalesce($encumbrances, e.encumbrances),
            e.name_prefix = $name_prefix
        WITH e,
             reduce(acc = [], x IN (coalesce(e.aliases, []) + $aliases)
                    | CASE WHEN x IN acc THEN acc ELSE acc + x END) AS merged_aliases,
             reduce(acc = [], x IN (coalesce(e.source_ids, []) + $source_ids)
                    | CASE WHEN x IN acc THEN acc ELSE acc + x END) AS merged_sources
        SET e.aliases = merged_aliases[0..32],
            e.source_ids = merged_sources[0..32],
            e.location = CASE
                WHEN e.latitude IS NOT NULL AND e.longitude IS NOT NULL
                THEN point({latitude: e.latitude, longitude: e.longitude})
                ELSE e.location END
        RETURN e {.*} AS e
        """
        rows = self._run(cypher, self._entity_to_params(entity, run_ref), write=True)
        if rows:
            merged = self._node_to_entity(rows[0].get("e"))
            if merged is not None:
                return merged
        return entity

    def upsert_edge(self, edge: KGEdge, *, run_ref: str) -> KGEdge:
        """MERGE the directed relationship between two entities.

        `predicate` is validated against `GRAPHRAG_PREDICATES` before being
        interpolated as the relationship type (Cypher cannot parameterize a
        relationship type). The set is a fixed `[A-Z_]+` allowlist, so the
        interpolation is injection-safe."""
        if not self.is_ready():
            return edge
        predicate = edge.predicate.strip().upper()
        if predicate not in GRAPHRAG_PREDICATES:
            logger.warning("Neo4jKGStore: dropping edge with bad predicate %r", edge.predicate)
            return edge
        run_refs = list(
            dict.fromkeys((edge.evidence_run_refs or []) + ([run_ref] if run_ref else []))
        )
        n_new = max(1, len(run_refs))
        cypher = f"""
        MERGE (s:Entity {{entity_id: $subject_id}})
        MERGE (o:Entity {{entity_id: $object_id}})
        MERGE (s)-[r:`{predicate}`]->(o)
        ON CREATE SET r.edge_id = $edge_id,
                      r.confidence = $confidence,
                      r.evidence_run_refs = $run_refs,
                      r.last_observed_at = datetime()
        ON MATCH SET
            r.confidence = round(
                ((r.confidence * (CASE WHEN size(coalesce(r.evidence_run_refs, [])) > 0
                                       THEN size(r.evidence_run_refs) ELSE 1 END))
                 + ($confidence * $n_new))
                / ((CASE WHEN size(coalesce(r.evidence_run_refs, [])) > 0
                         THEN size(r.evidence_run_refs) ELSE 1 END) + $n_new), 4),
            r.evidence_run_refs = reduce(acc = coalesce(r.evidence_run_refs, []),
                x IN $run_refs | CASE WHEN x IN acc THEN acc ELSE acc + x END),
            r.last_observed_at = datetime()
        RETURN r.edge_id AS edge_id, $subject_id AS subject_id, type(r) AS predicate,
               $object_id AS object_id, r.confidence AS confidence,
               coalesce(r.evidence_run_refs, []) AS evidence_run_refs
        """
        params = {
            "subject_id": edge.subject_id,
            "object_id": edge.object_id,
            "edge_id": edge.edge_id,
            "confidence": edge.confidence,
            "run_refs": run_refs,
            "n_new": n_new,
        }
        rows = self._run(cypher, params, write=True)
        if rows:
            merged = self._row_to_edge(rows[0])
            if merged is not None:
                return merged
        return edge.model_copy(
            update={"evidence_run_refs": run_refs, "last_observed_at": datetime.now(UTC)}
        )

    def get_entity(self, entity_id: str) -> KGEntity | None:
        rows = self._run(
            "MATCH (e:Entity {entity_id: $id}) RETURN e {.*} AS e LIMIT 1",
            {"id": entity_id},
        )
        return self._node_to_entity(rows[0].get("e")) if rows else None

    def get_edges_for_entity(self, entity_id: str) -> list[KGEdge]:
        rows = self._run(
            """
            MATCH (e:Entity {entity_id: $id})-[r]-(:Entity)
            RETURN r.edge_id AS edge_id, startNode(r).entity_id AS subject_id,
                   type(r) AS predicate, endNode(r).entity_id AS object_id,
                   r.confidence AS confidence,
                   coalesce(r.evidence_run_refs, []) AS evidence_run_refs,
                   r.last_observed_at AS last_observed_at
            """,
            {"id": entity_id},
        )
        seen: set[str] = set()
        edges: list[KGEdge] = []
        for row in rows:
            edge = self._row_to_edge(row)
            if edge is not None and edge.edge_id not in seen:
                seen.add(edge.edge_id)
                edges.append(edge)
        return edges

    def get_hints_for_geography(
        self, *, country_iso2: str | None, asset_class: str | None = None
    ) -> list[KGHint]:
        country = (country_iso2 or "").strip().upper() or None
        category = (asset_class or "").strip().lower() or None
        rows = self._run(
            """
            MATCH (e:Entity)
            WHERE ($country IS NULL OR e.country_iso2 = $country)
              AND ($category IS NULL OR e.asset_class = $category)
            MATCH (e)-[r]-(:Entity)
            WITH e, collect(r) AS rels
            WITH e,
                 reduce(acc = [], x IN rels
                        | CASE WHEN type(x) IN acc THEN acc ELSE acc + type(x) END) AS predicates,
                 reduce(acc = [], rf IN reduce(a = [], x IN rels | a + coalesce(x.evidence_run_refs, []))
                        | CASE WHEN rf IN acc THEN acc ELSE acc + rf END) AS distinct_refs
            RETURN e.entity_id AS entity_id, e.canonical_name AS canonical_name,
                   e.entity_type AS entity_type, e.country_iso2 AS country_iso2,
                   e.asset_class AS asset_class,
                   predicates AS related_predicates, size(distinct_refs) AS related_run_count
            ORDER BY related_run_count DESC
            """,
            {"country": country, "category": category},
        )
        hints: list[KGHint] = []
        for row in rows:
            try:
                hints.append(
                    KGHint(
                        entity_id=str(row["entity_id"]),
                        canonical_name=str(row["canonical_name"]),
                        entity_type=str(row["entity_type"] or "company"),
                        country_iso2=row.get("country_iso2"),
                        asset_class=row.get("asset_class"),
                        related_predicates=sorted(row.get("related_predicates") or []),
                        related_run_count=int(row.get("related_run_count") or 0),
                    )
                )
            except Exception as exc:  # noqa: BLE001
                logger.warning("Neo4jKGStore: skipping invalid hint row %r: %s", row, exc)
        hints.sort(key=lambda h: h.related_run_count, reverse=True)
        return hints

    def iter_entities_for_blocking(
        self, *, country: str | None, prefix: str, entity_type: str = "company"
    ) -> list[KGEntity]:
        if not prefix:
            return []
        country_upper = (country or "").strip().upper() or None
        rows = self._run(
            """
            MATCH (e:Entity {name_prefix: $prefix})
            WHERE ($entity_type IS NULL OR e.entity_type = $entity_type)
              AND ($country IS NULL OR toUpper(e.country_iso2) = $country)
            RETURN e {.*} AS e
            """,
            {"prefix": prefix, "entity_type": entity_type or None, "country": country_upper},
        )
        out: list[KGEntity] = []
        for row in rows:
            entity = self._node_to_entity(row.get("e"))
            if entity is not None:
                out.append(entity)
        return out

    def entity_count(self) -> int:
        rows = self._run("MATCH (e:Entity) RETURN count(e) AS n")
        return int(rows[0]["n"]) if rows else 0

    def edge_count(self) -> int:
        rows = self._run("MATCH (:Entity)-[r]->(:Entity) RETURN count(r) AS n")
        return int(rows[0]["n"]) if rows else 0

    def all_entities(self) -> list[KGEntity]:
        """Snapshot of every entity (for the Flow-1 candidate map / exports)."""
        rows = self._run("MATCH (e:Entity) RETURN e {.*} AS e")
        out: list[KGEntity] = []
        for row in rows:
            entity = self._node_to_entity(row.get("e"))
            if entity is not None:
                out.append(entity)
        return out

    def all_edges(self) -> list[KGEdge]:
        """Snapshot of every edge (for the Flow-1 Graph tab / exports)."""
        rows = self._run(
            """
            MATCH (s:Entity)-[r]->(o:Entity)
            RETURN r.edge_id AS edge_id, s.entity_id AS subject_id,
                   type(r) AS predicate, o.entity_id AS object_id,
                   r.confidence AS confidence,
                   coalesce(r.evidence_run_refs, []) AS evidence_run_refs,
                   r.last_observed_at AS last_observed_at
            """
        )
        seen: set[str] = set()
        out: list[KGEdge] = []
        for row in rows:
            edge = self._row_to_edge(row)
            if edge is not None and edge.edge_id not in seen:
                seen.add(edge.edge_id)
                out.append(edge)
        return out

    def store_index_hash(self) -> str:
        """Fingerprint identical in shape to `KGStore.store_index_hash` so the
        hash is comparable across backends after a migration."""
        ent_rows = self._run("MATCH (e:Entity) RETURN e.entity_id AS id")
        edge_rows = self._run("MATCH ()-[r]->() RETURN r.edge_id AS id")
        payload = {
            "entities": sorted(str(r["id"]) for r in ent_rows if r.get("id")),
            "edges": sorted(str(r["id"]) for r in edge_rows if r.get("id")),
        }
        blob = json.dumps(payload, sort_keys=True).encode("utf-8")
        return "sha256:" + hashlib.sha256(blob).hexdigest()
