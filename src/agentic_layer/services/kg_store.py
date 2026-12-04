"""KGStore — Phase 7 (G-12) persistent supply-chain Knowledge Graph adapter.

Phase-7 implementation backs the KG with a single JSON file on disk. This
satisfies the Phase-7 acceptance criteria without requiring Postgres + pgvector
to be running locally — the file is at `cache/kg_store/v1.json`. The
typed Protocol (`KGStoreInterface`) is what Phase-N+ pgvector adapters plug
into; the same `kg_links` per candidate flow downstream regardless of backend.

Reference: docs-vault:docs/08-knowledge/wtb/improvement-plan/2026-05-09_sitescout-improvement-plan.md §8 G-11 / G-12,
docs-vault:docs/08-knowledge/wtb/improvement-plan/2026-05-09_sitescout-implementation-phases.md §10.
"""
from __future__ import annotations

import json
import logging
import threading
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Protocol

from src.agentic_layer.schemas.knowledge_graph import (
    KGEdge,
    KGEdgeRef,
    KGEntity,
    KGHint,
    derive_edge_id,
    derive_entity_id,
    normalize_canonical_name,
)
from src.agentic_layer.schemas.provenance import GRAPHRAG_PREDICATES
from src.config.settings import config

logger = logging.getLogger(__name__)

KG_STORE_SCHEMA_VERSION = "1.0.0"


# Run-20260511 regression: the dossier LLM emits free-text predicates
# (`competes_with`, `supplies_to`, `operates_in`, …) but the KGEdge
# schema only accepts the four documented predicates. This table maps
# the common LLM variants to canonical predicates. Mappings outside
# the table return `None` and the triplet is silently dropped instead
# of crashing the whole upsert loop.
_KG_PREDICATE_ALIASES: dict[str, str] = {
    # Already-canonical (case-tolerant) — Platform LandIntel land relations.
    "owns": "OWNS",
    "listed_by": "LISTED_BY",
    "anchored_by": "ANCHORED_BY",
    "near": "NEAR",
    "within": "WITHIN",
    "adjacent_to": "ADJACENT_TO",
    "rezoning_candidate_of": "REZONING_CANDIDATE_OF",
    # Ownership variants (company -> parcel).
    "owned_by": "OWNS",
    "developer_of": "OWNS",
    "landlord_of": "OWNS",
    "holds_title_to": "OWNS",
    # Listing / agency variants (parcel -> company/agency).
    "marketed_by": "LISTED_BY",
    "brokered_by": "LISTED_BY",
    "for_sale_by": "LISTED_BY",
    "agency_for": "LISTED_BY",
    # Catalyst-anchor variants (parcel -> catalyst).
    "anchored_to": "ANCHORED_BY",
    "served_by": "ANCHORED_BY",
    "anchors": "ANCHORED_BY",
    # Proximity variants (parcel <-> parcel | catalyst).
    "close_to": "NEAR",
    "nearby": "NEAR",
    "in_proximity_to": "NEAR",
    "neighbor_of": "NEAR",
    # Containment variants (parcel -> zoning_district | region).
    "located_in": "WITHIN",
    "inside": "WITHIN",
    "part_of": "WITHIN",
    "in_region": "WITHIN",
    # Adjacency variants (parcel <-> parcel).
    "abuts": "ADJACENT_TO",
    "borders": "ADJACENT_TO",
    "contiguous_with": "ADJACENT_TO",
    # Rezoning-candidate variants (parcel -> zoning_district).
    "candidate_for_rezoning_to": "REZONING_CANDIDATE_OF",
    "upzoning_candidate_of": "REZONING_CANDIDATE_OF",
    "rezone_target": "REZONING_CANDIDATE_OF",
}


def _normalize_kg_predicate(value: str) -> str | None:
    """Coerce a free-text LLM predicate to one of the canonical predicates.
    Returns `None` for unmappable predicates so the upserter can skip the
    triplet without crashing the loop."""
    if not value:
        return None
    cleaned = value.strip().lower().replace("-", "_").replace(" ", "_")
    # Direct hit.
    if cleaned in _KG_PREDICATE_ALIASES:
        return _KG_PREDICATE_ALIASES[cleaned]
    # Already canonical?
    upper = value.strip().upper()
    if upper in GRAPHRAG_PREDICATES:
        return upper
    return None


# ---------------------------------------------------------------------------
# Protocol (Phase-N+ pgvector adapter conforms to this)
# ---------------------------------------------------------------------------


class KGStoreInterface(Protocol):
    """The typed contract every KG backend must implement."""

    def upsert_entity(self, entity: KGEntity, *, run_ref: str) -> KGEntity: ...

    def upsert_edge(self, edge: KGEdge, *, run_ref: str) -> KGEdge: ...

    def get_entity(self, entity_id: str) -> KGEntity | None: ...

    def get_edges_for_entity(self, entity_id: str) -> list[KGEdge]: ...

    def get_hints_for_geography(
        self, *, country_iso2: str | None, asset_class: str | None = None
    ) -> list[KGHint]: ...

    def iter_entities_for_blocking(
        self,
        *,
        country: str | None,
        prefix: str,
        entity_type: str = "company",
    ) -> list[KGEntity]:
        """Roadmap 4.2 — return entities matching the resolver's blocking keys.

        The JSON store does a linear scan over its in-memory dict; the
        Postgres adapter uses an indexed SQL query. Both honour the
        documented blocking semantics: same country AND same first-two-token
        normalised-name prefix AND same entity_type.
        """
        ...

    def entity_count(self) -> int: ...

    def all_entities(self) -> list[KGEntity]:
        """Snapshot of every entity (Flow-1 candidate map / exports). Every
        backend implements this; the JSON store walks its in-memory dict, the
        Postgres + Neo4j adapters stream the rows from the database."""
        ...

    def edge_count(self) -> int: ...

    def all_edges(self) -> list[KGEdge]:
        """Snapshot of every edge (Flow-1 Graph tab / exports). Mirrors
        `all_entities()`; the JSON store walks its in-memory dict, the
        Postgres + Neo4j adapters stream the rows from the database."""
        ...

    def store_index_hash(self) -> str: ...


# ---------------------------------------------------------------------------
# JSON-on-disk implementation
# ---------------------------------------------------------------------------


class KGStore:
    """JSON-on-disk persistent KG with cross-run accumulation.

    Singleton-style: one instance owns the file. `cache/kg_store/v1.json`
    layout:

      {
        "schema_version": "1.0.0",
        "entities": { "<entity_id>": {…KGEntity…}, … },
        "edges":    [ {…KGEdge…}, … ]
      }

    Atomic write via tmp-file + replace. Defensive load: a corrupt JSON
    starts the store empty rather than crashing the agent.
    """

    DEFAULT_FILENAME = "v1.json"

    # P4 — geo bucket cell size (0.5° ≈ 55 km at the equator). Tunable via
    # `_GEO_CELL_DEG` if a future deployment needs a different granularity.
    _GEO_CELL_DEG: float = 0.5

    def __init__(self, *, store_path: Path | None = None) -> None:
        self._lock = threading.RLock()
        self._store_path = store_path or (
            config.Paths.CACHE_DIR / "kg_store" / self.DEFAULT_FILENAME
        )
        self._entities: dict[str, KGEntity] = {}
        self._edges: dict[str, KGEdge] = {}
        # P4 — lazily-built secondary indexes.
        #   _geo_index:        (lat_cell, lon_cell) → {entity_id, …}
        #   _edges_by_entity:  entity_id → [edge_id, …]
        # Both are dropped (set to None) whenever the underlying entity /
        # edge dicts change. The next read rebuilds them in a single pass.
        self._geo_index: dict[tuple[int, int], set[str]] | None = None
        self._edges_by_entity: dict[str, list[str]] | None = None
        self._load()

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------

    def _load(self) -> None:
        if not self._store_path.exists():
            return
        try:
            blob = json.loads(self._store_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            logger.warning("KGStore: failed to load %s (%s); starting empty.", self._store_path, exc)
            return
        for entity_payload in (blob.get("entities") or {}).values():
            try:
                entity = KGEntity.model_validate(entity_payload)
            except Exception as exc:
                logger.warning("KGStore: skipping invalid entity %r: %s", entity_payload, exc)
                continue
            self._entities[entity.entity_id] = entity
        for edge_payload in blob.get("edges") or []:
            try:
                edge = KGEdge.model_validate(edge_payload)
            except Exception as exc:
                logger.warning("KGStore: skipping invalid edge %r: %s", edge_payload, exc)
                continue
            self._edges[edge.edge_id] = edge

    def _flush(self) -> None:
        self._store_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "schema_version": KG_STORE_SCHEMA_VERSION,
            "entities": {eid: e.to_serializable() for eid, e in self._entities.items()},
            "edges": [e.to_serializable() for e in self._edges.values()],
        }
        tmp = self._store_path.with_suffix(self._store_path.suffix + ".tmp")
        try:
            tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
            tmp.replace(self._store_path)
        except OSError as exc:
            logger.warning("KGStore: flush failed (%s); changes are in-memory only.", exc)

    # ------------------------------------------------------------------
    # Public API (matches KGStoreInterface)
    # ------------------------------------------------------------------

    def upsert_entity(self, entity: KGEntity, *, run_ref: str, flush: bool = True) -> KGEntity:
        """Insert-or-merge one entity by ``entity_id``.

        ``flush`` (default ``True``) keeps every existing caller unchanged — each
        call still persists immediately. The change-set engine passes
        ``flush=False`` to batch N ops in memory and flush ONCE at commit; the
        merge + index invalidation still run, only the disk write is deferred.
        """
        with self._lock:
            existing = self._entities.get(entity.entity_id)
            now = run_ref or "unknown"
            if existing is None:
                merged = entity.model_copy(
                    update={
                        "first_seen_run_ref": entity.first_seen_run_ref or now,
                        "last_seen_run_ref": now,
                    }
                )
            else:
                # Merge: keep existing first_seen, refresh last_seen, union aliases.
                aliases = list(dict.fromkeys((existing.aliases or []) + (entity.aliases or [])))
                # Phase 17.13-B — prefer the NEW observation's metadata when
                # present (newer runs typically have higher-quality location
                # identity); fall back to the existing value otherwise.
                source_ids = list(dict.fromkeys((existing.source_ids or []) + (entity.source_ids or [])))
                merged = existing.model_copy(
                    update={
                        "canonical_name": entity.canonical_name or existing.canonical_name,
                        "country_iso2": entity.country_iso2 or existing.country_iso2,
                        "asset_class": (
                            entity.asset_class or existing.asset_class
                        ),
                        "last_seen_run_ref": now,
                        "aliases": aliases,
                        "industry_code": entity.industry_code or existing.industry_code,
                        "industry_label": entity.industry_label or existing.industry_label,
                        "latitude": entity.latitude if entity.latitude is not None else existing.latitude,
                        "longitude": entity.longitude if entity.longitude is not None else existing.longitude,
                        "address_line": entity.address_line or existing.address_line,
                        "locality": entity.locality or existing.locality,
                        "region": entity.region or existing.region,
                        "volume_gdv_known": (
                            entity.volume_gdv_known
                            if entity.volume_gdv_known is not None
                            else existing.volume_gdv_known
                        ),
                        "source_ids": source_ids[:32],  # cap at 32 to keep the row small
                    }
                )
            self._entities[merged.entity_id] = merged
            self._invalidate_indexes()
            if flush:
                self._flush()
            return merged

    def upsert_edge(self, edge: KGEdge, *, run_ref: str) -> KGEdge:
        with self._lock:
            existing = self._edges.get(edge.edge_id)
            run_refs = list(dict.fromkeys((edge.evidence_run_refs or []) + ([run_ref] if run_ref else [])))
            if existing is None:
                merged = edge.model_copy(
                    update={
                        "evidence_run_refs": run_refs,
                        "last_observed_at": datetime.now(UTC),
                    }
                )
            else:
                merged_run_refs = list(
                    dict.fromkeys((existing.evidence_run_refs or []) + run_refs)
                )
                # Confidence is updated as a running mean of observations.
                n_existing = max(1, len(existing.evidence_run_refs or []))
                n_new = max(1, len(run_refs))
                avg_confidence = (
                    existing.confidence * n_existing + edge.confidence * n_new
                ) / (n_existing + n_new)
                merged = existing.model_copy(
                    update={
                        "evidence_run_refs": merged_run_refs,
                        "confidence": round(min(1.0, max(0.0, avg_confidence)), 4),
                        "last_observed_at": datetime.now(UTC),
                    }
                )
            self._edges[merged.edge_id] = merged
            self._invalidate_indexes()
            self._flush()
            return merged

    # ------------------------------------------------------------------
    # P4 — secondary indexes (geo bucket + edges-by-entity)
    # ------------------------------------------------------------------

    def _invalidate_indexes(self) -> None:
        self._geo_index = None
        self._edges_by_entity = None

    def _ensure_indexes(self) -> None:
        """Build the geo bucket and edges-by-entity maps in one pass.

        Caller must hold ``self._lock``. Idempotent — if both indexes are
        already populated this is a no-op. Reset by every successful
        ``upsert_entity`` / ``upsert_edge``.
        """
        if self._geo_index is not None and self._edges_by_entity is not None:
            return
        geo: dict[tuple[int, int], set[str]] = {}
        for entity in self._entities.values():
            cell = self._geo_cell(entity.latitude, entity.longitude)
            if cell is not None:
                geo.setdefault(cell, set()).add(entity.entity_id)
        ebe: dict[str, list[str]] = {}
        for edge in self._edges.values():
            ebe.setdefault(edge.subject_id, []).append(edge.edge_id)
            if edge.object_id != edge.subject_id:
                ebe.setdefault(edge.object_id, []).append(edge.edge_id)
        self._geo_index = geo
        self._edges_by_entity = ebe

    @classmethod
    def _geo_cell(cls, lat: float | None, lon: float | None) -> tuple[int, int] | None:
        if lat is None or lon is None:
            return None
        try:
            return (int(float(lat) / cls._GEO_CELL_DEG),
                    int(float(lon) / cls._GEO_CELL_DEG))
        except (TypeError, ValueError):
            return None

    def _edges_for_entity_id(self, entity_id: str) -> list[KGEdge]:
        """Return the list of `KGEdge` instances touching this entity.

        Uses the precomputed `_edges_by_entity` mapping when available so
        a country-wide hint sweep is O(n_entities × deg) instead of
        O(n_entities × n_edges).
        """
        if self._edges_by_entity is None:
            self._ensure_indexes()
        edge_ids = self._edges_by_entity.get(entity_id, []) if self._edges_by_entity else []
        return [self._edges[eid] for eid in edge_ids if eid in self._edges]

    def iter_entities_near(
        self,
        *,
        latitude: float,
        longitude: float,
        radius_km: float,
    ) -> list[KGEntity]:
        """Return every entity inside the bounding box for `radius_km`.

        Uses the geo bucket index so the candidate set is O(k) where k is
        the number of entities in the touched 0.5° cells, not the global
        entity count. The caller still applies a precise distance filter
        if it needs sub-cell accuracy — this method's contract is
        "candidate prefilter", not "exact radius".
        """
        with self._lock:
            self._ensure_indexes()
            center = self._geo_cell(latitude, longitude)
            if center is None or self._geo_index is None:
                return []
            # 1° latitude ≈ 111 km; with cell size 0.5° each cell ≈ 55.5 km.
            cell_radius = max(1, int(radius_km / (self._GEO_CELL_DEG * 111.0)) + 1)
            lat_cell, lon_cell = center
            hits: list[KGEntity] = []
            for dlat in range(-cell_radius, cell_radius + 1):
                for dlon in range(-cell_radius, cell_radius + 1):
                    ids = self._geo_index.get((lat_cell + dlat, lon_cell + dlon))
                    if not ids:
                        continue
                    for entity_id in ids:
                        entity = self._entities.get(entity_id)
                        if entity is not None:
                            hits.append(entity)
            return hits

    def get_entity(self, entity_id: str) -> KGEntity | None:
        with self._lock:
            return self._entities.get(entity_id)

    def get_edges_for_entity(self, entity_id: str) -> list[KGEdge]:
        with self._lock:
            # P4 — use the edges-by-entity index when available. The
            # legacy O(n_edges) fallback survives only when indexes are
            # invalidated and not yet rebuilt (e.g. mid-upsert), which
            # `_edges_for_entity_id` handles automatically.
            return self._edges_for_entity_id(entity_id)

    def get_edge_refs_for_entity(self, entity_id: str) -> list[KGEdgeRef]:
        """Convenience for the agent — returns `KGEdgeRef` objects ready to
        attach under each candidate's `kg_links` field."""
        refs: list[KGEdgeRef] = []
        for edge in self.get_edges_for_entity(entity_id):
            other_id = edge.object_id if edge.subject_id == entity_id else edge.subject_id
            other_entity = self.get_entity(other_id)
            other_name = other_entity.canonical_name if other_entity else other_id
            refs.append(
                KGEdgeRef(
                    edge_id=edge.edge_id,
                    subject_id=edge.subject_id,
                    predicate=edge.predicate,
                    object_id=edge.object_id,
                    object_canonical_name=other_name,
                    confidence=edge.confidence,
                    evidence_run_refs=list(edge.evidence_run_refs or []),
                    role="subject" if edge.subject_id == entity_id else "object",
                )
            )
        return refs

    def get_hints_for_geography(
        self, *, country_iso2: str | None, asset_class: str | None = None
    ) -> list[KGHint]:
        """Cross-run hints for `discovery_plan.kg_hints`.

        Filters entities by `country_iso2` (and optionally
        `asset_class`). For each matching entity the hint records
        which predicates touch it and how many runs have observed it.
        """
        country = (country_iso2 or "").strip().upper() or None
        category = (asset_class or "").strip().lower() or None
        hints: list[KGHint] = []
        with self._lock:
            # P4 — pre-warm `_edges_by_entity` so the per-entity edge lookup
            # is O(deg) instead of O(n_edges) per matched entity.
            self._ensure_indexes()
            for entity in self._entities.values():
                if country and entity.country_iso2 != country:
                    continue
                if category and entity.asset_class != category:
                    continue
                edges = self._edges_for_entity_id(entity.entity_id)
                if not edges:
                    continue
                predicates = sorted({e.predicate for e in edges})
                run_refs: set[str] = set()
                for edge in edges:
                    for run_ref in edge.evidence_run_refs or []:
                        run_refs.add(run_ref)
                hints.append(
                    KGHint(
                        entity_id=entity.entity_id,
                        canonical_name=entity.canonical_name,
                        entity_type=entity.entity_type,
                        country_iso2=entity.country_iso2,
                        asset_class=entity.asset_class,
                        related_predicates=predicates,
                        related_run_count=len(run_refs),
                    )
                )
        # Sort by related_run_count desc → most-observed competitors first.
        hints.sort(key=lambda h: h.related_run_count, reverse=True)
        return hints

    def get_hints_for_geography_near(
        self,
        *,
        latitude: float,
        longitude: float,
        radius_km: float,
        asset_class: str | None = None,
    ) -> list[KGHint]:
        """P4 — proximity-aware variant of ``get_hints_for_geography``.

        Uses the geo bucket index so the candidate set is bounded by the
        number of entities in the touched 0.5° cells. Falls back to an
        empty list when no entity carries lat/lon (cell index empty).
        """
        category = (asset_class or "").strip().lower() or None
        hints: list[KGHint] = []
        with self._lock:
            self._ensure_indexes()
            for entity in self.iter_entities_near(
                latitude=latitude, longitude=longitude, radius_km=radius_km
            ):
                if category and entity.asset_class != category:
                    continue
                edges = self._edges_for_entity_id(entity.entity_id)
                if not edges:
                    continue
                predicates = sorted({e.predicate for e in edges})
                run_refs: set[str] = set()
                for edge in edges:
                    for run_ref in edge.evidence_run_refs or []:
                        run_refs.add(run_ref)
                hints.append(
                    KGHint(
                        entity_id=entity.entity_id,
                        canonical_name=entity.canonical_name,
                        entity_type=entity.entity_type,
                        country_iso2=entity.country_iso2,
                        asset_class=entity.asset_class,
                        related_predicates=predicates,
                        related_run_count=len(run_refs),
                    )
                )
        hints.sort(key=lambda h: h.related_run_count, reverse=True)
        return hints

    def iter_entities_for_blocking(
        self,
        *,
        country: str | None,
        prefix: str,
        entity_type: str = "company",
    ) -> list[KGEntity]:
        """Roadmap 4.2 — backend-agnostic blocking helper for the resolver.

        Walks the in-memory dict and returns entities sharing the same
        country, normalized-name prefix and entity_type. The Postgres
        adapter implements the same contract over SQL.
        """
        from src.agentic_layer.services.entity_resolver import _normalized_name_prefix

        country_upper = (country or "").strip().upper() or None
        out: list[KGEntity] = []
        with self._lock:
            for entity in self._entities.values():
                if entity_type and entity.entity_type != entity_type:
                    continue
                if country_upper and (entity.country_iso2 or "").upper() != country_upper:
                    continue
                entity_prefix = _normalized_name_prefix(
                    normalize_canonical_name(entity.canonical_name), n_tokens=2
                )
                if not prefix or not entity_prefix:
                    continue
                if entity_prefix == prefix:
                    out.append(entity)
        return out

    def entity_count(self) -> int:
        with self._lock:
            return len(self._entities)

    def all_entities(self) -> list[KGEntity]:
        """Snapshot of every entity (for the Flow-1 candidate map / exports)."""
        with self._lock:
            return list(self._entities.values())

    def edge_count(self) -> int:
        with self._lock:
            return len(self._edges)

    def all_edges(self) -> list[KGEdge]:
        """Snapshot of every edge (for the Flow-1 Graph tab / exports)."""
        with self._lock:
            return list(self._edges.values())

    def store_index_hash(self) -> str:
        """Fingerprint of the current KG state — Phase-13 (G-24) consumer
        enforcement can cache against this."""
        import hashlib

        with self._lock:
            payload = {
                "entities": sorted(self._entities.keys()),
                "edges": sorted(self._edges.keys()),
            }
            blob = json.dumps(payload, sort_keys=True).encode("utf-8")
            return "sha256:" + hashlib.sha256(blob).hexdigest()


# ---------------------------------------------------------------------------
# Module-level singleton accessor (mirrors CorporateKnowledgeBase pattern)
# ---------------------------------------------------------------------------

_DEFAULT_STORE: KGStoreInterface | None = None
_SINGLETON_LOCK = threading.Lock()

KG_STORE_BACKENDS: set[str] = {"json", "postgres", "neo4j"}
DEFAULT_KG_BACKEND = "json"


def resolve_kg_backend() -> str:
    """Read `REOS_KG_STORE` env var (default `json`).
    Auto-upgrades to neo4j when credentials are present and json is selected."""
    import os

    raw = os.getenv("REOS_KG_STORE", DEFAULT_KG_BACKEND).strip().lower()
    backend = raw if raw in KG_STORE_BACKENDS else DEFAULT_KG_BACKEND
    # Auto-detect Neo4j: if json is selected but Neo4j credentials exist, use Neo4j.
    if backend == "json" and _neo4j_configured():
        logger.info("KG store: Neo4j credentials detected — auto-upgrading from json to neo4j.")
        return "neo4j"
    return backend


def _postgres_dsn_configured() -> bool:
    """Return True iff any of the supported DSN env vars is populated.

    `REOS_KG_STORE=postgres` is set permanently in `.env`, but the DSN is
    intentionally absent in offline / dev environments. Probing
    PostgresKGStore in that case is guaranteed to fail and only adds
    two WARNING lines to the startup logs. Check the env up-front so the
    fallback to JSON is silent and instant.
    """
    import os as _os

    for var in ("REOS_POSTGRES_DSN", "REOS_PGVECTOR_DSN", "DATABASE_URL"):
        if (_os.getenv(var) or "").strip():
            return True
    return False


def _build_postgres_kg_store() -> KGStoreInterface | None:
    """Try to construct a `PostgresKGStore`. Returns None on any failure so
    the caller falls back to the JSON store — keeping the offline default
    path always green."""
    if not _postgres_dsn_configured():
        logger.info(
            "KG store: JSON (REOS_KG_STORE=postgres but no DSN configured — "
            "set REOS_POSTGRES_DSN / REOS_PGVECTOR_DSN / DATABASE_URL to enable).",
        )
        return None
    try:
        from src.agentic_layer.services.kg_store_postgres import PostgresKGStore

        store = PostgresKGStore()
        if not store.is_ready():
            logger.warning(
                "REOS_KG_STORE=postgres but PostgresKGStore is_ready=False. "
                "Falling back to JSON KGStore.",
            )
            return None
        logger.info("PostgresKGStore selected and ready (multi-tenant cross-run KG active).")
        return store
    except Exception as exc:  # noqa: BLE001 — defensive
        logger.warning("PostgresKGStore construction failed: %s. Falling back to JSON KGStore.", exc)
        return None


def _neo4j_configured() -> bool:
    """Return True iff a Neo4j URI + credentials are populated.

    `REOS_KG_STORE=neo4j` can be set permanently in `.env`, but the AuraDB
    credentials are intentionally absent offline. Probing the driver in that
    case is guaranteed to fail and only adds noise to the startup logs. Check
    the env up-front so the fallback to JSON is silent and instant."""
    import os as _os

    uri = (_os.getenv("NEO4J_URI") or "").strip()
    user = (_os.getenv("NEO4J_USERNAME") or _os.getenv("NEO4J_USER") or "").strip()
    password = (_os.getenv("NEO4J_PASSWORD") or "").strip()
    return bool(uri and user and password)


def _build_neo4j_kg_store() -> KGStoreInterface | None:
    """Try to construct a `Neo4jKGStore`. Returns None on any failure so the
    caller falls back to the JSON store — keeping the offline default green
    (mirrors `_build_postgres_kg_store`)."""
    if not _neo4j_configured():
        logger.info(
            "KG store: JSON (REOS_KG_STORE=neo4j but no credentials configured — "
            "set NEO4J_URI / NEO4J_USERNAME / NEO4J_PASSWORD to enable).",
        )
        return None
    try:
        from src.agentic_layer.services.kg_store_neo4j import Neo4jKGStore

        store = Neo4jKGStore()
        if not store.is_ready():
            logger.warning(
                "REOS_KG_STORE=neo4j but Neo4jKGStore is_ready=False. "
                "Falling back to JSON KGStore.",
            )
            return None
        logger.info("Neo4jKGStore selected and ready (native-graph cross-run KG active).")
        return store
    except Exception as exc:  # noqa: BLE001 — defensive
        logger.warning("Neo4jKGStore construction failed: %s. Falling back to JSON KGStore.", exc)
        return None


def get_default_kg_store() -> KGStoreInterface:
    """Return the process-wide default KG store.

    Backend selection: `REOS_KG_STORE` env var (default `json`). When
    `postgres` is requested but the DSN / extension is missing, the system
    falls back to the JSON store — keeping the offline default path green.

    Phase 17.13-A — on first creation, fire the reference-inventory seed
    pass to pre-warm 202 known CountryA reference land parcels. This
    gives Phase-15 EntityResolver a strong spatial+name index so
    subsequent runs merge incoming candidates onto existing entities
    instead of creating duplicates. The seed is idempotent — running
    on a non-empty KG only adds rows whose entity_id doesn't exist yet.
    """
    global _DEFAULT_STORE
    if _DEFAULT_STORE is None:
        with _SINGLETON_LOCK:
            if _DEFAULT_STORE is None:
                backend = resolve_kg_backend()
                store: KGStoreInterface | None = None
                if backend == "postgres":
                    store = _build_postgres_kg_store()
                elif backend == "neo4j":
                    store = _build_neo4j_kg_store()
                if store is None:
                    store = KGStore()
                _DEFAULT_STORE = store
                # Seed only on first creation per process. Wrapped in
                # try/except so a missing inventory file or a malformed
                # row never blocks normal KG operation.
                try:
                    from src.agentic_layer.services.kg_inventory_seed import (
                        seed_kg_from_inventory,
                    )
                    seed_counts = seed_kg_from_inventory(_DEFAULT_STORE)
                    if seed_counts.get("upserted", 0) > 0:
                        logger.info(
                            "KGStore singleton seeded with %d inventory entities.",
                            seed_counts["upserted"],
                        )
                except Exception as exc:  # noqa: BLE001 — never block KG use
                    logger.debug("KG inventory seed skipped (%s).", exc)
    return _DEFAULT_STORE


def reset_default_kg_store() -> None:
    """Test-only: drop the cached singleton so tests can re-init at fresh paths."""
    global _DEFAULT_STORE
    with _SINGLETON_LOCK:
        _DEFAULT_STORE = None


# ---------------------------------------------------------------------------
# KGUpserter — Phase-7 helper used by GraphRAGExtractor
# ---------------------------------------------------------------------------


class KGUpserter:
    """Convenience over the store: `upsert_triplets()` takes a list of
    GraphRAG triplet dicts (`{subject, predicate, object}`) and the
    candidate context, derives entity_ids, and upserts entities + edges.

    Phase 15 (G-22): the upserter accepts an optional `entity_resolver`
    which intercepts entity-id derivation. When `None`, behavior is
    identical to Phase 7 (deterministic floor only).
    """

    def __init__(
        self,
        *,
        store: KGStoreInterface | None = None,
        entity_resolver: Any | None = None,
    ) -> None:
        self._store = store or get_default_kg_store()
        # Avoid an import cycle (entity_resolver imports KGStoreInterface).
        self._entity_resolver = entity_resolver

    @property
    def entity_resolver(self) -> Any | None:
        return self._entity_resolver

    def set_entity_resolver(self, resolver: Any | None) -> None:
        """Allow the GraphRAGExtractor to inject a resolver after
        construction so it can pass the store reference through."""
        self._entity_resolver = resolver

    @property
    def store(self) -> KGStoreInterface:
        return self._store

    def upsert_triplets(
        self,
        triplets: list[dict[str, Any]],
        *,
        run_ref: str,
        country_iso2: str | None = None,
        candidates_by_canonical_name: dict[str, dict[str, Any]] | None = None,
        triplet_confidence: float = 0.6,
    ) -> dict[str, Any]:
        """Upsert every triplet. Returns a small telemetry summary used by
        the agent to populate `landintel_health.kg`."""
        cand_lookup = candidates_by_canonical_name or {}
        upserted_entities = 0
        upserted_edges = 0
        for raw in triplets:
            if not isinstance(raw, dict):
                continue
            subject_name = str(raw.get("subject") or "").strip()
            object_name = str(raw.get("object") or "").strip()
            predicate_raw = str(raw.get("predicate") or "").strip()
            if not subject_name or not object_name or not predicate_raw:
                continue
            # Run-20260511 regression fix: the dossier LLM emits
            # free-text predicates like `competes_with`, `supplies_to`,
            # `operates_in`. The KGEdge schema only accepts the four
            # documented predicates. Map common variants; skip the
            # triplet (instead of crashing the whole upsert loop) when
            # we can't safely map.
            predicate = _normalize_kg_predicate(predicate_raw)
            if predicate is None:
                logger.debug(
                    "KGUpserter: skipping triplet with unmappable predicate %r",
                    predicate_raw,
                )
                continue
            # Per-triplet defensive guard — one bad row must not poison
            # the rest of the loop.
            try:
                subject_entity = self._build_entity_for_name(
                    subject_name, country_iso2=country_iso2, cand_lookup=cand_lookup
                )
                object_entity = self._build_entity_for_name(
                    object_name, country_iso2=country_iso2, cand_lookup=cand_lookup
                )
                subject_entity = self._apply_resolver(subject_entity, run_ref=run_ref)
                object_entity = self._apply_resolver(object_entity, run_ref=run_ref)
                self._store.upsert_entity(subject_entity, run_ref=run_ref)
                self._store.upsert_entity(object_entity, run_ref=run_ref)
                edge = KGEdge(
                    edge_id=derive_edge_id(
                        subject_id=subject_entity.entity_id,
                        predicate=predicate,
                        object_id=object_entity.entity_id,
                    ),
                    subject_id=subject_entity.entity_id,
                    predicate=predicate,
                    object_id=object_entity.entity_id,
                    evidence_run_refs=[run_ref] if run_ref else [],
                    confidence=float(raw.get("confidence") or triplet_confidence),
                )
                self._store.upsert_edge(edge, run_ref=run_ref)
                upserted_entities += 2
                upserted_edges += 1
            except Exception as exc:  # noqa: BLE001 — defensive
                logger.debug(
                    "KGUpserter: skipping triplet (%s -[%s]-> %s): %s",
                    subject_name, predicate_raw, object_name, exc,
                )
                continue
        return {
            "upserted_entities": upserted_entities,
            "upserted_edges": upserted_edges,
            "store_index_hash": self._store.store_index_hash(),
            "entity_count_after": self._store.entity_count(),
            "edge_count_after": self._store.edge_count(),
        }

    def _apply_resolver(self, entity: KGEntity, *, run_ref: str) -> KGEntity:
        """Phase 15 (G-22) — when a resolver is wired, override the
        deterministic `entity_id` with the resolver's verdict. Falls back
        to the deterministic id on any failure (Phase-0 invariant)."""
        resolver = self._entity_resolver
        if resolver is None:
            return entity
        try:
            result = resolver.resolve(
                canonical_name=entity.canonical_name,
                country_iso2=entity.country_iso2,
                entity_type=entity.entity_type,
                asset_class=entity.asset_class,
                run_ref=run_ref,
            )
        except Exception:  # noqa: BLE001 — defensive
            return entity
        resolved_id = getattr(result, "entity_id", None)
        if not resolved_id or resolved_id == entity.entity_id:
            return entity
        # Re-bind the entity with the resolver-supplied id. The merge
        # logic in `upsert_entity` will union aliases, refresh last_seen,
        # and preserve first_seen.
        return entity.model_copy(update={"entity_id": resolved_id})

    @staticmethod
    def _build_entity_for_name(
        canonical_name: str,
        *,
        country_iso2: str | None,
        cand_lookup: dict[str, dict[str, Any]],
    ) -> KGEntity:
        """Phase 17.13-B — carry industry_code / lat / lon / address through.

        The candidate row already has these fields populated by Phase-1
        (`location_identity`) and the BrightData enrichment pass. The
        entity-resolver upsert path was creating bare entities with just
        name + country + category; we now propagate the full operator-
        grade metadata so the KG row stands on its own.
        """
        normalized_lookup_key = normalize_canonical_name(canonical_name)
        cand = cand_lookup.get(normalized_lookup_key)
        asset_class = (
            str(cand.get("category") or cand.get("optimizer_category") or "")
            if cand
            else ""
        ) or None
        country = country_iso2
        loc_identity: dict[str, Any] = {}
        if cand and isinstance(cand.get("location_identity"), dict):
            loc_identity = cand["location_identity"]
            country = loc_identity.get("country_iso2") or country

        # Phase 17.13-B — pull the rich metadata from the candidate.
        industry_code = loc_identity.get("industry_code") or None
        industry_label = loc_identity.get("industry_label") or None
        try:
            latitude = float(cand["lat"]) if cand and cand.get("lat") not in (None, "") else None
        except (TypeError, ValueError):
            latitude = None
        try:
            longitude = float(cand["lon"]) if cand and cand.get("lon") not in (None, "") else None
        except (TypeError, ValueError):
            longitude = None
        address_line = (
            (loc_identity.get("address_line") if loc_identity else None)
            or (cand.get("location_label") if cand else None)
            or None
        )
        locality = loc_identity.get("locality") if loc_identity else None
        if locality and str(locality).strip().lower() == "unknown":
            locality = None
        region = loc_identity.get("region") if loc_identity else None
        if region and str(region).strip().lower() == "unknown":
            region = None
        # Inventory-grounded candidates carry a real volume_gdv; persist it
        # on the entity so cross-run KG hints carry the known gdv.
        volume_gdv_known: float | None = None
        if cand and str(cand.get("source_type", "")).startswith("inventory"):
            try:
                volume_gdv_known = float(cand.get("volume_gdv")) if cand.get("volume_gdv") else None
            except (TypeError, ValueError):
                volume_gdv_known = None
        source_ids = []
        if cand and cand.get("candidate_id"):
            source_ids = [str(cand["candidate_id"])]

        return KGEntity(
            entity_id=derive_entity_id(country_iso2=country, canonical_name=canonical_name),
            canonical_name=canonical_name,
            entity_type="company",
            country_iso2=country,
            asset_class=asset_class,
            industry_code=industry_code,
            industry_label=industry_label,
            latitude=latitude,
            longitude=longitude,
            address_line=address_line,
            locality=locality,
            region=region,
            volume_gdv_known=volume_gdv_known,
            source_ids=source_ids,
        )
