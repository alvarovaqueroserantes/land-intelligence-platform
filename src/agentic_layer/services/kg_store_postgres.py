"""PostgresKGStore — multi-tenant cross-run Supply-Chain KG (Roadmap 4.2).

Mirrors the public surface of the JSON-backed `KGStore` in `kg_store.py` so
the two backends are drop-in replacements. The JSON store remains the local
PoC default; this Postgres adapter is the multi-analyst production path.

Selection happens via `kg_store.get_default_kg_store()` after reading the
`REOS_KG_STORE` env var:
    REOS_KG_STORE=postgres            # opt in
    REOS_POSTGRES_DSN=postgres://...  # or REOS_PGVECTOR_DSN / DATABASE_URL

The schema is created idempotently on construction so a fresh CI container
can bootstrap itself. The authoritative reference is `ops/sql/kg_init.sql`.

Design notes
------------
- **psycopg lazy import**: the adapter does NOT import `psycopg` until a
  method that needs a connection is called. This keeps the JSON-default
  install path completely free of the dependency, mirroring the
  `PostgresAgenticMemory` and `PGVectorStoreAdapter` patterns.
- **Tenant scope**: every read/write filters on `tenant_id`. Defaults to
  `default`; multi-analyst SaaS sets `REOS_TENANT_ID` per workspace.
- **Public iter_entities_for_blocking**: lets the entity resolver issue a
  single SQL WHERE instead of iterating an in-memory dict. The JSON store
  gains a matching method (with the same semantics) so the resolver code
  is backend-agnostic.

Reference: docs-vault:docs/08-knowledge/wtb/improvement-plan/2026-05-18_research-roadmap.md §4.2.
"""
from __future__ import annotations

import hashlib
import json
import logging
from collections.abc import Callable, Iterator
from datetime import UTC, datetime
from typing import Any

from src.agentic_layer.schemas.knowledge_graph import (
    KGEdge,
    KGEdgeRef,
    KGEntity,
    KGHint,
    normalize_canonical_name,
)

logger = logging.getLogger(__name__)


_SCHEMA_DDL: tuple[str, ...] = (
    """create table if not exists kg_entities (
        tenant_id            text        not null default 'default',
        entity_id            text        not null,
        canonical_name       text        not null,
        entity_type          text        not null default 'company',
        country_iso2         text,
        asset_class   text,
        industry_code        text,
        industry_label       text,
        latitude             double precision,
        longitude            double precision,
        address_line         text,
        locality             text,
        region               text,
        volume_gdv_known     double precision,
        aliases              jsonb       not null default '[]'::jsonb,
        source_ids           jsonb       not null default '[]'::jsonb,
        first_seen_run_ref   text,
        last_seen_run_ref    text,
        created_at           timestamptz not null default now(),
        updated_at           timestamptz not null default now(),
        primary key (tenant_id, entity_id)
    )""",
    "create index if not exists kg_entities_country_idx on kg_entities (tenant_id, country_iso2)",
    "create index if not exists kg_entities_category_idx on kg_entities (tenant_id, country_iso2, asset_class)",
    "create index if not exists kg_entities_canonical_lower_idx on kg_entities (tenant_id, country_iso2, lower(canonical_name))",
    """create table if not exists kg_edges (
        tenant_id          text        not null default 'default',
        edge_id            text        not null,
        subject_id         text        not null,
        predicate          text        not null,
        object_id          text        not null,
        confidence         double precision not null default 0.6,
        evidence_run_refs  jsonb       not null default '[]'::jsonb,
        first_observed_at  timestamptz not null default now(),
        last_observed_at   timestamptz not null default now(),
        primary key (tenant_id, edge_id)
    )""",
    "create index if not exists kg_edges_subject_idx on kg_edges (tenant_id, subject_id)",
    "create index if not exists kg_edges_object_idx on kg_edges (tenant_id, object_id)",
    "create index if not exists kg_edges_predicate_idx on kg_edges (tenant_id, predicate)",
)


def _now_iso() -> datetime:
    return datetime.now(UTC)


def _list_from_jsonb(value: Any) -> list[Any]:
    """psycopg can return jsonb as already-decoded Python objects OR as a str.
    Handle both shapes — Postgres versions vary."""
    if isinstance(value, list):
        return list(value)
    if isinstance(value, str):
        try:
            decoded = json.loads(value)
            if isinstance(decoded, list):
                return decoded
        except (json.JSONDecodeError, TypeError):
            pass
    return []


class PostgresKGStore:
    """Postgres-backed KG conforming to `KGStoreInterface`.

    Public surface mirrors `kg_store.KGStore` exactly — callers (the
    entity resolver, the GraphRAG extractor, the discovery plan service)
    cannot tell which backend is active.
    """

    def __init__(
        self,
        *,
        dsn: str | None = None,
        connection_factory: Callable[[], Any] | None = None,
        tenant_id: str | None = None,
        ensure_schema: bool = True,
    ) -> None:
        import os

        self._dsn = dsn or (
            os.getenv("REOS_POSTGRES_DSN")
            or os.getenv("REOS_PGVECTOR_DSN")
            or os.getenv("DATABASE_URL")
        )
        self._connection_factory = connection_factory
        raw_tenant = tenant_id or os.getenv("REOS_TENANT_ID", "default")
        self._tenant_id = (raw_tenant or "default").strip() or "default"
        self._schema_ready = False
        self._geo_index_ready = False
        if self._dsn is None and connection_factory is None:
            logger.info("PostgresKGStore constructed without a DSN; calls will fail-soft.")
        if ensure_schema:
            self._initialize_schema()

    # ── Connection management ─────────────────────────────────────────

    def _connect(self):
        if self._connection_factory is not None:
            return self._connection_factory()
        if not self._dsn:
            raise RuntimeError(
                "PostgresKGStore requires REOS_POSTGRES_DSN / REOS_PGVECTOR_DSN / "
                "DATABASE_URL when no connection_factory is injected."
            )
        try:
            import psycopg  # type: ignore
        except ImportError as exc:  # pragma: no cover — optional dep
            raise RuntimeError("psycopg[binary] is required for PostgresKGStore") from exc
        return psycopg.connect(self._dsn)

    def _initialize_schema(self) -> None:
        try:
            with self._connect() as conn:
                with conn.cursor() as cur:
                    for stmt in _SCHEMA_DDL:
                        cur.execute(stmt)
                conn.commit()
            self._schema_ready = True
            logger.info("PostgresKGStore schema ensured (tenant=%s).", self._tenant_id)
        except Exception as exc:
            logger.warning(
                "PostgresKGStore schema init failed: %s. Adapter will report not-ready.",
                exc,
            )
            self._schema_ready = False
            return
        # P4 — best-effort GIST geo index. Requires the `cube` +
        # `earthdistance` extensions; managed-Postgres deployments without
        # superuser can fail this leg and the rest of the adapter still
        # works against the country/category btree indexes. Migration file
        # is the canonical source.
        self._apply_geo_index_migration()

    def _apply_geo_index_migration(self) -> None:
        from pathlib import Path as _Path

        migration_path = (
            _Path(__file__).resolve().parent / "migrations" / "0NN_kg_geo_index.sql"
        )
        if not migration_path.is_file():
            return
        ddl = migration_path.read_text(encoding="utf-8")
        try:
            with self._connect() as conn:
                with conn.cursor() as cur:
                    cur.execute(ddl)
                conn.commit()
            self._geo_index_ready = True
            logger.info("PostgresKGStore: geo GIST index applied.")
        except Exception as exc:
            self._geo_index_ready = False
            logger.warning(
                "PostgresKGStore: geo GIST migration skipped (%s). "
                "Falling back to non-indexed proximity queries; install "
                "the `cube` + `earthdistance` extensions to enable it.",
                exc,
            )

    def is_ready(self) -> bool:
        return bool(self._schema_ready) and (
            self._dsn is not None or self._connection_factory is not None
        )

    # ── KGStoreInterface surface ──────────────────────────────────────

    def upsert_entity(self, entity: KGEntity, *, run_ref: str) -> KGEntity:
        """Idempotent UPSERT. Returns the row as it stands after the write.

        Merge semantics mirror the JSON store:
          - aliases union (deduped, capped at 32)
          - source_ids union (deduped, capped at 32)
          - first_seen_run_ref preserved; last_seen_run_ref refreshed
          - newer canonical_name / location fields override stale ones
        """
        if not self.is_ready():
            return entity
        now = run_ref or "unknown"
        aliases = list(dict.fromkeys(entity.aliases or []))[:32]
        source_ids = list(dict.fromkeys(entity.source_ids or []))[:32]
        try:
            with self._connect() as conn:
                with conn.cursor() as cur:
                    cur.execute(
                        """insert into kg_entities
                            (tenant_id, entity_id, canonical_name, entity_type,
                             country_iso2, asset_class, industry_code,
                             industry_label, latitude, longitude, address_line,
                             locality, region, volume_gdv_known,
                             aliases, source_ids,
                             first_seen_run_ref, last_seen_run_ref,
                             created_at, updated_at)
                          values (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s,
                                  %s, %s, %s, %s::jsonb, %s::jsonb, %s, %s, %s, %s)
                          on conflict (tenant_id, entity_id) do update set
                            canonical_name     = coalesce(excluded.canonical_name, kg_entities.canonical_name),
                            country_iso2       = coalesce(excluded.country_iso2, kg_entities.country_iso2),
                            asset_class = coalesce(excluded.asset_class, kg_entities.asset_class),
                            industry_code      = coalesce(excluded.industry_code, kg_entities.industry_code),
                            industry_label     = coalesce(excluded.industry_label, kg_entities.industry_label),
                            latitude           = coalesce(excluded.latitude, kg_entities.latitude),
                            longitude          = coalesce(excluded.longitude, kg_entities.longitude),
                            address_line       = coalesce(excluded.address_line, kg_entities.address_line),
                            locality           = coalesce(excluded.locality, kg_entities.locality),
                            region             = coalesce(excluded.region, kg_entities.region),
                            volume_gdv_known   = coalesce(excluded.volume_gdv_known, kg_entities.volume_gdv_known),
                            aliases            = (
                                select to_jsonb(array(
                                    select distinct value from (
                                        select jsonb_array_elements_text(kg_entities.aliases) as value
                                        union all
                                        select jsonb_array_elements_text(excluded.aliases)
                                    ) s
                                    limit 32
                                ))
                            ),
                            source_ids         = (
                                select to_jsonb(array(
                                    select distinct value from (
                                        select jsonb_array_elements_text(kg_entities.source_ids) as value
                                        union all
                                        select jsonb_array_elements_text(excluded.source_ids)
                                    ) s
                                    limit 32
                                ))
                            ),
                            last_seen_run_ref  = excluded.last_seen_run_ref,
                            updated_at         = now()""",
                        (
                            self._tenant_id,
                            entity.entity_id,
                            entity.canonical_name,
                            entity.entity_type,
                            entity.country_iso2,
                            entity.asset_class,
                            entity.industry_code,
                            entity.industry_label,
                            entity.latitude,
                            entity.longitude,
                            entity.address_line,
                            entity.locality,
                            entity.region,
                            entity.volume_gdv_known,
                            json.dumps(aliases),
                            json.dumps(source_ids),
                            entity.first_seen_run_ref or now,
                            now,
                            _now_iso(),
                            _now_iso(),
                        ),
                    )
                conn.commit()
        except Exception as exc:
            logger.warning("PostgresKGStore upsert_entity failed for %s: %s", entity.entity_id, exc)
            return entity
        fetched = self.get_entity(entity.entity_id)
        return fetched or entity

    def upsert_edge(self, edge: KGEdge, *, run_ref: str) -> KGEdge:
        """Idempotent UPSERT. evidence_run_refs union; confidence weighted-averaged."""
        if not self.is_ready():
            return edge
        new_run_refs = list(dict.fromkeys((edge.evidence_run_refs or []) + ([run_ref] if run_ref else [])))
        try:
            with self._connect() as conn:
                with conn.cursor() as cur:
                    cur.execute(
                        """insert into kg_edges
                            (tenant_id, edge_id, subject_id, predicate, object_id,
                             confidence, evidence_run_refs,
                             first_observed_at, last_observed_at)
                          values (%s, %s, %s, %s, %s, %s, %s::jsonb, %s, %s)
                          on conflict (tenant_id, edge_id) do update set
                            confidence = (
                                kg_edges.confidence *
                                    greatest(1, jsonb_array_length(kg_edges.evidence_run_refs))
                                + excluded.confidence *
                                    greatest(1, jsonb_array_length(excluded.evidence_run_refs))
                            ) / (
                                greatest(1, jsonb_array_length(kg_edges.evidence_run_refs))
                                + greatest(1, jsonb_array_length(excluded.evidence_run_refs))
                            ),
                            evidence_run_refs = (
                                select to_jsonb(array(
                                    select distinct value from (
                                        select jsonb_array_elements_text(kg_edges.evidence_run_refs) as value
                                        union all
                                        select jsonb_array_elements_text(excluded.evidence_run_refs)
                                    ) s
                                ))
                            ),
                            last_observed_at = now()""",
                        (
                            self._tenant_id,
                            edge.edge_id,
                            edge.subject_id,
                            edge.predicate,
                            edge.object_id,
                            float(edge.confidence),
                            json.dumps(new_run_refs),
                            _now_iso(),
                            _now_iso(),
                        ),
                    )
                conn.commit()
        except Exception as exc:
            logger.warning("PostgresKGStore upsert_edge failed for %s: %s", edge.edge_id, exc)
            return edge
        return self._get_edge(edge.edge_id) or edge

    def get_entity(self, entity_id: str) -> KGEntity | None:
        if not self.is_ready():
            return None
        try:
            with self._connect() as conn:
                with conn.cursor() as cur:
                    cur.execute(
                        """select entity_id, canonical_name, entity_type,
                                  country_iso2, asset_class, industry_code,
                                  industry_label, latitude, longitude, address_line,
                                  locality, region, volume_gdv_known,
                                  aliases, source_ids,
                                  first_seen_run_ref, last_seen_run_ref
                             from kg_entities
                            where tenant_id = %s and entity_id = %s""",
                        (self._tenant_id, entity_id),
                    )
                    row = cur.fetchone()
        except Exception as exc:
            logger.warning("PostgresKGStore get_entity failed for %s: %s", entity_id, exc)
            return None
        if row is None:
            return None
        return self._row_to_entity(row)

    def _get_edge(self, edge_id: str) -> KGEdge | None:
        if not self.is_ready():
            return None
        try:
            with self._connect() as conn:
                with conn.cursor() as cur:
                    cur.execute(
                        """select edge_id, subject_id, predicate, object_id,
                                  confidence, evidence_run_refs, last_observed_at
                             from kg_edges
                            where tenant_id = %s and edge_id = %s""",
                        (self._tenant_id, edge_id),
                    )
                    row = cur.fetchone()
        except Exception as exc:
            logger.warning("PostgresKGStore get_edge failed for %s: %s", edge_id, exc)
            return None
        if row is None:
            return None
        return self._row_to_edge(row)

    def get_edges_for_entity(self, entity_id: str) -> list[KGEdge]:
        if not self.is_ready():
            return []
        try:
            with self._connect() as conn:
                with conn.cursor() as cur:
                    cur.execute(
                        """select edge_id, subject_id, predicate, object_id,
                                  confidence, evidence_run_refs, last_observed_at
                             from kg_edges
                            where tenant_id = %s
                              and (subject_id = %s or object_id = %s)""",
                        (self._tenant_id, entity_id, entity_id),
                    )
                    rows = cur.fetchall()
        except Exception as exc:
            logger.warning("PostgresKGStore get_edges_for_entity failed for %s: %s", entity_id, exc)
            return []
        return [self._row_to_edge(row) for row in rows]

    def get_edge_refs_for_entity(self, entity_id: str) -> list[KGEdgeRef]:
        edges = self.get_edges_for_entity(entity_id)
        refs: list[KGEdgeRef] = []
        for edge in edges:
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
        self,
        *,
        country_iso2: str | None,
        asset_class: str | None = None,
    ) -> list[KGHint]:
        """Cross-run hints for `discovery_plan.kg_hints` — SQL implementation."""
        if not self.is_ready():
            return []
        country = (country_iso2 or "").strip().upper() or None
        category = (asset_class or "").strip().lower() or None
        clauses = ["e.tenant_id = %s"]
        params: list[Any] = [self._tenant_id]
        if country is not None:
            clauses.append("e.country_iso2 = %s")
            params.append(country)
        if category is not None:
            clauses.append("e.asset_class = %s")
            params.append(category)
        where = " and ".join(clauses)
        sql = f"""
            with related as (
                select e.entity_id, e.canonical_name, e.entity_type,
                       e.country_iso2, e.asset_class,
                       array_agg(distinct ed.predicate) as predicates,
                       jsonb_agg(distinct ed.evidence_run_refs) as run_refs_blobs
                  from kg_entities e
                  join kg_edges ed
                    on ed.tenant_id = e.tenant_id
                   and (ed.subject_id = e.entity_id or ed.object_id = e.entity_id)
                 where {where}
                 group by e.entity_id, e.canonical_name, e.entity_type,
                          e.country_iso2, e.asset_class
            )
            select entity_id, canonical_name, entity_type, country_iso2,
                   asset_class, predicates, run_refs_blobs
              from related
        """
        try:
            with self._connect() as conn:
                with conn.cursor() as cur:
                    cur.execute(sql, params)
                    rows = cur.fetchall()
        except Exception as exc:
            logger.warning("PostgresKGStore get_hints_for_geography failed: %s", exc)
            return []
        hints: list[KGHint] = []
        for row in rows:
            entity_id, canonical_name, entity_type, c_iso2, fs_cat, predicates_raw, run_refs_blobs = row
            run_refs: set[str] = set()
            for blob in run_refs_blobs or []:
                for arr in _list_from_jsonb(blob):
                    for item in _list_from_jsonb(arr) or [arr]:
                        if isinstance(item, str):
                            run_refs.add(item)
            preds = sorted({p for p in (predicates_raw or []) if p})
            hints.append(
                KGHint(
                    entity_id=entity_id,
                    canonical_name=canonical_name,
                    entity_type=entity_type,
                    country_iso2=c_iso2,
                    asset_class=fs_cat,
                    related_predicates=preds,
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
        """Entity-resolver blocking step — backend-aware.

        Returns entities sharing the documented blocking keys: same country
        and a normalized-name prefix match. Postgres uses a single indexed
        SQL query (`tenant_id, country_iso2, lower(canonical_name)`).
        """
        if not self.is_ready() or not prefix:
            return []
        country_upper = (country or "").strip().upper() or None
        like_pattern = prefix.lower() + "%"
        clauses = ["tenant_id = %s", "entity_type = %s", "lower(canonical_name) like %s"]
        params: list[Any] = [self._tenant_id, entity_type, like_pattern]
        if country_upper is not None:
            clauses.append("country_iso2 = %s")
            params.append(country_upper)
        sql = (
            "select entity_id, canonical_name, entity_type, country_iso2,"
            " asset_class, industry_code, industry_label,"
            " latitude, longitude, address_line, locality, region,"
            " volume_gdv_known, aliases, source_ids,"
            " first_seen_run_ref, last_seen_run_ref"
            " from kg_entities"
            " where " + " and ".join(clauses)
        )
        try:
            with self._connect() as conn:
                with conn.cursor() as cur:
                    cur.execute(sql, params)
                    rows = cur.fetchall()
        except Exception as exc:
            logger.warning("PostgresKGStore iter_entities_for_blocking failed: %s", exc)
            return []
        out: list[KGEntity] = []
        for row in rows:
            entity = self._row_to_entity(row)
            if entity is None:
                continue
            # Final prefix check after the SQL LIKE — the LIKE matches the
            # *raw* lowercase canonical name; we still gate on the
            # normalized prefix to honour the resolver contract.
            from src.agentic_layer.services.entity_resolver import _normalized_name_prefix

            entity_prefix = _normalized_name_prefix(
                normalize_canonical_name(entity.canonical_name), n_tokens=2
            )
            if entity_prefix and entity_prefix == prefix:
                out.append(entity)
        return out

    def entity_count(self) -> int:
        if not self.is_ready():
            return 0
        try:
            with self._connect() as conn:
                with conn.cursor() as cur:
                    cur.execute(
                        "select count(*) from kg_entities where tenant_id = %s",
                        (self._tenant_id,),
                    )
                    row = cur.fetchone()
                    return int(row[0]) if row else 0
        except Exception as exc:
            logger.warning("PostgresKGStore entity_count failed: %s", exc)
            return 0

    def edge_count(self) -> int:
        if not self.is_ready():
            return 0
        try:
            with self._connect() as conn:
                with conn.cursor() as cur:
                    cur.execute(
                        "select count(*) from kg_edges where tenant_id = %s",
                        (self._tenant_id,),
                    )
                    row = cur.fetchone()
                    return int(row[0]) if row else 0
        except Exception as exc:
            logger.warning("PostgresKGStore edge_count failed: %s", exc)
            return 0

    def store_index_hash(self) -> str:
        if not self.is_ready():
            return "sha256:not-ready"
        try:
            with self._connect() as conn:
                with conn.cursor() as cur:
                    cur.execute(
                        "select entity_id from kg_entities where tenant_id = %s order by entity_id",
                        (self._tenant_id,),
                    )
                    entity_ids = [r[0] for r in cur.fetchall()]
                    cur.execute(
                        "select edge_id from kg_edges where tenant_id = %s order by edge_id",
                        (self._tenant_id,),
                    )
                    edge_ids = [r[0] for r in cur.fetchall()]
        except Exception as exc:
            logger.warning("PostgresKGStore store_index_hash failed: %s", exc)
            return "sha256:error"
        payload = json.dumps(
            {"entities": entity_ids, "edges": edge_ids},
            sort_keys=True,
        ).encode("utf-8")
        return "sha256:" + hashlib.sha256(payload).hexdigest()

    def clear_tenant(self) -> int:
        """Wipe the tenant's KG. Returns total rows deleted across both tables."""
        if not self.is_ready():
            return 0
        try:
            with self._connect() as conn:
                with conn.cursor() as cur:
                    cur.execute("delete from kg_edges where tenant_id = %s", (self._tenant_id,))
                    edges = cur.rowcount or 0
                    cur.execute("delete from kg_entities where tenant_id = %s", (self._tenant_id,))
                    entities = cur.rowcount or 0
                conn.commit()
            return int(edges + entities)
        except Exception as exc:
            logger.warning("PostgresKGStore clear_tenant failed: %s", exc)
            return 0

    # ── Iteration (exposed for resolver / hints fallback) ─────────────

    def iter_entities(self) -> Iterator[KGEntity]:
        """Stream every entity for the tenant. Used by callers that need a
        full scan; not the resolver's hot path."""
        if not self.is_ready():
            return iter([])
        try:
            with self._connect() as conn:
                with conn.cursor() as cur:
                    cur.execute(
                        "select entity_id, canonical_name, entity_type, country_iso2,"
                        " asset_class, industry_code, industry_label,"
                        " latitude, longitude, address_line, locality, region,"
                        " volume_gdv_known, aliases, source_ids,"
                        " first_seen_run_ref, last_seen_run_ref"
                        " from kg_entities where tenant_id = %s",
                        (self._tenant_id,),
                    )
                    rows = cur.fetchall()
        except Exception as exc:
            logger.warning("PostgresKGStore iter_entities failed: %s", exc)
            return iter([])
        return iter(filter(None, (self._row_to_entity(r) for r in rows)))

    def all_entities(self) -> list[KGEntity]:
        """Snapshot of every entity (Flow-1 candidate map / exports). Materializes
        the `iter_entities` stream — mirrors `KGStore.all_entities`."""
        return list(self.iter_entities())

    def all_edges(self) -> list[KGEdge]:
        """Snapshot of every edge (Flow-1 Graph tab / exports). Mirrors
        `KGStore.all_edges`."""
        if not self.is_ready():
            return []
        try:
            with self._connect() as conn:
                with conn.cursor() as cur:
                    cur.execute(
                        """select edge_id, subject_id, predicate, object_id,
                                  confidence, evidence_run_refs, last_observed_at
                             from kg_edges
                            where tenant_id = %s
                            order by edge_id""",
                        (self._tenant_id,),
                    )
                    rows = cur.fetchall()
        except Exception as exc:
            logger.warning("PostgresKGStore all_edges failed: %s", exc)
            return []
        return [edge for row in rows if (edge := self._row_to_edge(row)) is not None]

    # ── Row → model helpers ───────────────────────────────────────────

    @staticmethod
    def _row_to_entity(row: tuple[Any, ...]) -> KGEntity | None:
        try:
            (
                entity_id, canonical_name, entity_type, country_iso2,
                asset_class, industry_code, industry_label,
                latitude, longitude, address_line, locality, region,
                volume_gdv_known, aliases, source_ids,
                first_seen_run_ref, last_seen_run_ref,
            ) = row
            return KGEntity(
                entity_id=str(entity_id),
                canonical_name=str(canonical_name),
                entity_type=str(entity_type or "company"),
                country_iso2=country_iso2,
                asset_class=asset_class,
                industry_code=industry_code,
                industry_label=industry_label,
                latitude=latitude,
                longitude=longitude,
                address_line=address_line,
                locality=locality,
                region=region,
                volume_gdv_known=volume_gdv_known,
                aliases=[str(a) for a in _list_from_jsonb(aliases)],
                source_ids=[str(s) for s in _list_from_jsonb(source_ids)],
                first_seen_run_ref=first_seen_run_ref,
                last_seen_run_ref=last_seen_run_ref,
            )
        except Exception as exc:
            logger.warning("PostgresKGStore: failed to coerce row to KGEntity: %s", exc)
            return None

    @staticmethod
    def _row_to_edge(row: tuple[Any, ...]) -> KGEdge | None:
        try:
            (
                edge_id, subject_id, predicate, object_id,
                confidence, evidence_run_refs, last_observed_at,
            ) = row
            return KGEdge(
                edge_id=str(edge_id),
                subject_id=str(subject_id),
                predicate=str(predicate),
                object_id=str(object_id),
                confidence=float(confidence or 0.0),
                evidence_run_refs=[str(r) for r in _list_from_jsonb(evidence_run_refs)],
                last_observed_at=last_observed_at,
            )
        except Exception as exc:
            logger.warning("PostgresKGStore: failed to coerce row to KGEdge: %s", exc)
            return None
