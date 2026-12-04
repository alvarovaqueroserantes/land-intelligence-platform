-- kg_init.sql
-- Platform LandIntel — Roadmap 4.2 (Supply Chain KG cross-run accumulation).
--
-- One-time schema bootstrap for the `kg_entities` + `kg_edges` tables that
-- back `PostgresKGStore`. Run against a Postgres 15+ instance:
--
--     psql "$REOS_POSTGRES_DSN" -f ops/sql/kg_init.sql
--
-- The adapter also calls the same DDL idempotently from `_initialize_schema()`,
-- so CI containers bootstrap themselves on first construction. This file is
-- the authoritative reference operators should run during production setup.
--
-- The KG is intentionally relational (not vector-indexed) — semantic search
-- over canonical_name lives in the `rag_passages` table (roadmap 5.2).

create table if not exists kg_entities (
    tenant_id            text        not null default 'default',
    entity_id            text        not null,
    canonical_name       text        not null,
    entity_type          text        not null default 'company',
    country_iso2         text,
    feedstock_category   text,
    industry_code        text,
    industry_label       text,
    latitude             double precision,
    longitude            double precision,
    address_line         text,
    locality             text,
    region               text,
    volume_tpd_known     double precision,
    aliases              jsonb       not null default '[]'::jsonb,
    source_ids           jsonb       not null default '[]'::jsonb,
    first_seen_run_ref   text,
    last_seen_run_ref    text,
    created_at           timestamptz not null default now(),
    updated_at           timestamptz not null default now(),
    primary key (tenant_id, entity_id)
);

create index if not exists kg_entities_country_idx
    on kg_entities (tenant_id, country_iso2);

create index if not exists kg_entities_category_idx
    on kg_entities (tenant_id, country_iso2, feedstock_category);

-- Blocking index for the entity resolver — country + first-two-token name
-- prefix is the documented cheap filter before the cosine match. We store a
-- materialised normalized_name column so the resolver can issue a single
-- indexed WHERE-clause.
create index if not exists kg_entities_canonical_lower_idx
    on kg_entities (tenant_id, country_iso2, lower(canonical_name));

create table if not exists kg_edges (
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
);

create index if not exists kg_edges_subject_idx on kg_edges (tenant_id, subject_id);
create index if not exists kg_edges_object_idx on kg_edges (tenant_id, object_id);
create index if not exists kg_edges_predicate_idx on kg_edges (tenant_id, predicate);

-- Convenience view: rows per tenant for ops dashboards.
create or replace view kg_entities_by_tenant as
    select tenant_id, count(*) as rows, max(updated_at) as last_write
      from kg_entities group by tenant_id;

create or replace view kg_edges_by_tenant as
    select tenant_id, count(*) as rows, max(last_observed_at) as last_write
      from kg_edges group by tenant_id;
