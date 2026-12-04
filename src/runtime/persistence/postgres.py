"""Postgres persistence adapter for production run/job read models."""
from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

POSTGRES_SCHEMA_SQL = """
create table if not exists runs (
    run_ref text primary key,
    tenant_id text not null default 'default',
    workspace_id text not null default 'default',
    project_id text not null default 'default',
    scenario_id text,
    mode text,
    status text,
    payload jsonb not null default '{}'::jsonb,
    created_at timestamptz not null default now(),
    updated_at timestamptz not null default now()
);

create table if not exists jobs (
    job_id text primary key,
    run_ref text,
    tenant_id text not null default 'default',
    workspace_id text not null default 'default',
    project_id text not null default 'default',
    job_type text not null,
    status text not null,
    payload jsonb not null default '{}'::jsonb,
    created_at timestamptz not null default now(),
    updated_at timestamptz not null default now()
);

create table if not exists job_events (
    event_id text primary key,
    job_id text not null,
    run_ref text,
    event_type text not null,
    message text not null,
    payload jsonb not null default '{}'::jsonb,
    created_at timestamptz not null default now()
);

create table if not exists artifacts (
    artifact_id text primary key,
    run_ref text not null,
    uri text not null,
    media_type text not null,
    checksum_sha256 text,
    size_bytes bigint,
    created_at timestamptz not null default now()
);

create table if not exists candidate_reviews (
    candidate_id text,
    run_ref text not null,
    approval_state text not null,
    payload jsonb not null default '{}'::jsonb,
    updated_at timestamptz not null default now(),
    primary key (run_ref, candidate_id)
);

create table if not exists agent_events (
    event_id text primary key,
    run_ref text,
    agent_name text,
    event_type text not null,
    payload jsonb not null default '{}'::jsonb,
    created_at timestamptz not null default now()
);

create table if not exists policy_decisions (
    decision_id bigserial primary key,
    run_ref text,
    decision text not null,
    policy text not null,
    severity text not null,
    reason text not null,
    payload jsonb not null default '{}'::jsonb,
    created_at timestamptz not null default now()
);

create table if not exists llm_calls (
    call_id bigserial primary key,
    run_ref text,
    profile text,
    role text,
    model text,
    fallback_model text,
    routing_mode text,
    estimated_cost_usd numeric,
    payload jsonb not null default '{}'::jsonb,
    created_at timestamptz not null default now()
);

-- TD-002 — agentic memory tables. Mirrors the single-user SQLite layout in
-- `src/agentic_layer/graph/memory.py` but with multi-analyst safe types
-- (timestamptz, bigserial, jsonb) and per-tenant scoping for SaaS use.

create table if not exists workflow_episodes (
    id bigserial primary key,
    tenant_id text not null default 'default',
    workspace_id text not null default 'default',
    project_id text not null default 'default',
    timestamp timestamptz not null default now(),
    run_ref text,
    scenario_city text,
    scenario_country text,
    user_prompt text,
    pipeline_status text,
    investment_recommendation text,
    consensus_reached boolean,
    post_tax_roi_pct numeric,
    projected_capex_eur numeric,
    ci_score numeric,
    risk_flags jsonb not null default '[]'::jsonb,
    conditions jsonb not null default '[]'::jsonb,
    summary text,
    full_state jsonb not null default '{}'::jsonb
);

create index if not exists idx_episodes_city on workflow_episodes(tenant_id, scenario_city);
create index if not exists idx_episodes_country on workflow_episodes(tenant_id, scenario_country);
create index if not exists idx_episodes_timestamp on workflow_episodes(tenant_id, timestamp desc);

create table if not exists field_feedback (
    id bigserial primary key,
    tenant_id text not null default 'default',
    workspace_id text not null default 'default',
    project_id text not null default 'default',
    timestamp timestamptz not null default now(),
    run_ref text not null,
    task_index integer not null,
    target text,
    coordinates text,
    verified boolean not null,
    actual_gdv_local numeric,
    notes text,
    reward_signal numeric not null,
    submitted_by text
);

create index if not exists idx_feedback_run_ref on field_feedback(tenant_id, run_ref);
create index if not exists idx_feedback_timestamp on field_feedback(tenant_id, timestamp desc);
"""


@dataclass(frozen=True)
class PostgresPersistence:
    dsn: str

    def _connect(self):
        try:
            import psycopg  # type: ignore
        except ImportError as exc:  # pragma: no cover - optional production dependency
            raise RuntimeError("psycopg[binary] is required for PostgresPersistence") from exc
        return psycopg.connect(self.dsn)

    def initialize_schema(self) -> None:
        with self._connect() as conn:
            conn.execute(POSTGRES_SCHEMA_SQL)
            conn.commit()

    def upsert_job(self, payload: dict[str, Any]) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                insert into jobs (job_id, run_ref, tenant_id, workspace_id, project_id, job_type, status, payload)
                values (%s, %s, %s, %s, %s, %s, %s, %s::jsonb)
                on conflict (job_id) do update set
                    run_ref = excluded.run_ref,
                    status = excluded.status,
                    payload = excluded.payload,
                    updated_at = now()
                """,
                (
                    payload.get("jobId"),
                    payload.get("runRef"),
                    payload.get("tenantId", "default"),
                    payload.get("workspaceId", "default"),
                    payload.get("projectId", "default"),
                    payload.get("jobType"),
                    payload.get("status"),
                    json.dumps(payload),
                ),
            )
            conn.commit()

