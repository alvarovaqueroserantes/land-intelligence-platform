"""Postgres-backed agentic memory adapter (TD-002).

Mirrors the public surface of `AgenticMemoryManager` in `memory.py` so the
two can be used interchangeably. The SQLite implementation remains the
default for single-user / local PoC use; this adapter is the multi-analyst
production path described in the technical-debt register.

Selection happens in `memory.get_memory_manager()` via:
    REOS_MEMORY_BACKEND=postgres    # opt in
    REOS_POSTGRES_DSN=postgres://...

The connection helper is intentionally lazy so the project does not require
`psycopg` to be installed in environments that stay on SQLite.
"""
from __future__ import annotations

import json
import os
from datetime import UTC, datetime
from typing import Any, Iterable

from src.config.logger import get_logger
from src.runtime.persistence.postgres import POSTGRES_SCHEMA_SQL

logger = get_logger("AgenticMemoryPostgres")


def resolve_postgres_dsn() -> str | None:
    """Pull the Postgres DSN from `REOS_POSTGRES_DSN` or `DATABASE_URL`."""
    dsn = os.getenv("REOS_POSTGRES_DSN") or os.getenv("DATABASE_URL")
    return dsn.strip() if dsn else None


def _resolve_tenant_scope() -> tuple[str, str, str]:
    """Resolve (tenant_id, workspace_id, project_id) from env.

    Multi-analyst deployments will inject these from an OIDC layer; the
    defaults preserve single-tenant behavior for first-rollout deployments.
    """
    return (
        os.getenv("REOS_TENANT_ID", "default").strip() or "default",
        os.getenv("REOS_WORKSPACE_ID", "default").strip() or "default",
        os.getenv("REOS_PROJECT_ID", "default").strip() or "default",
    )


class PostgresAgenticMemory:
    """Postgres-backed agentic memory.

    Public API matches `AgenticMemoryManager` so callers (Supervisor,
    tribunal feedback handler, FastAPI `/field-feedback` route) are
    backend-agnostic. The class is constructed eagerly only when
    `REOS_MEMORY_BACKEND=postgres` is set.
    """

    def __init__(self, *, dsn: str | None = None, connection_factory: Any | None = None):
        self.dsn = dsn or resolve_postgres_dsn()
        if not self.dsn and connection_factory is None:
            raise RuntimeError(
                "PostgresAgenticMemory requires REOS_POSTGRES_DSN / DATABASE_URL "
                "or an explicit connection_factory."
            )
        self._connection_factory = connection_factory
        self._initialize_schema()

    # ------------------------------------------------------------------
    # Connection management
    # ------------------------------------------------------------------

    def _connect(self):
        """Return a connection. Tests inject `connection_factory` to avoid
        a real Postgres dependency."""
        if self._connection_factory is not None:
            return self._connection_factory()
        try:
            import psycopg  # type: ignore
        except ImportError as exc:  # pragma: no cover - optional dep
            raise RuntimeError(
                "psycopg[binary] is required for PostgresAgenticMemory"
            ) from exc
        return psycopg.connect(self.dsn)

    def _initialize_schema(self) -> None:
        try:
            with self._connect() as conn:
                with conn.cursor() as cur:
                    cur.execute(POSTGRES_SCHEMA_SQL)
                conn.commit()
            logger.info("PostgresAgenticMemory schema ensured")
        except Exception as exc:
            logger.warning("Could not ensure PostgresAgenticMemory schema: %s", exc)

    # ------------------------------------------------------------------
    # Episodes
    # ------------------------------------------------------------------

    def store_episode(self, state: dict[str, Any]) -> int | None:
        """Insert one episode; returns the new row id, or None on failure."""
        try:
            verdict = dict(state.get("investment_verdict", {}))
            reports = dict(state.get("agent_reports", {}))
            debate_report = dict(reports.get("debate_tribunal", {}))
            debate_data = dict(debate_report.get("data", {}))

            risk_flags = verdict.get("risk_flags", []) or []
            conditions = verdict.get("conditions", []) or []

            summary_parts = [
                f"Scenario: {state.get('scenario_city')} ({state.get('scenario_country')})",
                f"Pipeline: {state.get('pipeline_status')}",
                f"Verdict: {verdict.get('recommendation', 'N/A')}",
            ]

            essential_state = {
                "user_prompt": state.get("user_prompt"),
                "scenario_city": state.get("scenario_city"),
                "scenario_country": state.get("scenario_country"),
                "pipeline_status": state.get("pipeline_status"),
                "goal_profile": state.get("goal_profile"),
                "investment_verdict": verdict,
                "agent_reports": {
                    k: {"status": v.get("status"), "summary": v.get("summary")}
                    for k, v in reports.items()
                    if isinstance(v, dict)
                },
            }

            roi, capex, ci = 0.0, 0.0, 0.0
            try:
                bp = dict(state.get("heuristic_land_plan", {}))
                financial = dict(bp.get("financial_projection", {}))
                summary_bp = dict(bp.get("summary", {}))
                roi = float(
                    summary_bp.get("post_tax_roi_pct")
                    or financial.get("post_tax_roi_pct")
                    or debate_data.get("post_tax_roi_pct")
                    or 0.0
                )
                capex = float(
                    financial.get("projected_capex_eur")
                    or debate_data.get("projected_capex_eur")
                    or 0.0
                )
                ci = float(
                    summary_bp.get("site_development_score")
                    or debate_data.get("ci_score")
                    or 0.0
                )
            except Exception:
                pass

            tenant_id, workspace_id, project_id = _resolve_tenant_scope()

            with self._connect() as conn:
                with conn.cursor() as cur:
                    cur.execute(
                        """
                        insert into workflow_episodes
                            (tenant_id, workspace_id, project_id,
                             timestamp, run_ref, scenario_city, scenario_country,
                             user_prompt, pipeline_status, investment_recommendation,
                             consensus_reached, post_tax_roi_pct, projected_capex_eur,
                             ci_score, risk_flags, conditions, summary, full_state)
                        values
                            (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s,
                             %s::jsonb, %s::jsonb, %s, %s::jsonb)
                        returning id
                        """,
                        (
                            tenant_id,
                            workspace_id,
                            project_id,
                            datetime.now(UTC),
                            str(state.get("pipeline_run_ref", "")),
                            str(state.get("scenario_city", "")),
                            str(state.get("scenario_country", "")),
                            str(state.get("user_prompt", ""))[:500],
                            str(state.get("pipeline_status", "")),
                            str(verdict.get("recommendation", "")),
                            bool(verdict.get("consensus_reached", False)),
                            roi,
                            capex,
                            ci,
                            json.dumps(risk_flags),
                            json.dumps(conditions),
                            " | ".join(summary_parts),
                            json.dumps(essential_state, default=str),
                        ),
                    )
                    row = cur.fetchone()
                conn.commit()
                episode_id = int(row[0]) if row else None
                if episode_id is not None:
                    logger.info(
                        "Episode %d stored in Postgres memory (tenant=%s)",
                        episode_id, tenant_id,
                    )
                return episode_id
        except Exception as exc:
            logger.error("Failed to store episode in Postgres memory: %s", exc)
            return None

    def recall_similar(
        self,
        *,
        city: str | None = None,
        country: str | None = None,
        limit: int = 5,
    ) -> list[dict[str, Any]]:
        try:
            tenant_id, _, _ = _resolve_tenant_scope()
            clauses = ["tenant_id = %s"]
            params: list[Any] = [tenant_id]
            inner_or: list[str] = []
            if city:
                inner_or.append("scenario_city ilike %s")
                params.append(f"%{city}%")
            if country:
                inner_or.append("scenario_country ilike %s")
                params.append(f"%{country}%")
            if inner_or:
                clauses.append("(" + " or ".join(inner_or) + ")")
            where_sql = " where " + " and ".join(clauses)

            sql = (
                "select id, timestamp, run_ref, scenario_city, scenario_country, "
                "pipeline_status, investment_recommendation, consensus_reached, "
                "risk_flags, conditions, summary "
                "from workflow_episodes" + where_sql +
                " order by timestamp desc limit %s"
            )
            params.append(int(limit))

            with self._connect() as conn:
                with conn.cursor() as cur:
                    cur.execute(sql, tuple(params))
                    rows = cur.fetchall()

            episodes: list[dict[str, Any]] = []
            for row in rows:
                episodes.append({
                    "episode_id": int(row[0]),
                    "timestamp": row[1].isoformat() if hasattr(row[1], "isoformat") else str(row[1]),
                    "run_ref": row[2],
                    "scenario_city": row[3],
                    "scenario_country": row[4],
                    "pipeline_status": row[5],
                    "investment_recommendation": row[6],
                    "consensus_reached": bool(row[7]),
                    "risk_flags": _coerce_list(row[8]),
                    "conditions": _coerce_list(row[9]),
                    "summary": row[10],
                })
            return episodes
        except Exception as exc:
            logger.error("Failed to recall episodes from Postgres: %s", exc)
            return []

    def recall_recent(self, limit: int = 3) -> list[dict[str, Any]]:
        return self.recall_similar(limit=limit)

    def format_memory_context(
        self,
        *,
        city: str | None = None,
        country: str | None = None,
        limit: int = 3,
    ) -> str:
        episodes = self.recall_similar(city=city, country=country, limit=limit)
        if not episodes:
            return ""
        lines = [f"Historical memory ({len(episodes)} similar run(s)):"]
        for ep in episodes:
            flags = ", ".join(ep.get("risk_flags") or []) or "none"
            conds = "; ".join(ep.get("conditions") or []) or "none"
            lines.append(
                f"- Run {ep.get('run_ref', 'unknown')} | "
                f"{ep.get('scenario_city', '?')} ({ep.get('scenario_country', '?')}) | "
                f"Verdict: {ep.get('investment_recommendation', 'N/A')} | "
                f"Risk flags: {flags} | Conditions: {conds}"
            )
        return "\n".join(lines)

    def get_episode_full_state(self, episode_id: int) -> dict[str, Any] | None:
        try:
            tenant_id, _, _ = _resolve_tenant_scope()
            with self._connect() as conn:
                with conn.cursor() as cur:
                    cur.execute(
                        "select full_state from workflow_episodes "
                        "where id = %s and tenant_id = %s",
                        (int(episode_id), tenant_id),
                    )
                    row = cur.fetchone()
            if not row or row[0] is None:
                return None
            payload = row[0]
            if isinstance(payload, str):
                return json.loads(payload)
            return dict(payload) if isinstance(payload, dict) else None
        except Exception as exc:
            logger.error("Failed to get Postgres episode %s: %s", episode_id, exc)
            return None

    # ------------------------------------------------------------------
    # Field feedback (the TD-002 primary motivator)
    # ------------------------------------------------------------------

    def store_field_feedback(self, feedback: dict[str, Any]) -> int | None:
        try:
            tenant_id, workspace_id, project_id = _resolve_tenant_scope()
            with self._connect() as conn:
                with conn.cursor() as cur:
                    cur.execute(
                        """
                        insert into field_feedback
                            (tenant_id, workspace_id, project_id,
                             timestamp, run_ref, task_index, target, coordinates,
                             verified, actual_gdv_local, notes, reward_signal,
                             submitted_by)
                        values
                            (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                        returning id
                        """,
                        (
                            tenant_id,
                            workspace_id,
                            project_id,
                            datetime.now(UTC),
                            str(feedback.get("run_ref", "")),
                            int(feedback.get("task_index", 0)),
                            str(feedback.get("target", "")),
                            str(feedback.get("coordinates", "")),
                            bool(feedback.get("verified", False)),
                            feedback.get("actual_gdv_local"),
                            str(feedback.get("notes", "")),
                            float(feedback.get("reward_signal", 0.0)),
                            str(feedback.get("submitted_by", "analyst")),
                        ),
                    )
                    row = cur.fetchone()
                conn.commit()
            fid = int(row[0]) if row else None
            if fid is not None:
                logger.info(
                    "Field feedback #%d stored in Postgres (tenant=%s run=%s)",
                    fid, tenant_id, feedback.get("run_ref"),
                )
            return fid
        except Exception as exc:
            logger.error("Failed to store field feedback in Postgres: %s", exc)
            return None

    def get_feedback_for_run(self, run_ref: str) -> list[dict[str, Any]]:
        try:
            tenant_id, _, _ = _resolve_tenant_scope()
            with self._connect() as conn:
                with conn.cursor() as cur:
                    cur.execute(
                        """
                        select id, timestamp, run_ref, task_index, target, coordinates,
                               verified, actual_gdv_local, notes, reward_signal,
                               submitted_by
                        from field_feedback
                        where tenant_id = %s and run_ref = %s
                        order by task_index asc
                        """,
                        (tenant_id, str(run_ref)),
                    )
                    rows = cur.fetchall()
            output: list[dict[str, Any]] = []
            for row in rows:
                output.append({
                    "id": int(row[0]),
                    "timestamp": row[1].isoformat() if hasattr(row[1], "isoformat") else str(row[1]),
                    "run_ref": row[2],
                    "task_index": int(row[3]),
                    "target": row[4],
                    "coordinates": row[5],
                    "verified": bool(row[6]),
                    "actual_gdv_local": float(row[7]) if row[7] is not None else None,
                    "notes": row[8],
                    "reward_signal": float(row[9]) if row[9] is not None else 0.0,
                    "submitted_by": row[10],
                })
            return output
        except Exception as exc:
            logger.error("Failed to get feedback for run %s from Postgres: %s", run_ref, exc)
            return []

    def compute_landintel_accuracy(self, geography: str | None = None) -> float:
        try:
            tenant_id, _, _ = _resolve_tenant_scope()
            if geography:
                sql = (
                    "select count(*), sum(case when verified then 1 else 0 end) "
                    "from field_feedback "
                    "where tenant_id = %s and (target ilike %s or coordinates ilike %s)"
                )
                params: tuple[Any, ...] = (tenant_id, f"%{geography}%", f"%{geography}%")
            else:
                sql = (
                    "select count(*), sum(case when verified then 1 else 0 end) "
                    "from field_feedback where tenant_id = %s"
                )
                params = (tenant_id,)
            with self._connect() as conn:
                with conn.cursor() as cur:
                    cur.execute(sql, params)
                    row = cur.fetchone()
            total = int(row[0] or 0) if row else 0
            confirmed = int(row[1] or 0) if row else 0
            return round(confirmed / max(total, 1), 4)
        except Exception as exc:
            logger.error("Failed to compute Postgres LandIntel accuracy: %s", exc)
            return 0.0


def _coerce_list(value: Any) -> list[Any]:
    """psycopg returns jsonb as already-decoded Python list/dict."""
    if value is None:
        return []
    if isinstance(value, list):
        return value
    if isinstance(value, str):
        try:
            decoded = json.loads(value)
        except (ValueError, TypeError):
            return []
        return decoded if isinstance(decoded, list) else []
    if isinstance(value, Iterable) and not isinstance(value, (str, bytes, dict)):
        return list(value)
    return []
