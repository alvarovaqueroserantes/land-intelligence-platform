"""
Long-Term Memory Manager for the Cognitive Board.

Author: Lead AI Solutions Architect
Description:
    Provides episodic memory across workflow sessions using SQLite.
    Stores run summaries, investment verdicts, and key metrics from
    past executions. The Supervisor queries this before planning to
    leverage historical experience.

Business Impact:
    The operator can say "¿Recuerdas el run de ayer en Region A? Cámbiale el
    precio del carbono a 100€ y dime si el Risk Agent aprueba." The
    system retrieves the historical context and avoids redundant work.
"""
from __future__ import annotations

import json
import os
import sqlite3
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Protocol

from src.config.logger import get_logger
from src.config.settings import config

logger = get_logger("AgenticMemory")

DEFAULT_DB_PATH = config.Paths.CACHE_DIR / "agentic_memory.db"


class MemoryBackend(Protocol):
    """Common contract for both the SQLite (single-user) and Postgres
    (multi-analyst) memory implementations (TD-002).

    Callers depend on this protocol, not the concrete class, so the
    `REOS_MEMORY_BACKEND` env var can route between backends without any
    other code changes.
    """

    def store_episode(self, state: dict[str, Any]) -> int | None: ...
    def recall_similar(
        self,
        *,
        city: str | None = None,
        country: str | None = None,
        limit: int = 5,
    ) -> list[dict[str, Any]]: ...
    def recall_recent(self, limit: int = 3) -> list[dict[str, Any]]: ...
    def format_memory_context(
        self,
        *,
        city: str | None = None,
        country: str | None = None,
        limit: int = 3,
    ) -> str: ...
    def get_episode_full_state(self, episode_id: int) -> dict[str, Any] | None: ...
    def store_field_feedback(self, feedback: dict[str, Any]) -> int | None: ...
    def get_feedback_for_run(self, run_ref: str) -> list[dict[str, Any]]: ...
    def compute_landintel_accuracy(self, geography: str | None = None) -> float: ...


class AgenticMemoryManager:
    """
    SQLite-backed episodic memory for the Cognitive Board.

    Stores summaries of past workflow executions including:
    - Scenario city / country
    - Investment verdict
    - Key financial metrics
    - Risk flags from the tribunal
    - Run reference for artifact recovery
    """

    def __init__(self, db_path: Path | None = None):
        self.db_path = db_path or DEFAULT_DB_PATH
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def _init_db(self) -> None:
        """Create the memory tables if they don't exist."""
        try:
            with sqlite3.connect(str(self.db_path)) as conn:
                conn.execute("""
                    CREATE TABLE IF NOT EXISTS workflow_episodes (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        timestamp TEXT NOT NULL,
                        run_ref TEXT,
                        scenario_city TEXT,
                        scenario_country TEXT,
                        user_prompt TEXT,
                        pipeline_status TEXT,
                        investment_recommendation TEXT,
                        consensus_reached INTEGER,
                        post_tax_roi_pct REAL,
                        projected_capex_eur REAL,
                        ci_score REAL,
                        risk_flags TEXT,
                        conditions TEXT,
                        summary TEXT,
                        full_state_json TEXT
                    )
                """)
                conn.execute("""
                    CREATE INDEX IF NOT EXISTS idx_episodes_city
                    ON workflow_episodes(scenario_city)
                """)
                conn.execute("""
                    CREATE INDEX IF NOT EXISTS idx_episodes_country
                    ON workflow_episodes(scenario_country)
                """)
                conn.execute("""
                    CREATE TABLE IF NOT EXISTS field_feedback (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        timestamp TEXT NOT NULL,
                        run_ref TEXT NOT NULL,
                        task_index INTEGER NOT NULL,
                        target TEXT,
                        coordinates TEXT,
                        verified INTEGER NOT NULL,
                        actual_gdv_local REAL,
                        notes TEXT,
                        reward_signal REAL NOT NULL,
                        submitted_by TEXT
                    )
                """)
                conn.execute("""
                    CREATE INDEX IF NOT EXISTS idx_feedback_run_ref
                    ON field_feedback(run_ref)
                """)
                conn.commit()
            logger.info("Agentic memory initialized at %s", self.db_path)
        except Exception as exc:
            logger.error("Failed to initialize memory DB: %s", exc)

    def store_episode(self, state: dict[str, Any]) -> int | None:
        """
        Store a workflow execution episode in memory.

        Parameters
        ----------
        state : dict
            The final AgenticWorkflowState after workflow completion.

        Returns
        -------
        int | None
            The episode ID, or None if storage failed.
        """
        try:
            verdict = dict(state.get("investment_verdict", {}))
            master_plan = {}
            # Try to extract financial metrics from the state
            artifact_paths = dict(state.get("artifact_paths", {}))

            financial = {}
            summary_data = {}
            # Extract from agent reports if available
            reports = dict(state.get("agent_reports", {}))
            debate_report = dict(reports.get("debate_tribunal", {}))
            debate_data = dict(debate_report.get("data", {}))

            # Build a concise summary for memory
            summary_parts = [
                f"Scenario: {state.get('scenario_city')} ({state.get('scenario_country')})",
                f"Pipeline: {state.get('pipeline_status')}",
                f"Verdict: {verdict.get('recommendation', 'N/A')}",
            ]

            risk_flags = verdict.get("risk_flags", [])
            conditions = verdict.get("conditions", [])

            # Serialize only essential state for memory efficiency
            essential_state = {
                "user_prompt": state.get("user_prompt"),
                "scenario_city": state.get("scenario_city"),
                "scenario_country": state.get("scenario_country"),
                "pipeline_status": state.get("pipeline_status"),
                "goal_profile": state.get("goal_profile"),
                "investment_verdict": verdict,
                "agent_reports": {
                    k: {
                        "status": v.get("status"),
                        "summary": v.get("summary"),
                    }
                    for k, v in reports.items()
                    if isinstance(v, dict)
                },
            }

            # Extract financial metrics from agent_reports or business projection
            # Try CFO data_citations first, then debate_tribunal data, then defaults
            _roi = 0.0
            _capex = 0.0
            _ci = 0.0
            try:
                _bp = dict(state.get("heuristic_land_plan", {}))
                _financial = dict(_bp.get("financial_projection", {}))
                _summary_bp = dict(_bp.get("summary", {}))
                _roi = float(
                    _summary_bp.get("post_tax_roi_pct")
                    or _financial.get("post_tax_roi_pct")
                    or debate_data.get("post_tax_roi_pct")
                    or 0.0
                )
                _capex = float(
                    _financial.get("projected_capex_eur")
                    or debate_data.get("projected_capex_eur")
                    or 0.0
                )
                _ci = float(
                    _summary_bp.get("site_development_score")
                    or debate_data.get("ci_score")
                    or 0.0
                )
            except Exception:
                pass

            with sqlite3.connect(str(self.db_path)) as conn:
                cursor = conn.execute(
                    """
                    INSERT INTO workflow_episodes
                    (timestamp, run_ref, scenario_city, scenario_country, user_prompt,
                     pipeline_status, investment_recommendation, consensus_reached,
                     post_tax_roi_pct, projected_capex_eur, ci_score,
                     risk_flags, conditions, summary, full_state_json)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        datetime.now(UTC).isoformat(),
                        str(state.get("pipeline_run_ref", "")),
                        str(state.get("scenario_city", "")),
                        str(state.get("scenario_country", "")),
                        str(state.get("user_prompt", ""))[:500],
                        str(state.get("pipeline_status", "")),
                        str(verdict.get("recommendation", "")),
                        int(bool(verdict.get("consensus_reached", False))),
                        _roi,
                        _capex,
                        _ci,
                        json.dumps(risk_flags),
                        json.dumps(conditions),
                        " | ".join(summary_parts),
                        json.dumps(essential_state, default=str)[:10000],
                    ),
                )
                conn.commit()
                episode_id = cursor.lastrowid
                logger.info("Episode %d stored in memory: %s", episode_id, summary_parts[0])
                return episode_id

        except Exception as exc:
            logger.error("Failed to store episode in memory: %s", exc)
            return None

    def recall_similar(
        self,
        *,
        city: str | None = None,
        country: str | None = None,
        limit: int = 5,
    ) -> list[dict[str, Any]]:
        """
        Recall past episodes similar to the given query parameters.

        Parameters
        ----------
        city : str | None
            Filter by scenario city.
        country : str | None
            Filter by scenario country.
        limit : int
            Maximum number of episodes to return.

        Returns
        -------
        list of episode summary dicts.
        """
        try:
            conditions_sql: list[str] = []
            params: list[Any] = []

            if city:
                conditions_sql.append("scenario_city LIKE ?")
                params.append(f"%{city}%")
            if country:
                conditions_sql.append("scenario_country LIKE ?")
                params.append(f"%{country}%")

            where_clause = f"WHERE {' OR '.join(conditions_sql)}" if conditions_sql else ""

            with sqlite3.connect(str(self.db_path)) as conn:
                conn.row_factory = sqlite3.Row
                cursor = conn.execute(
                    f"""
                    SELECT id, timestamp, run_ref, scenario_city, scenario_country,
                           pipeline_status, investment_recommendation, consensus_reached,
                           risk_flags, conditions, summary
                    FROM workflow_episodes
                    {where_clause}
                    ORDER BY timestamp DESC
                    LIMIT ?
                    """,
                    (*params, limit),
                )
                episodes = []
                for row in cursor:
                    episodes.append({
                        "episode_id": row["id"],
                        "timestamp": row["timestamp"],
                        "run_ref": row["run_ref"],
                        "scenario_city": row["scenario_city"],
                        "scenario_country": row["scenario_country"],
                        "pipeline_status": row["pipeline_status"],
                        "investment_recommendation": row["investment_recommendation"],
                        "consensus_reached": bool(row["consensus_reached"]),
                        "risk_flags": json.loads(row["risk_flags"] or "[]"),
                        "conditions": json.loads(row["conditions"] or "[]"),
                        "summary": row["summary"],
                    })
                return episodes

        except Exception as exc:
            logger.error("Failed to recall episodes: %s", exc)
            return []

    def recall_recent(self, limit: int = 3) -> list[dict[str, Any]]:
        """Recall the most recent episodes regardless of scenario."""
        return self.recall_similar(limit=limit)

    def format_memory_context(
        self,
        *,
        city: str | None = None,
        country: str | None = None,
        limit: int = 3,
    ) -> str:
        """Format recalled episodes as a plain-text block for agent prompt injection."""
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
        """Retrieve the full serialized state for a specific episode."""
        try:
            with sqlite3.connect(str(self.db_path)) as conn:
                cursor = conn.execute(
                    "SELECT full_state_json FROM workflow_episodes WHERE id = ?",
                    (episode_id,),
                )
                row = cursor.fetchone()
                if row and row[0]:
                    return json.loads(row[0])
                return None
        except Exception as exc:
            logger.error("Failed to get episode %d: %s", episode_id, exc)
            return None


    def store_field_feedback(self, feedback: dict[str, Any]) -> int | None:
        """
        Store field-verification feedback for a task generated by the tribunal.

        Parameters
        ----------
        feedback : dict
            Keys: run_ref, task_index, target, coordinates, verified,
                  actual_gdv_local, notes, reward_signal, submitted_by
        """
        try:
            with sqlite3.connect(str(self.db_path)) as conn:
                cursor = conn.execute(
                    """
                    INSERT INTO field_feedback
                    (timestamp, run_ref, task_index, target, coordinates,
                     verified, actual_gdv_local, notes, reward_signal, submitted_by)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        datetime.now(UTC).isoformat(),
                        str(feedback.get("run_ref", "")),
                        int(feedback.get("task_index", 0)),
                        str(feedback.get("target", "")),
                        str(feedback.get("coordinates", "")),
                        int(bool(feedback.get("verified", False))),
                        feedback.get("actual_gdv_local"),
                        str(feedback.get("notes", "")),
                        float(feedback.get("reward_signal", 0.0)),
                        str(feedback.get("submitted_by", "analyst")),
                    ),
                )
                conn.commit()
                fid = cursor.lastrowid
                logger.info(
                    "Field feedback #%d stored | run=%s task=%s verified=%s reward=%.2f",
                    fid, feedback.get("run_ref"), feedback.get("task_index"),
                    feedback.get("verified"), feedback.get("reward_signal", 0.0),
                )
                return fid
        except Exception as exc:
            logger.error("Failed to store field feedback: %s", exc)
            return None

    def get_feedback_for_run(self, run_ref: str) -> list[dict[str, Any]]:
        """Return all field feedback entries for a given run."""
        try:
            with sqlite3.connect(str(self.db_path)) as conn:
                conn.row_factory = sqlite3.Row
                cursor = conn.execute(
                    """
                    SELECT id, timestamp, run_ref, task_index, target, coordinates,
                           verified, actual_gdv_local, notes, reward_signal, submitted_by
                    FROM field_feedback
                    WHERE run_ref = ?
                    ORDER BY task_index ASC
                    """,
                    (run_ref,),
                )
                return [dict(row) for row in cursor]
        except Exception as exc:
            logger.error("Failed to get feedback for run %s: %s", run_ref, exc)
            return []

    def compute_landintel_accuracy(self, geography: str | None = None) -> float:
        """
        Compute the fraction of field-verified tasks that confirmed supplier existence.
        Optionally filtered by geography substring match on coordinates / target.
        """
        try:
            with sqlite3.connect(str(self.db_path)) as conn:
                if geography:
                    cursor = conn.execute(
                        """
                        SELECT COUNT(*) as total, SUM(verified) as confirmed
                        FROM field_feedback
                        WHERE target LIKE ? OR coordinates LIKE ?
                        """,
                        (f"%{geography}%", f"%{geography}%"),
                    )
                else:
                    cursor = conn.execute(
                        "SELECT COUNT(*) as total, SUM(verified) as confirmed FROM field_feedback"
                    )
                row = cursor.fetchone()
                total = row[0] or 0
                confirmed = row[1] or 0
                return round(confirmed / max(total, 1), 4)
        except Exception as exc:
            logger.error("Failed to compute LandIntel accuracy: %s", exc)
            return 0.0


# Module-level singleton for convenience
_memory_instance: MemoryBackend | None = None


def _resolve_backend_name() -> str:
    """TD-002 — backend selector. Defaults to `sqlite` for local PoC.

    Set ``REOS_MEMORY_BACKEND=postgres`` plus ``REOS_POSTGRES_DSN`` /
    ``DATABASE_URL`` to opt into the multi-analyst Postgres adapter.
    """
    raw = (os.getenv("REOS_MEMORY_BACKEND", "sqlite") or "sqlite").strip().lower()
    if raw in {"", "sqlite", "local"}:
        return "sqlite"
    if raw in {"postgres", "postgresql", "pg"}:
        return "postgres"
    logger.warning(
        "Unknown REOS_MEMORY_BACKEND=%s — falling back to sqlite.", raw,
    )
    return "sqlite"


def get_memory_manager() -> MemoryBackend:
    """Get or create the singleton memory manager.

    Returns the SQLite manager by default, or the Postgres adapter when
    ``REOS_MEMORY_BACKEND=postgres``. The Postgres path falls back to
    SQLite if the optional `psycopg` package or DSN is unavailable, so
    the application never crashes on a misconfigured production env.
    """
    global _memory_instance
    if _memory_instance is not None:
        return _memory_instance
    backend = _resolve_backend_name()
    if backend == "postgres":
        try:
            from src.agentic_layer.graph.memory_postgres import PostgresAgenticMemory
            _memory_instance = PostgresAgenticMemory()
            logger.info("Agentic memory routed to Postgres backend (TD-002).")
            return _memory_instance
        except Exception as exc:
            logger.warning(
                "Postgres memory backend unavailable (%s) — falling back to SQLite.",
                exc,
            )
    _memory_instance = AgenticMemoryManager()
    return _memory_instance


def reset_memory_manager() -> None:
    """Test hook — drop the cached singleton so the next call re-resolves."""
    global _memory_instance
    _memory_instance = None
