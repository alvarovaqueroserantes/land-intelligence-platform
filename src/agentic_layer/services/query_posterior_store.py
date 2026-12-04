"""QueryPosteriorStore + ThompsonSampler — Phase 8 (G-13) active learning.

Beta-Bernoulli posteriors over `(geography, asset_class, provider,
query_pattern)` tuples. The meta-tool job updates these from
`field_feedback` rows; the `DiscoveryPlanService` calls
`ThompsonSampler.score_query()` at plan time to bias query selection toward
historically-verified patterns.

Cold start: when no posterior exists for a tuple, the prior is `Beta(1, 1)`
(Uniform). A Thompson draw from Uniform(0, 1) gives a roughly-neutral score,
preserving the deterministic plan order until the loop has data.

Reference: docs-vault:docs/08-knowledge/wtb/improvement-plan/2026-05-09_sitescout-improvement-plan.md §8 G-13,
docs-vault:docs/08-knowledge/wtb/improvement-plan/2026-05-09_sitescout-implementation-phases.md §11.
"""
from __future__ import annotations

import random
import sqlite3
import threading
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Protocol

from src.agentic_layer.schemas.feedback import (
    QueryPosterior,
    make_posterior_key,
    utc_now,
)


# ---------------------------------------------------------------------------
# Protocol
# ---------------------------------------------------------------------------


class QueryPosteriorStore(Protocol):
    """The typed contract for any backend (SQLite now, Postgres future)."""

    backend: str

    def upsert(
        self,
        *,
        geography: str | None,
        asset_class: str | None,
        provider: str | None,
        query_pattern: str,
        success_delta: int,
        total_delta: int,
    ) -> QueryPosterior: ...

    def get(
        self,
        *,
        geography: str | None,
        asset_class: str | None,
        provider: str | None,
        query_pattern: str,
    ) -> QueryPosterior | None: ...

    def list_for_geography(
        self,
        *,
        geography: str | None = None,
        asset_class: str | None = None,
    ) -> list[QueryPosterior]: ...

    def posterior_count(self) -> int: ...


# ---------------------------------------------------------------------------
# SQLite adapter — co-located with `cache/agentic_memory.db` for atomicity
# ---------------------------------------------------------------------------


class SQLiteQueryPosteriorStore:
    """SQLite-backed posterior store. Default lives in the same database as
    `field_feedback` so the meta-tool job runs as one atomic transaction."""

    backend = "sqlite"
    _SCHEMA = """
    CREATE TABLE IF NOT EXISTS landintel_query_posteriors (
        geography          TEXT NOT NULL,
        asset_class TEXT NOT NULL,
        provider           TEXT NOT NULL,
        query_pattern      TEXT NOT NULL,
        successes          INTEGER NOT NULL DEFAULT 0,
        total              INTEGER NOT NULL DEFAULT 0,
        last_updated_at    TEXT,
        PRIMARY KEY (geography, asset_class, provider, query_pattern)
    )
    """

    def __init__(self, *, db_path: Path | str) -> None:
        self._db_path = Path(db_path)
        self._lock = threading.RLock()
        self._db_path.parent.mkdir(parents=True, exist_ok=True)
        with sqlite3.connect(str(self._db_path)) as conn:
            conn.execute(self._SCHEMA)
            conn.commit()

    @property
    def db_path(self) -> Path:
        return self._db_path

    # ------------------------------------------------------------------
    # Protocol surface
    # ------------------------------------------------------------------

    def upsert(
        self,
        *,
        geography: str | None,
        asset_class: str | None,
        provider: str | None,
        query_pattern: str,
        success_delta: int,
        total_delta: int,
    ) -> QueryPosterior:
        if not query_pattern.strip():
            raise ValueError("query_pattern must be non-empty")
        if total_delta < 0 or success_delta < 0:
            raise ValueError("deltas must be non-negative")
        if success_delta > total_delta:
            raise ValueError("success_delta cannot exceed total_delta")

        key = make_posterior_key(
            geography=geography,
            asset_class=asset_class,
            provider=provider,
            query_pattern=query_pattern,
        )
        now_iso = utc_now().isoformat()
        with self._lock, sqlite3.connect(str(self._db_path)) as conn:
            conn.row_factory = sqlite3.Row
            existing = conn.execute(
                """
                SELECT successes, total FROM landintel_query_posteriors
                WHERE geography = ? AND asset_class = ? AND provider = ? AND query_pattern = ?
                """,
                key,
            ).fetchone()
            if existing is None:
                conn.execute(
                    """
                    INSERT INTO landintel_query_posteriors
                    (geography, asset_class, provider, query_pattern, successes, total, last_updated_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    (*key, int(success_delta), int(total_delta), now_iso),
                )
                successes, total = success_delta, total_delta
            else:
                successes = int(existing["successes"]) + int(success_delta)
                total = int(existing["total"]) + int(total_delta)
                conn.execute(
                    """
                    UPDATE landintel_query_posteriors
                    SET successes = ?, total = ?, last_updated_at = ?
                    WHERE geography = ? AND asset_class = ? AND provider = ? AND query_pattern = ?
                    """,
                    (successes, total, now_iso, *key),
                )
            conn.commit()

        return QueryPosterior(
            geography=key[0],
            asset_class=key[1],
            provider=key[2],
            query_pattern=key[3],
            successes=successes,
            total=total,
            last_updated_at=datetime.fromisoformat(now_iso),
        )

    def get(
        self,
        *,
        geography: str | None,
        asset_class: str | None,
        provider: str | None,
        query_pattern: str,
    ) -> QueryPosterior | None:
        key = make_posterior_key(
            geography=geography,
            asset_class=asset_class,
            provider=provider,
            query_pattern=query_pattern,
        )
        with self._lock, sqlite3.connect(str(self._db_path)) as conn:
            conn.row_factory = sqlite3.Row
            row = conn.execute(
                """
                SELECT geography, asset_class, provider, query_pattern,
                       successes, total, last_updated_at
                FROM landintel_query_posteriors
                WHERE geography = ? AND asset_class = ? AND provider = ? AND query_pattern = ?
                """,
                key,
            ).fetchone()
        return self._row_to_posterior(row) if row else None

    def list_for_geography(
        self,
        *,
        geography: str | None = None,
        asset_class: str | None = None,
    ) -> list[QueryPosterior]:
        with self._lock, sqlite3.connect(str(self._db_path)) as conn:
            conn.row_factory = sqlite3.Row
            sql = (
                "SELECT geography, asset_class, provider, query_pattern, "
                "successes, total, last_updated_at FROM landintel_query_posteriors"
            )
            clauses: list[str] = []
            params: list[Any] = []
            if geography:
                clauses.append("geography = ?")
                params.append((geography or "GLOBAL").strip().upper() or "GLOBAL")
            if asset_class:
                clauses.append("asset_class = ?")
                params.append((asset_class or "any").strip().lower() or "any")
            if clauses:
                sql += " WHERE " + " AND ".join(clauses)
            sql += " ORDER BY geography, asset_class, provider, query_pattern"
            rows = conn.execute(sql, tuple(params)).fetchall()
        return [self._row_to_posterior(row) for row in rows]

    def posterior_count(self) -> int:
        with self._lock, sqlite3.connect(str(self._db_path)) as conn:
            row = conn.execute("SELECT COUNT(*) FROM landintel_query_posteriors").fetchone()
        return int(row[0] or 0)

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _row_to_posterior(row: sqlite3.Row) -> QueryPosterior:
        return QueryPosterior(
            geography=row["geography"],
            asset_class=row["asset_class"],
            provider=row["provider"],
            query_pattern=row["query_pattern"],
            successes=int(row["successes"]),
            total=int(row["total"]),
            last_updated_at=(
                datetime.fromisoformat(row["last_updated_at"])
                if row["last_updated_at"]
                else None
            ),
        )


# ---------------------------------------------------------------------------
# ThompsonSampler — pure logic, decoupled from any backend
# ---------------------------------------------------------------------------


class ThompsonSampler:
    """Beta-Bernoulli Thompson Sampling over `QueryPosterior` records.

    Stateless: the sampler reads from a `QueryPosteriorStore` and draws
    samples per query. Use a fixed `seed` for deterministic test output.

    Cold start: missing posteriors fall through to `Beta(1, 1)` (Uniform).
    """

    def __init__(
        self,
        *,
        store: QueryPosteriorStore,
        seed: int | None = None,
    ) -> None:
        self._store = store
        self._rng = random.Random(seed)

    @property
    def store(self) -> QueryPosteriorStore:
        return self._store

    def score_query(
        self,
        *,
        geography: str | None,
        asset_class: str | None,
        provider: str | None,
        query_pattern: str,
    ) -> tuple[float, QueryPosterior]:
        """Return `(thompson_sample, posterior)` for one query.

        The posterior returned is the *cold-start* `Beta(1, 1)` if no
        record exists in the store — callers can persist it back if they
        want to seed the table.
        """
        existing = self._store.get(
            geography=geography,
            asset_class=asset_class,
            provider=provider,
            query_pattern=query_pattern,
        )
        posterior = existing or QueryPosterior(
            geography=(geography or "GLOBAL").strip().upper() or "GLOBAL",
            asset_class=(asset_class or "any").strip().lower() or "any",
            provider=(provider or "any").strip().lower() or "any",
            query_pattern=query_pattern.strip().lower(),
            successes=0,
            total=0,
        )
        sample = self._rng.betavariate(posterior.beta_alpha(), posterior.beta_beta())
        return round(float(sample), 4), posterior

    def rank_queries(
        self,
        queries: list[str],
        *,
        geography: str | None,
        asset_class: str | None,
        provider: str | None = None,
    ) -> list[dict[str, Any]]:
        """Score every query, then return them in descending sample order.

        Each output entry carries `query`, `thompson_sample`, `posterior_mean`,
        `successes`, `total`, and a `cold_start: bool` flag. The agent embeds
        these in `discovery_plan.targets[*].query_active_learning_weights`.
        """
        scored: list[dict[str, Any]] = []
        for query in queries:
            cleaned = (query or "").strip()
            if not cleaned:
                continue
            sample, posterior = self.score_query(
                geography=geography,
                asset_class=asset_class,
                provider=provider,
                query_pattern=cleaned,
            )
            scored.append(
                {
                    "query": cleaned,
                    "thompson_sample": sample,
                    "posterior_mean": posterior.posterior_mean(),
                    "successes": posterior.successes,
                    "total": posterior.total,
                    "cold_start": posterior.total == 0,
                }
            )
        scored.sort(key=lambda entry: entry["thompson_sample"], reverse=True)
        return scored
