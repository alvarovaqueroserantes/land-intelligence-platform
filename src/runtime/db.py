"""Shared Postgres connection layer (Phase 1A — Postgres-everywhere, I-007).

Single source of the DSN + (optional) pooled connections, consumed by the
state stores and the migration tooling. Degrades safely: with no DSN configured
``is_available()`` is False and callers fall back to their file/SQLite path —
nothing here raises at import time.
"""
from __future__ import annotations

import contextlib
import logging
import os
from typing import Any, Iterator

logger = logging.getLogger(__name__)

_DSN_VARS = ("REOS_POSTGRES_DSN", "DATABASE_URL", "REOS_PGVECTOR_DSN")
_pool: Any = None  # None = not built; False = pool unavailable; else a pool


def get_dsn() -> str | None:
    """First non-empty of REOS_POSTGRES_DSN / DATABASE_URL / REOS_PGVECTOR_DSN."""
    for var in _DSN_VARS:
        value = os.getenv(var, "").strip()
        if value:
            return value
    return None


def is_available() -> bool:
    """True when a Postgres DSN is configured (does not open a connection)."""
    return get_dsn() is not None


def _get_pool():
    """Lazily build a psycopg_pool ConnectionPool if the package is installed."""
    global _pool
    if _pool is None:
        dsn = get_dsn()
        if not dsn:
            _pool = False
            return None
        try:
            from psycopg_pool import ConnectionPool

            _pool = ConnectionPool(
                dsn,
                min_size=1,
                max_size=int(os.getenv("REOS_PG_POOL_MAX", "10")),
                open=True,
                kwargs={"connect_timeout": int(os.getenv("REOS_PG_CONNECT_TIMEOUT", "10"))},
            )
        except Exception as exc:  # psycopg_pool absent → fall back to direct connect
            logger.debug("psycopg_pool unavailable (%s); using direct connections", exc)
            _pool = False
    return _pool or None


@contextlib.contextmanager
def connection() -> Iterator[Any]:
    """Yield a Postgres connection (pooled if available, else a fresh one)."""
    dsn = get_dsn()
    if not dsn:
        raise RuntimeError(
            "No Postgres DSN configured. Set REOS_POSTGRES_DSN (or DATABASE_URL). "
            "See docs/operations/postgres-everywhere.md."
        )
    pool = _get_pool()
    if pool is not None:
        with pool.connection() as conn:
            yield conn
        return
    import psycopg

    conn = psycopg.connect(dsn)
    try:
        yield conn
    finally:
        conn.close()


def healthcheck() -> dict[str, Any]:
    """Lightweight `SELECT 1` probe. Safe to call when no DSN is configured."""
    if not is_available():
        return {"available": False, "reason": "no DSN configured"}
    try:
        with connection() as conn:
            with conn.cursor() as cur:
                cur.execute("SELECT 1")
                cur.fetchone()
        return {"available": True}
    except Exception as exc:
        return {"available": False, "reason": str(exc)}
