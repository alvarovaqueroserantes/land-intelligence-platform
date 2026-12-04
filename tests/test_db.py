"""Phase 1A — shared Postgres connection layer (offline-safe behavior)."""
from __future__ import annotations

import pytest

from src.runtime import db


def test_get_dsn_none_when_unset(monkeypatch: pytest.MonkeyPatch) -> None:
    for var in ("REOS_POSTGRES_DSN", "DATABASE_URL", "REOS_PGVECTOR_DSN"):
        monkeypatch.delenv(var, raising=False)
    assert db.get_dsn() is None
    assert db.is_available() is False


def test_get_dsn_precedence(monkeypatch: pytest.MonkeyPatch) -> None:
    for var in ("REOS_POSTGRES_DSN", "DATABASE_URL", "REOS_PGVECTOR_DSN"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("DATABASE_URL", "<REDACTED>h:5432/db2")
    assert db.get_dsn() == "<REDACTED>h:5432/db2"
    monkeypatch.setenv("REOS_POSTGRES_DSN", "<REDACTED>h:5432/db1")
    assert db.get_dsn() == "<REDACTED>h:5432/db1"  # first var wins
    assert db.is_available() is True


def test_connection_raises_without_dsn(monkeypatch: pytest.MonkeyPatch) -> None:
    for var in ("REOS_POSTGRES_DSN", "DATABASE_URL", "REOS_PGVECTOR_DSN"):
        monkeypatch.delenv(var, raising=False)
    with pytest.raises(RuntimeError):
        with db.connection():
            pass


def test_healthcheck_safe_without_dsn(monkeypatch: pytest.MonkeyPatch) -> None:
    for var in ("REOS_POSTGRES_DSN", "DATABASE_URL", "REOS_PGVECTOR_DSN"):
        monkeypatch.delenv(var, raising=False)
    result = db.healthcheck()
    assert result["available"] is False
    assert "reason" in result
