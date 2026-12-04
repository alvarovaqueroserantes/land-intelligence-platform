"""TD-002 — Postgres agentic memory adapter tests.

The adapter is exercised with a stub `psycopg`-shaped connection so the
suite does not need a running Postgres. The tests focus on the contracts
that matter for production correctness:

  1. Backend selection (`REOS_MEMORY_BACKEND`) routes the singleton.
  2. SQLite fallback when Postgres init or query fails.
  3. SQL statements are issued for the operations the field-feedback API
     and tribunal supervisor call: episode insert, field feedback insert,
     `recall_similar`, `compute_landintel_accuracy`.
  4. Tenant scoping is applied — every write/read carries the tenant_id.
"""
from __future__ import annotations

from typing import Any

import pytest

from src.agentic_layer.graph import memory as memory_module
from src.agentic_layer.graph.memory_postgres import (
    PostgresAgenticMemory,
    _coerce_list,
    resolve_postgres_dsn,
)


# ---------------------------------------------------------------------------
# Stub psycopg connection
# ---------------------------------------------------------------------------


class _StubCursor:
    def __init__(self, parent: "_StubConnection") -> None:
        self._parent = parent
        self.last_query: str | None = None
        self.last_params: tuple[Any, ...] | None = None
        self._scripted: list[Any] | None = None

    def execute(self, query: str, params: tuple[Any, ...] = ()) -> None:
        self._parent.statements.append((query, params))
        self.last_query = query
        self.last_params = params
        # Resolve the next scripted result, if any.
        self._scripted = self._parent.next_results()

    def fetchone(self) -> Any:
        if self._scripted is None:
            return None
        return self._scripted[0] if self._scripted else None

    def fetchall(self) -> list[Any]:
        return list(self._scripted or [])

    def __enter__(self) -> "_StubCursor":
        return self

    def __exit__(self, *exc_info: Any) -> bool:
        return False


class _StubConnection:
    def __init__(self) -> None:
        self.statements: list[tuple[str, tuple[Any, ...]]] = []
        self.committed = False
        self._scripted_results: list[list[Any]] = []

    def queue_result(self, rows: list[Any]) -> None:
        self._scripted_results.append(rows)

    def next_results(self) -> list[Any] | None:
        if not self._scripted_results:
            return None
        return self._scripted_results.pop(0)

    def cursor(self) -> _StubCursor:
        return _StubCursor(self)

    def commit(self) -> None:
        self.committed = True

    def __enter__(self) -> "_StubConnection":
        return self

    def __exit__(self, *exc_info: Any) -> bool:
        return False


def _make_adapter() -> tuple[PostgresAgenticMemory, _StubConnection]:
    conn = _StubConnection()
    adapter = PostgresAgenticMemory(connection_factory=lambda: conn)
    return adapter, conn


# ---------------------------------------------------------------------------
# Backend selection
# ---------------------------------------------------------------------------


def test_resolve_postgres_dsn_reads_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("REOS_POSTGRES_DSN", "postgres://example/db")
    assert resolve_postgres_dsn() == "postgres://example/db"


def test_resolve_postgres_dsn_falls_back_to_database_url(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("REOS_POSTGRES_DSN", raising=False)
    monkeypatch.setenv("DATABASE_URL", "postgres://other/db")
    assert resolve_postgres_dsn() == "postgres://other/db"


def test_resolve_postgres_dsn_none_when_unset(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("REOS_POSTGRES_DSN", raising=False)
    monkeypatch.delenv("DATABASE_URL", raising=False)
    assert resolve_postgres_dsn() is None


def test_get_memory_manager_defaults_to_sqlite(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("REOS_MEMORY_BACKEND", raising=False)
    memory_module.reset_memory_manager()
    manager = memory_module.get_memory_manager()
    # SQLite manager exposes a `db_path` attribute the Postgres adapter does not.
    assert hasattr(manager, "db_path")


def test_get_memory_manager_falls_back_when_postgres_misconfigured(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """No DSN + postgres backend selected → silent fallback to SQLite."""
    monkeypatch.setenv("REOS_MEMORY_BACKEND", "postgres")
    monkeypatch.delenv("REOS_POSTGRES_DSN", raising=False)
    monkeypatch.delenv("DATABASE_URL", raising=False)
    memory_module.reset_memory_manager()
    manager = memory_module.get_memory_manager()
    # Fallback kept the application healthy by handing back the SQLite manager.
    assert hasattr(manager, "db_path")


def test_unknown_backend_name_falls_back_to_sqlite(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("REOS_MEMORY_BACKEND", "garbage_value")
    memory_module.reset_memory_manager()
    manager = memory_module.get_memory_manager()
    assert hasattr(manager, "db_path")


# ---------------------------------------------------------------------------
# Field feedback writes
# ---------------------------------------------------------------------------


def test_store_field_feedback_emits_insert_and_returns_id(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("REOS_TENANT_ID", "tenant-A")
    adapter, conn = _make_adapter()
    conn.queue_result([(42,)])  # returning id

    fid = adapter.store_field_feedback({
        "run_ref": "run-2026",
        "task_index": 3,
        "target": "Test Mill",
        "coordinates": "1.234,5.678",
        "verified": True,
        "actual_gdv_local": 12.5,
        "notes": "field-verified",
        "reward_signal": 1.0,
        "submitted_by": "analyst-1",
    })

    assert fid == 42
    assert conn.committed is True
    # First statement is schema init; the feedback insert is the second.
    feedback_stmt = next(
        (stmt for stmt in conn.statements if "insert into field_feedback" in stmt[0]),
        None,
    )
    assert feedback_stmt is not None
    params = feedback_stmt[1]
    assert params[0] == "tenant-A"  # tenant scoping applied
    assert params[4] == "run-2026"
    assert params[5] == 3
    assert params[6] == "Test Mill"
    assert params[8] is True  # verified


def test_get_feedback_for_run_filters_by_tenant(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("REOS_TENANT_ID", "tenant-B")
    adapter, conn = _make_adapter()
    conn.queue_result([
        (1, _AsIsoTimestamp("2026-05-14T10:00:00+00:00"), "run-A", 0,
         "Mill", "1,2", True, 10.0, "notes", 1.0, "analyst-1"),
    ])

    rows = adapter.get_feedback_for_run("run-A")

    assert len(rows) == 1
    assert rows[0]["task_index"] == 0
    assert rows[0]["verified"] is True
    select_stmt = next(
        (stmt for stmt in conn.statements if "from field_feedback" in stmt[0]),
        None,
    )
    assert select_stmt is not None
    assert select_stmt[1][0] == "tenant-B"
    assert select_stmt[1][1] == "run-A"


def test_compute_landintel_accuracy_returns_ratio(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("REOS_TENANT_ID", "tenant-C")
    adapter, conn = _make_adapter()
    conn.queue_result([(10, 7)])  # 7 of 10 verified

    accuracy = adapter.compute_landintel_accuracy()

    assert accuracy == 0.7
    accuracy_stmt = next(
        (stmt for stmt in conn.statements
         if "from field_feedback" in stmt[0] and "count(*)" in stmt[0]),
        None,
    )
    assert accuracy_stmt is not None
    assert accuracy_stmt[1][0] == "tenant-C"


def test_compute_landintel_accuracy_handles_empty(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    adapter, conn = _make_adapter()
    conn.queue_result([(0, None)])

    accuracy = adapter.compute_landintel_accuracy()

    # Zero feedbacks must not crash the division.
    assert accuracy == 0.0


# ---------------------------------------------------------------------------
# Episode writes
# ---------------------------------------------------------------------------


def test_store_episode_inserts_with_tenant_scope(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("REOS_TENANT_ID", "tenant-D")
    adapter, conn = _make_adapter()
    conn.queue_result([(99,)])

    episode_id = adapter.store_episode({
        "user_prompt": "Run the Region A scenario",
        "scenario_city": "Region A",
        "scenario_country": "MY",
        "pipeline_status": "completed",
        "investment_verdict": {
            "recommendation": "CONDITIONAL",
            "consensus_reached": True,
            "risk_flags": ["fx-volatility"],
            "conditions": ["secure-offtake"],
        },
        "agent_reports": {"debate_tribunal": {"status": "ok", "summary": "ok"}},
    })

    assert episode_id == 99
    episode_stmt = next(
        (stmt for stmt in conn.statements if "insert into workflow_episodes" in stmt[0]),
        None,
    )
    assert episode_stmt is not None
    params = episode_stmt[1]
    assert params[0] == "tenant-D"  # tenant_id
    assert params[5] == "Region A"  # scenario_city
    assert params[6] == "MY"  # scenario_country
    assert params[9] == "CONDITIONAL"  # investment_recommendation
    assert params[10] is True  # consensus_reached


def test_recall_similar_filters_by_tenant_and_city() -> None:
    adapter, conn = _make_adapter()
    conn.queue_result([
        (1, _AsIsoTimestamp("2026-05-14T10:00:00+00:00"),
         "run-A", "Region A", "MY", "completed", "PROCEED", True,
         ["fx"], [], "summary"),
    ])

    rows = adapter.recall_similar(city="Region A", limit=5)

    assert rows and rows[0]["scenario_city"] == "Region A"
    select_stmt = next(
        (stmt for stmt in conn.statements if "from workflow_episodes" in stmt[0]),
        None,
    )
    assert select_stmt is not None
    assert "scenario_city ilike" in select_stmt[0]
    # tenant + city pattern + limit
    assert len(select_stmt[1]) == 3


def test_format_memory_context_returns_empty_when_no_episodes() -> None:
    adapter, conn = _make_adapter()
    conn.queue_result([])  # empty recall

    assert adapter.format_memory_context() == ""


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def test_coerce_list_handles_native_list() -> None:
    assert _coerce_list(["a", "b"]) == ["a", "b"]


def test_coerce_list_decodes_json_string() -> None:
    assert _coerce_list('["x", "y"]') == ["x", "y"]


def test_coerce_list_returns_empty_for_none() -> None:
    assert _coerce_list(None) == []


def test_coerce_list_returns_empty_for_malformed_json() -> None:
    assert _coerce_list("{not json") == []


# ---------------------------------------------------------------------------
# Test helpers
# ---------------------------------------------------------------------------


class _AsIsoTimestamp:
    """Lets the adapter call `.isoformat()` on a mock timestamp value."""

    def __init__(self, iso: str) -> None:
        self._iso = iso

    def isoformat(self) -> str:
        return self._iso

    def __str__(self) -> str:
        return self._iso
