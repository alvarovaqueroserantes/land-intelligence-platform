"""Step 8 — Supply Chain KG cross-run accumulation tests (Roadmap 4.2).

Covers:

  1. JSON KGStore accumulates entities + edges across runs A and B,
     and the second run sees the first run's seeds via
     `get_hints_for_geography`.
  2. The new public `iter_entities_for_blocking` method behaves
     correctly on the JSON store (country + prefix + entity_type
     filter).
  3. EntityResolver uses the public method when present (verifies the
     resolver routes through the public surface, not the private
     `_entities` dict).
  4. PostgresKGStore (with stub psycopg connection) issues the expected
     SQL for upsert / get / blocking / hints.
  5. Backend selector (`REOS_KG_STORE=postgres`) wires `PostgresKGStore`
     when ready, falls back to JSON when not.
  6. `DiscoveryPlanService.seed_from_kg` returns a structured dossier
     with `seed_yield` non-zero after a prior run.
  7. Optional live-Postgres test (skipped unless `REOS_KG_DSN_TEST` is set).
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import pytest

from src.agentic_layer.schemas.knowledge_graph import (
    KGEdge,
    KGEntity,
    derive_edge_id,
    derive_entity_id,
)
from src.agentic_layer.services.kg_store import (
    KG_STORE_BACKENDS,
    KGStore,
    resolve_kg_backend,
)
from src.agentic_layer.services.kg_store_postgres import PostgresKGStore


# ── Helpers ─────────────────────────────────────────────────────────────────


def _entity(name: str, country: str, category: str | None = None, **overrides: Any) -> KGEntity:
    return KGEntity(
        entity_id=derive_entity_id(country_iso2=country, canonical_name=name),
        canonical_name=name,
        entity_type="company",
        country_iso2=country,
        asset_class=category,
        **overrides,
    )


def _edge(subject: KGEntity, predicate: str, obj: KGEntity, **overrides: Any) -> KGEdge:
    return KGEdge(
        edge_id=derive_edge_id(subject_id=subject.entity_id, predicate=predicate, object_id=obj.entity_id),
        subject_id=subject.entity_id,
        predicate=predicate,
        object_id=obj.entity_id,
        confidence=float(overrides.get("confidence", 0.6)),
        evidence_run_refs=list(overrides.get("evidence_run_refs", [])),
    )


# ── JSON KGStore — cross-run accumulation ──────────────────────────────────


def test_json_store_accumulates_entities_across_runs(tmp_path: Path):
    """Two consecutive runs in the same geography produce a single merged
    entity row whose `evidence_run_refs` carries both run IDs."""
    store = KGStore(store_path=tmp_path / "kg.json")
    surya = _entity("Surya Palm Mill", "MY", "residential_land", latitude=2.0, longitude=21.07366)
    pekan = _entity("Pekan Residential", "MY", "industrial_land")
    store.upsert_entity(surya, run_ref="run-A")
    store.upsert_entity(pekan, run_ref="run-A")
    edge_a = _edge(surya, "NEAR", pekan, evidence_run_refs=["run-A"])
    store.upsert_edge(edge_a, run_ref="run-A")

    assert store.entity_count() == 2
    assert store.edge_count() == 1

    # Run B observes the same competition relationship
    edge_b = _edge(surya, "NEAR", pekan, evidence_run_refs=["run-B"])
    store.upsert_edge(edge_b, run_ref="run-B")

    assert store.edge_count() == 1  # merged into the same edge row
    merged_edge = store.get_edges_for_entity(surya.entity_id)[0]
    assert "run-A" in (merged_edge.evidence_run_refs or [])
    assert "run-B" in (merged_edge.evidence_run_refs or [])


def test_json_store_hints_surface_for_second_run(tmp_path: Path):
    """`get_hints_for_geography` returns the prior run's entities sorted by
    related-run count desc."""
    store = KGStore(store_path=tmp_path / "kg.json")
    surya = _entity("Surya Palm Mill", "MY", "residential_land")
    pekan = _entity("Pekan Residential", "MY", "industrial_land")
    foreign = _entity("CityJ Bio", "TH", "residential_land")
    for e in (surya, pekan, foreign):
        store.upsert_entity(e, run_ref="run-A")
    store.upsert_edge(_edge(surya, "NEAR", pekan, evidence_run_refs=["run-A"]), run_ref="run-A")

    hints = store.get_hints_for_geography(country_iso2="MY")
    names = {h.canonical_name for h in hints}
    assert "Surya Palm Mill" in names
    assert "Pekan Residential" in names
    assert "CityJ Bio" not in names  # filtered by country

    # Add a second-run edge to the same pair → related_run_count grows
    store.upsert_edge(_edge(surya, "NEAR", pekan, evidence_run_refs=["run-B"]), run_ref="run-B")
    hints_after = store.get_hints_for_geography(country_iso2="MY", asset_class="residential_land")
    assert hints_after and hints_after[0].canonical_name == "Surya Palm Mill"
    assert hints_after[0].related_run_count >= 2


def test_json_store_iter_entities_for_blocking(tmp_path: Path):
    """The new public method honours the resolver's blocking semantics."""
    store = KGStore(store_path=tmp_path / "kg.json")
    surya = _entity("Surya Palm Mill", "MY")
    pekan = _entity("Pekan Residential", "MY")
    foreign = _entity("Surya Palm Mill", "TH")  # same name, different country
    for e in (surya, pekan, foreign):
        store.upsert_entity(e, run_ref="run-A")

    # Country MY + prefix "surya palm" should match surya only
    matches = store.iter_entities_for_blocking(country="MY", prefix="surya palm", entity_type="company")
    assert [e.country_iso2 for e in matches] == ["MY"]
    assert matches[0].canonical_name == "Surya Palm Mill"

    # Country TH variant
    th_matches = store.iter_entities_for_blocking(country="TH", prefix="surya palm", entity_type="company")
    assert len(th_matches) == 1 and th_matches[0].country_iso2 == "TH"

    # Empty prefix → no matches
    assert store.iter_entities_for_blocking(country="MY", prefix="", entity_type="company") == []


def test_entity_resolver_uses_public_blocking_method(tmp_path: Path, monkeypatch):
    """The resolver should call `iter_entities_for_blocking` when the store
    exposes it (i.e. the Step-8 public path), NOT the private `_entities` walk."""
    from src.agentic_layer.services.entity_resolver import EntityResolver

    store = KGStore(store_path=tmp_path / "kg.json")
    surya = _entity("Surya Palm Mill", "MY")
    store.upsert_entity(surya, run_ref="run-A")

    call_log: list[dict[str, Any]] = []
    original = store.iter_entities_for_blocking

    def _spy(*, country, prefix, entity_type):
        call_log.append({"country": country, "prefix": prefix, "entity_type": entity_type})
        return original(country=country, prefix=prefix, entity_type=entity_type)

    monkeypatch.setattr(store, "iter_entities_for_blocking", _spy)

    # Stub embedding provider — returns a deterministic non-empty vector so
    # the resolver activates Level 2 (embedding cosine match). Without this,
    # the resolver short-circuits in Level 1 (deterministic floor) and never
    # touches the blocking helper.
    class _StubEmbed:
        def embed(self, *, text: str) -> list[float]:
            return [float(len(text) % 7 + 1)] * 8

    resolver = EntityResolver(kg_store=store, embedding_provider=_StubEmbed(), enabled=True)

    # Trigger the embedding-match path by resolving a "new" canonical name
    # that shares the documented blocking key (same country + prefix).
    resolver.resolve(
        canonical_name="Surya Palm Refinery",  # different name, same prefix
        country_iso2="MY",
        entity_type="company",
    )
    assert call_log, "Resolver should call iter_entities_for_blocking"
    assert call_log[0]["country"] == "MY"
    assert call_log[0]["prefix"] == "surya palm"


# ── PostgresKGStore — stub-driven contract tests ───────────────────────────


class _StubCursor:
    def __init__(self, parent: "_StubConn") -> None:
        self._parent = parent
        self._next_rows: list[Any] | None = None
        self.rowcount = 0

    def execute(self, query: str, params: tuple[Any, ...] = ()) -> None:
        self._parent.statements.append((query, params))
        self._next_rows = self._parent.next_rows()
        if query.strip().lower().startswith("delete"):
            self.rowcount = self._parent.delete_rowcount

    def fetchone(self) -> Any:
        if self._next_rows is None:
            return None
        return self._next_rows[0] if self._next_rows else None

    def fetchall(self) -> list[Any]:
        return list(self._next_rows or [])

    def __enter__(self) -> "_StubCursor":
        return self

    def __exit__(self, *_: Any) -> bool:
        return False


class _StubConn:
    def __init__(self) -> None:
        self.statements: list[tuple[str, tuple[Any, ...]]] = []
        self._scripted: list[list[Any]] = []
        self.committed = False
        self.delete_rowcount = 0

    def queue(self, rows: list[Any]) -> None:
        self._scripted.append(rows)

    def next_rows(self) -> list[Any] | None:
        if not self._scripted:
            return None
        return self._scripted.pop(0)

    def cursor(self) -> _StubCursor:
        return _StubCursor(self)

    def commit(self) -> None:
        self.committed = True

    def __enter__(self) -> "_StubConn":
        return self

    def __exit__(self, *_: Any) -> bool:
        return False


def _pg_store(conn: _StubConn, **kwargs: Any) -> PostgresKGStore:
    return PostgresKGStore(
        connection_factory=lambda: conn,
        tenant_id=kwargs.pop("tenant_id", "test"),
        **kwargs,
    )


def test_pg_store_schema_init_issues_table_and_indexes():
    conn = _StubConn()
    store = _pg_store(conn)
    statements = [s for (s, _) in conn.statements]
    assert any("create table if not exists kg_entities" in s for s in statements)
    assert any("create table if not exists kg_edges" in s for s in statements)
    assert any("kg_entities_country_idx" in s for s in statements)
    assert any("kg_edges_subject_idx" in s for s in statements)
    assert store.is_ready()


def test_pg_store_construction_without_dsn_does_not_raise():
    store = PostgresKGStore(dsn=None, connection_factory=None, tenant_id="x", ensure_schema=False)
    assert store.is_ready() is False
    # All operations no-op when not ready
    assert store.upsert_entity(_entity("X", "MY"), run_ref="r") is not None
    assert store.get_entity("missing") is None
    assert store.get_edges_for_entity("missing") == []
    assert store.entity_count() == 0
    assert store.edge_count() == 0
    assert store.iter_entities_for_blocking(country="MY", prefix="x", entity_type="company") == []
    assert store.store_index_hash() == "sha256:not-ready"


def test_pg_store_upsert_entity_issues_upsert_sql_with_tenant_id():
    conn = _StubConn()
    store = _pg_store(conn)
    surya = _entity("Surya Palm Mill", "MY", "residential_land", latitude=2.0, longitude=21.07366)
    # The follow-up get_entity call returns the persisted row
    conn.queue([("ent-id-1", "Surya Palm Mill", "company", "MY", "residential_land",
                 None, None, 2.0, 21.07366, None, None, None, None,
                 [], [], "run-A", "run-A")])
    out = store.upsert_entity(surya, run_ref="run-A")
    assert out.canonical_name == "Surya Palm Mill"
    insert_calls = [
        (sql, params)
        for (sql, params) in conn.statements
        if "insert into kg_entities" in sql
    ]
    assert insert_calls, "Expected at least one entity UPSERT"
    sample_params = insert_calls[0][1]
    assert sample_params[0] == "test"  # tenant_id binding
    assert sample_params[2] == "Surya Palm Mill"


def test_pg_store_get_hints_for_geography_returns_kghint_records():
    conn = _StubConn()
    store = _pg_store(conn)
    # The hints SELECT uses a CTE that returns 7 columns
    conn.queue([
        ("e-1", "Surya Palm Mill", "company", "MY", "residential_land",
         ["NEAR"], [["run-A", "run-B"]]),
    ])
    hints = store.get_hints_for_geography(country_iso2="MY", asset_class="residential_land")
    assert len(hints) == 1
    h = hints[0]
    assert h.canonical_name == "Surya Palm Mill"
    assert h.country_iso2 == "MY"
    assert "NEAR" in h.related_predicates
    assert h.related_run_count == 2


def test_pg_store_iter_entities_for_blocking_issues_indexed_select():
    conn = _StubConn()
    store = _pg_store(conn)
    conn.queue([
        ("ent-1", "Surya Palm Mill", "company", "MY", "residential_land",
         None, None, None, None, None, None, None, None,
         [], [], None, None),
    ])
    matches = store.iter_entities_for_blocking(country="MY", prefix="surya palm", entity_type="company")
    assert len(matches) == 1
    select_stmts = [s for (s, _) in conn.statements if "select entity_id" in s and "lower(canonical_name) like" in s]
    assert select_stmts
    final = select_stmts[-1]
    assert "tenant_id = %s" in final
    assert "entity_type = %s" in final


def test_pg_store_iter_entities_for_blocking_short_circuit_on_empty_prefix():
    conn = _StubConn()
    store = _pg_store(conn)
    assert store.iter_entities_for_blocking(country="MY", prefix="", entity_type="company") == []


def test_pg_store_store_index_hash_changes_when_rows_change():
    conn = _StubConn()
    store = _pg_store(conn)
    conn.queue([("a",)])
    conn.queue([("e1",)])
    h1 = store.store_index_hash()
    conn.queue([("a",), ("b",)])
    conn.queue([("e1",), ("e2",)])
    h2 = store.store_index_hash()
    assert h1 != h2
    assert h1.startswith("sha256:") and h2.startswith("sha256:")


def test_pg_store_clear_tenant_deletes_both_tables():
    conn = _StubConn()
    store = _pg_store(conn)
    conn.delete_rowcount = 5
    deleted = store.clear_tenant()
    # Two DELETE statements (edges + entities) → 5+5 by stub's rowcount semantics
    assert deleted == 10


# ── Backend selector ───────────────────────────────────────────────────────


def test_kg_store_backends_constant_contains_both():
    assert "json" in KG_STORE_BACKENDS
    assert "postgres" in KG_STORE_BACKENDS


def test_resolve_kg_backend_default(monkeypatch):
    monkeypatch.delenv("REOS_KG_STORE", raising=False)
    assert resolve_kg_backend() == "json"


def test_resolve_kg_backend_honours_env(monkeypatch):
    monkeypatch.setenv("REOS_KG_STORE", "postgres")
    assert resolve_kg_backend() == "postgres"
    monkeypatch.setenv("REOS_KG_STORE", "milvus")  # unknown
    assert resolve_kg_backend() == "json"


def test_get_default_kg_store_falls_back_when_postgres_construction_fails(monkeypatch, tmp_path):
    """When REOS_KG_STORE=postgres but no DSN is configured, the singleton
    must fall back to the JSON store without raising."""
    import src.agentic_layer.services.kg_store as kg_store_module

    # Force JSON path to land at a tmp file (the singleton seeds inventory which we don't want here)
    monkeypatch.setattr(kg_store_module, "_DEFAULT_STORE", None)
    monkeypatch.setenv("REOS_KG_STORE", "postgres")
    for key in ("REOS_POSTGRES_DSN", "REOS_PGVECTOR_DSN", "DATABASE_URL"):
        monkeypatch.delenv(key, raising=False)
    # Skip the heavy inventory seed by short-circuiting the import
    import sys
    fake_module = type(sys)("fake_kg_inventory_seed")
    fake_module.seed_kg_from_inventory = lambda _store: {"upserted": 0}
    monkeypatch.setitem(sys.modules, "src.agentic_layer.services.kg_inventory_seed", fake_module)

    store = kg_store_module.get_default_kg_store()
    # Postgres construction should have failed → JSON fallback
    assert isinstance(store, KGStore)


# ── seed_from_kg + telemetry ───────────────────────────────────────────────


def test_seed_from_kg_returns_dossier_with_lat_lon_and_prior_runs(tmp_path: Path):
    from src.agentic_layer.services.discovery_plan_service import DiscoveryPlanService

    store = KGStore(store_path=tmp_path / "kg.json")
    surya = _entity("Surya Palm Mill", "MY", "residential_land", latitude=2.5, longitude=103.1, address_line="Jln Palm")
    pekan = _entity("Pekan Residential", "MY", "industrial_land")
    store.upsert_entity(surya, run_ref="run-A")
    store.upsert_entity(pekan, run_ref="run-A")
    store.upsert_edge(
        _edge(surya, "NEAR", pekan, evidence_run_refs=["run-A"]),
        run_ref="run-A",
    )

    class _FakeExtractor:
        kg_store = store
        def get_hints_for_geography(self, *, country_iso2, asset_class=None):
            return store.get_hints_for_geography(country_iso2=country_iso2, asset_class=asset_class)

    class _FakeAgent:
        graphrag_extractor = _FakeExtractor()

    svc = DiscoveryPlanService(agent=_FakeAgent())
    dossier = svc.seed_from_kg(country_iso2="MY")
    assert dossier["seed_yield"] >= 2
    surya_seed = next(s for s in dossier["seeds"] if s["canonical_name"] == "Surya Palm Mill")
    assert surya_seed["latitude"] == 2.5
    assert surya_seed["address_line"] == "Jln Palm"
    assert "run-A" in surya_seed["prior_run_refs"]


def test_seed_from_kg_returns_empty_when_no_kg_entities(tmp_path: Path):
    from src.agentic_layer.services.discovery_plan_service import DiscoveryPlanService

    store = KGStore(store_path=tmp_path / "kg.json")

    class _FakeExtractor:
        kg_store = store
        def get_hints_for_geography(self, *, country_iso2, asset_class=None):
            return []

    class _FakeAgent:
        graphrag_extractor = _FakeExtractor()

    svc = DiscoveryPlanService(agent=_FakeAgent())
    dossier = svc.seed_from_kg(country_iso2="MY")
    assert dossier["seed_yield"] == 0
    assert dossier["seeds"] == []


def test_seed_from_kg_handles_extractor_failure_gracefully(tmp_path: Path):
    """If the GraphRAG extractor or store raises, the service returns an
    empty dossier instead of propagating the exception."""
    from src.agentic_layer.services.discovery_plan_service import DiscoveryPlanService

    class _BoomExtractor:
        kg_store = None
        def get_hints_for_geography(self, *, country_iso2, asset_class=None):
            raise RuntimeError("kg down")

    class _FakeAgent:
        graphrag_extractor = _BoomExtractor()

    svc = DiscoveryPlanService(agent=_FakeAgent())
    dossier = svc.seed_from_kg(country_iso2="MY")
    assert dossier["seed_yield"] == 0


# ── Optional live Postgres test ────────────────────────────────────────────


_LIVE_DSN = os.getenv("REOS_KG_DSN_TEST")


@pytest.mark.skipif(
    not _LIVE_DSN,
    reason="Live KG Postgres test skipped (set REOS_KG_DSN_TEST to enable).",
)
def test_live_postgres_cross_run_roundtrip():
    """Optional end-to-end test against a real Postgres instance."""
    store = PostgresKGStore(dsn=_LIVE_DSN, tenant_id="pytest-live-kg")
    assert store.is_ready()
    store.clear_tenant()
    surya = _entity("Surya Palm Mill", "MY", "residential_land", latitude=2.0, longitude=21.07366)
    pekan = _entity("Pekan Residential", "MY", "industrial_land")
    store.upsert_entity(surya, run_ref="live-run-A")
    store.upsert_entity(pekan, run_ref="live-run-A")
    edge = _edge(surya, "NEAR", pekan, evidence_run_refs=["live-run-A"])
    store.upsert_edge(edge, run_ref="live-run-A")

    assert store.entity_count() == 2
    assert store.edge_count() == 1

    hints = store.get_hints_for_geography(country_iso2="MY")
    assert hints and any(h.canonical_name == "Surya Palm Mill" for h in hints)

    blocked = store.iter_entities_for_blocking(country="MY", prefix="surya palm", entity_type="company")
    assert any(e.canonical_name == "Surya Palm Mill" for e in blocked)

    store.clear_tenant()
