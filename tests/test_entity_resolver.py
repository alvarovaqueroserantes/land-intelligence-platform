"""Phase 15 (G-22) — EntityResolver + EntityOverrideStore unit tests.

Locks the documented hierarchical resolution order (override → deterministic
→ embedding → LLM → fresh), the BrightData-style cosine threshold (default
0.85), the persistent override store contract, the resolver telemetry
counters, the defensive fall-through to the deterministic floor on every
exception path, and the offline-default behaviour (no adapters wired →
behaves identically to Phase 7).

Reference: docs-vault:docs/08-knowledge/wtb/improvement-plan/2026-05-09_sitescout-improvement-plan.md §8 G-22,
docs-vault:docs/08-knowledge/wtb/improvement-plan/2026-05-09_sitescout-implementation-phases.md §18.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from src.agentic_layer.schemas.knowledge_graph import KGEntity, derive_entity_id
from src.agentic_layer.services.entity_resolver import (
    ALL_RESOLUTION_METHODS,
    DEFAULT_COSINE_THRESHOLD,
    METHOD_DEGRADED,
    METHOD_DETERMINISTIC,
    METHOD_EMBEDDING,
    METHOD_FRESH,
    METHOD_LLM,
    METHOD_OVERRIDE,
    EntityOverride,
    EntityOverrideStore,
    EntityResolver,
)
from src.agentic_layer.services.kg_store import KGStore


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_store(tmp_path: Path) -> KGStore:
    return KGStore(store_path=tmp_path / "kg_v1.json")


def _seed_entity(
    store: KGStore,
    *,
    canonical_name: str,
    country: str,
    run_ref: str = "seed-run",
) -> KGEntity:
    entity = KGEntity(
        entity_id=derive_entity_id(country_iso2=country, canonical_name=canonical_name),
        canonical_name=canonical_name,
        entity_type="company",
        country_iso2=country,
    )
    return store.upsert_entity(entity, run_ref=run_ref)


# ---------------------------------------------------------------------------
# Documented constants
# ---------------------------------------------------------------------------


def test_all_resolution_methods_documented() -> None:
    assert set(ALL_RESOLUTION_METHODS) == {
        "override",
        "deterministic",
        "embedding",
        "llm",
        "fresh",
        "degraded",
    }


def test_default_cosine_threshold_is_0_85() -> None:
    """Documented Phase-15 default."""
    assert DEFAULT_COSINE_THRESHOLD == 0.85


# ---------------------------------------------------------------------------
# Level 1 — deterministic floor
# ---------------------------------------------------------------------------


def test_deterministic_floor_returns_stable_id_first_time(tmp_path: Path) -> None:
    """First-time resolution: no override, no KG hit → fresh deterministic id."""
    store = _make_store(tmp_path)
    resolver = EntityResolver(kg_store=store)
    result = resolver.resolve(canonical_name="PeerC Plantation", country_iso2="MY")
    assert result.method == METHOD_FRESH
    assert result.entity_id == derive_entity_id(
        country_iso2="MY", canonical_name="PeerC Plantation"
    )
    assert result.confidence == 1.0


def test_deterministic_floor_hits_existing_entity(tmp_path: Path) -> None:
    """Same `(country, normalized_name)` across runs → same entity_id."""
    store = _make_store(tmp_path)
    _seed_entity(store, canonical_name="PeerC Plantation Berhad", country="MY")
    resolver = EntityResolver(kg_store=store)
    result = resolver.resolve(
        canonical_name="PeerC Plantation Berhad", country_iso2="MY"
    )
    assert result.method == METHOD_DETERMINISTIC
    assert result.entity_id == derive_entity_id(
        country_iso2="MY", canonical_name="PeerC Plantation Berhad"
    )


def test_two_runs_same_name_resolve_to_same_id(tmp_path: Path) -> None:
    """G-22.1 acceptance: two runs in the same geography that mention the
    same company produce a single `entity_id`."""
    store = _make_store(tmp_path)
    resolver = EntityResolver(kg_store=store)
    first = resolver.resolve(canonical_name="Peer B Holdings", country_iso2="MY")
    # Simulate the upsert that would follow a real run.
    _seed_entity(store, canonical_name="Peer B Holdings", country="MY", run_ref="run-1")
    second = resolver.resolve(canonical_name="Peer B Holdings", country_iso2="MY")
    assert first.entity_id == second.entity_id
    assert second.method == METHOD_DETERMINISTIC


def test_disabled_resolver_uses_deterministic_floor(tmp_path: Path) -> None:
    store = _make_store(tmp_path)
    resolver = EntityResolver(kg_store=store, enabled=False)
    result = resolver.resolve(canonical_name="ACME Prime Land", country_iso2="MY")
    assert result.method == METHOD_DETERMINISTIC
    assert "disabled" in result.notes.lower()


def test_empty_name_falls_back_to_deterministic(tmp_path: Path) -> None:
    store = _make_store(tmp_path)
    resolver = EntityResolver(kg_store=store)
    result = resolver.resolve(canonical_name="", country_iso2="MY")
    assert result.method == METHOD_DETERMINISTIC


# ---------------------------------------------------------------------------
# Level 0 — operator override
# ---------------------------------------------------------------------------


def test_override_outranks_deterministic(tmp_path: Path) -> None:
    """G-22.2 acceptance: manual override is supported via the Decision
    Room. The override is consulted FIRST; deterministic / embedding /
    LLM layers don't run when an override exists."""
    store = _make_store(tmp_path)
    override_store = EntityOverrideStore(path=tmp_path / "overrides.json")
    override_store.upsert(
        country_iso2="MY",
        query_name="Peer B Holdings",
        target_entity_id="ent-ecoworld-canonical",
        operator="alvaro",
        reason="same as Eco World Development",
    )
    resolver = EntityResolver(kg_store=store, override_store=override_store)
    result = resolver.resolve(canonical_name="Peer B Holdings", country_iso2="MY")
    assert result.method == METHOD_OVERRIDE
    assert result.entity_id == "ent-ecoworld-canonical"
    assert "alvaro" in result.notes


def test_override_persists_across_resolver_instances(tmp_path: Path) -> None:
    """The override store is on-disk; a second resolver constructed with
    a fresh store-instance pointed at the same path sees the same overrides."""
    override_path = tmp_path / "overrides.json"
    store = _make_store(tmp_path)

    override_store_1 = EntityOverrideStore(path=override_path)
    override_store_1.upsert(
        country_iso2="MY",
        query_name="Peer B Holdings",
        target_entity_id="ent-ecoworld-canonical",
        operator="alvaro",
        reason="merge directive",
    )

    # New process: fresh resolver + fresh store instance at the same path.
    override_store_2 = EntityOverrideStore(path=override_path)
    resolver = EntityResolver(kg_store=store, override_store=override_store_2)
    result = resolver.resolve(canonical_name="Peer B Holdings", country_iso2="MY")
    assert result.method == METHOD_OVERRIDE
    assert result.entity_id == "ent-ecoworld-canonical"


def test_override_does_not_match_other_geography(tmp_path: Path) -> None:
    """Overrides are scoped by `country_iso2` — an override in MY does
    not affect a query in SG."""
    store = _make_store(tmp_path)
    override_store = EntityOverrideStore(path=tmp_path / "overrides.json")
    override_store.upsert(
        country_iso2="MY",
        query_name="Peer B Holdings",
        target_entity_id="ent-ecoworld-canonical",
        operator="alvaro",
        reason="",
    )
    resolver = EntityResolver(kg_store=store, override_store=override_store)
    result = resolver.resolve(canonical_name="Peer B Holdings", country_iso2="SG")
    # Wrong country → no override → falls through.
    assert result.method != METHOD_OVERRIDE


def test_override_does_not_match_different_normalization(tmp_path: Path) -> None:
    """Overrides are keyed by the normalized name. Caller-supplied raw
    name must normalize to the same key as the override's stored
    `normalized_query_name`."""
    store = _make_store(tmp_path)
    override_store = EntityOverrideStore(path=tmp_path / "overrides.json")
    override_store.upsert(
        country_iso2="MY",
        query_name="Peer B Holdings Berhad",  # normalizes to "peerj holdings"
        target_entity_id="ent-ecoworld",
        operator="alvaro",
        reason="",
    )
    resolver = EntityResolver(kg_store=store, override_store=override_store)
    # "Peer B Holdings" also normalizes to "peerj holdings" → matches.
    result = resolver.resolve(canonical_name="Peer B Holdings", country_iso2="MY")
    assert result.method == METHOD_OVERRIDE
    assert result.entity_id == "ent-ecoworld"


# ---------------------------------------------------------------------------
# Levels 2/3 — embedding + LLM
# ---------------------------------------------------------------------------


class _StubEmbeddingProvider:
    name = "stub_embed"

    def __init__(self, *, embeddings: dict[str, list[float]]) -> None:
        self._embeddings = embeddings
        self.calls: list[str] = []

    def embed(self, *, text: str) -> list[float] | None:
        self.calls.append(text)
        return self._embeddings.get(text)


def test_embedding_match_returns_existing_entity(tmp_path: Path) -> None:
    """Level 2: deterministic miss + single high-cosine match → return
    the matched entity_id, not a fresh one."""
    store = _make_store(tmp_path)
    seeded = _seed_entity(
        store,
        canonical_name="PeerC Holdings Plantation Berhad",
        country="MY",
    )
    # Query name doesn't deterministically collide (different normalization).
    embed_provider = _StubEmbeddingProvider(
        embeddings={
            # Query embedding
            "peerc holdings plantations": [1.0, 0.0, 0.0],
            # Entity embedding (normalized)
            "peerc holdings plantation": [0.99, 0.01, 0.0],
        }
    )
    resolver = EntityResolver(
        kg_store=store,
        embedding_provider=embed_provider,
    )
    result = resolver.resolve(
        canonical_name="PeerC Holdings Plantations", country_iso2="MY"
    )
    assert result.method == METHOD_EMBEDDING
    assert result.entity_id == seeded.entity_id
    assert result.confidence >= DEFAULT_COSINE_THRESHOLD


def test_embedding_below_threshold_falls_through_to_fresh(tmp_path: Path) -> None:
    store = _make_store(tmp_path)
    _seed_entity(store, canonical_name="PeerC Plantation", country="MY")
    embed_provider = _StubEmbeddingProvider(
        embeddings={
            "peerc industries": [1.0, 0.0, 0.0],
            "peerc plantation": [0.0, 1.0, 0.0],  # orthogonal → 0.0
        }
    )
    resolver = EntityResolver(kg_store=store, embedding_provider=embed_provider)
    result = resolver.resolve(canonical_name="PeerC Industries", country_iso2="MY")
    assert result.method == METHOD_FRESH


def test_embedding_offline_default_falls_through_to_fresh(tmp_path: Path) -> None:
    """When the offline-default embedding provider returns None, Level 2
    is skipped and the resolver falls through to fresh."""
    store = _make_store(tmp_path)
    _seed_entity(store, canonical_name="PeerC Plantation", country="MY")
    resolver = EntityResolver(kg_store=store)  # offline default
    result = resolver.resolve(canonical_name="PeerC Plantations", country_iso2="MY")
    assert result.method == METHOD_FRESH


def test_llm_disambiguation_runs_on_multi_candidate(tmp_path: Path) -> None:
    """Level 3: 2+ candidates above the threshold → LLM tie-break."""
    store = _make_store(tmp_path)
    seeded_a = _seed_entity(store, canonical_name="PeerC Holdings Industries", country="MY")
    seeded_b = _seed_entity(store, canonical_name="PeerC Holdings Investments", country="MY")
    embed_provider = _StubEmbeddingProvider(
        embeddings={
            "peerc holdings intermediates": [1.0, 0.0, 0.0],
            "peerc holdings industries": [0.95, 0.05, 0.0],  # cosine ≈ 0.998
            "peerc holdings investments": [0.94, 0.05, 0.0],  # cosine ≈ 0.997
        }
    )
    resolver = EntityResolver(kg_store=store, embedding_provider=embed_provider)
    result = resolver.resolve(
        canonical_name="PeerC Holdings Intermediates", country_iso2="MY"
    )
    assert result.method == METHOD_LLM
    # Default `_HighestCosineDisambiguator` picks the higher-cosine one.
    assert result.entity_id == seeded_a.entity_id
    # Both candidates must appear in `candidate_matches`.
    assert set(result.candidate_matches) == {seeded_a.entity_id, seeded_b.entity_id}


def test_embedding_failure_returns_degraded(tmp_path: Path) -> None:
    """Defensive: a raise in the embedding path → degraded result with
    the deterministic floor as the entity_id, never a propagated exception."""
    store = _make_store(tmp_path)

    class _BoomEmbed:
        name = "boom"

        def embed(self, *, text: str):
            raise RuntimeError("provider down")

    resolver = EntityResolver(kg_store=store, embedding_provider=_BoomEmbed())
    result = resolver.resolve(canonical_name="ACME Prime Land", country_iso2="MY")
    assert result.method == METHOD_DEGRADED
    assert result.entity_id == derive_entity_id(
        country_iso2="MY", canonical_name="ACME Prime Land"
    )
    assert "provider down" in result.notes


# ---------------------------------------------------------------------------
# Telemetry
# ---------------------------------------------------------------------------


def test_telemetry_counts_per_method(tmp_path: Path) -> None:
    store = _make_store(tmp_path)
    override_store = EntityOverrideStore(path=tmp_path / "overrides.json")
    override_store.upsert(
        country_iso2="MY",
        query_name="Override Co",
        target_entity_id="ent-override",
        operator="alvaro",
        reason="",
    )
    resolver = EntityResolver(kg_store=store, override_store=override_store)
    resolver.resolve(canonical_name="Override Co", country_iso2="MY")  # override
    resolver.resolve(canonical_name="Fresh Co", country_iso2="MY")  # fresh
    telem = resolver.telemetry.to_dict()
    assert telem["resolutions"] == 2
    assert telem["method_counts"]["override"] == 1
    assert telem["method_counts"]["fresh"] == 1


# ---------------------------------------------------------------------------
# EntityOverrideStore
# ---------------------------------------------------------------------------


def test_override_store_upsert_persists_atomically(tmp_path: Path) -> None:
    path = tmp_path / "overrides.json"
    store = EntityOverrideStore(path=path)
    store.upsert(
        country_iso2="MY",
        query_name="Peer B Holdings",
        target_entity_id="ent-ecoworld",
        operator="alvaro",
        reason="merge directive",
    )
    assert path.exists()
    payload = json.loads(path.read_text(encoding="utf-8"))
    assert payload["overrides"][0]["target_entity_id"] == "ent-ecoworld"
    # No temp file left behind.
    leftovers = list(tmp_path.glob("kg_overrides_*"))
    assert leftovers == []


def test_override_store_overwrites_same_key(tmp_path: Path) -> None:
    """Upserting twice with the same `(country, normalized_name)` key
    replaces the prior entry rather than appending a duplicate."""
    store = EntityOverrideStore(path=tmp_path / "overrides.json")
    store.upsert(
        country_iso2="MY",
        query_name="Peer B Holdings",
        target_entity_id="ent-old",
        operator="alvaro",
        reason="",
    )
    store.upsert(
        country_iso2="MY",
        query_name="Peer B Holdings",
        target_entity_id="ent-new",
        operator="bob",
        reason="corrected",
    )
    assert len(store.all()) == 1
    assert store.all()[0].target_entity_id == "ent-new"
    assert store.all()[0].operator == "bob"


def test_override_store_remove(tmp_path: Path) -> None:
    store = EntityOverrideStore(path=tmp_path / "overrides.json")
    store.upsert(
        country_iso2="MY",
        query_name="X Co",
        target_entity_id="ent-x",
        operator="op",
        reason="",
    )
    assert store.remove(country_iso2="MY", query_name="X Co") is True
    assert store.remove(country_iso2="MY", query_name="X Co") is False
    assert store.all() == []


def test_override_store_skips_corrupt_file(tmp_path: Path) -> None:
    """A corrupt JSON file on disk should not crash the store ctor; the
    store loads as empty and the next upsert overwrites cleanly."""
    path = tmp_path / "overrides.json"
    path.write_text("not-json", encoding="utf-8")
    store = EntityOverrideStore(path=path)
    assert store.all() == []
    store.upsert(
        country_iso2="MY",
        query_name="X Co",
        target_entity_id="ent-x",
        operator="op",
        reason="",
    )
    assert len(store.all()) == 1


def test_override_store_rejects_empty_normalized_name(tmp_path: Path) -> None:
    store = EntityOverrideStore(path=tmp_path / "overrides.json")
    with pytest.raises(ValueError):
        store.upsert(
            country_iso2="MY",
            query_name="   ",  # normalizes to empty
            target_entity_id="ent-x",
            operator="op",
            reason="",
        )


def test_override_normalizes_country_iso2_case_insensitively(tmp_path: Path) -> None:
    store = EntityOverrideStore(path=tmp_path / "overrides.json")
    store.upsert(
        country_iso2="my",  # lower
        query_name="Peer B Holdings",
        target_entity_id="ent-ecoworld",
        operator="op",
        reason="",
    )
    # Read with upper.
    hit = store.get(country_iso2="MY", normalized_query_name="peerj holdings")
    assert hit is not None
    assert hit.target_entity_id == "ent-ecoworld"


def test_override_to_dict_has_documented_keys(tmp_path: Path) -> None:
    override = EntityOverride(
        country_iso2="MY",
        normalized_query_name="peerj holdings",
        target_entity_id="ent-ecoworld",
        operator="alvaro",
        reason="merge directive",
        created_at="2026-05-10T09:00:00+00:00",
    )
    payload = override.to_dict()
    for key in (
        "country_iso2",
        "normalized_query_name",
        "target_entity_id",
        "operator",
        "reason",
        "created_at",
    ):
        assert key in payload
