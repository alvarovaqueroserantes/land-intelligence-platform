"""Phase 15 (G-22) — Cross-run entity resolution.

Phase 7 (G-12) ships the deterministic floor: `derive_entity_id(country_iso2,
canonical_name)` produces a stable UUID5 so the same `(country, normalized
name)` pair across runs collides on the same entity. That handles ~80% of
cross-run merges but misses the cases that matter most operationally:

  • Different normalizations of the same company — "PeerC
    Property Berhad" vs. "PeerC Property" (typo / abbreviation /
    legal-suffix variation).
  • Different alias forms that the normalizer can't unify on its own —
    "EcoWorld Berhad" vs. "Eco World Development".

Phase 15 layers three additional resolution steps on top of the
deterministic floor, in the documented G-22 order:

  Level 0: **Operator override.** A persistent on-disk record from the
    Decision Room maps `(country, normalized_query_name) → target_entity_id`.
    If present, the resolver returns the target id immediately. Operator
    overrides are the system's escape hatch; they out-rank every other
    signal.

  Level 1: **Deterministic blocking.** `derive_entity_id` returns a stable
    id; if the KG already has an entity at that id, we resolved.

  Level 2: **Embedding cosine match.** When deterministic doesn't fire,
    the resolver pulls candidate entities from the KG (same country, same
    first-3-token normalized-name prefix — the documented "blocking"
    step), embeds the query, and returns the highest-cosine match if it
    crosses `cosine_threshold` (default 0.85).

  Level 3: **LLM disambiguation.** If 2+ candidates clear the cosine
    threshold, the resolver hands them to a `LLMDisambiguator` Protocol
    which picks one. Production: a small LLM prompt asking "are these
    the same company"; default: the highest-cosine match (deterministic
    tiebreak) so offline runs still produce a result.

  Level 4 (fallback): **Fresh entity.** Mint a fresh entity_id via the
    deterministic floor — the standard Phase-7 behavior.

The whole resolver is offline-by-default: no `EmbeddingProvider`, no
`LLMDisambiguator`, no override store all yield Level-1 (deterministic)
behavior, preserving every existing Phase-7 test.

Reference: docs-vault:docs/08-knowledge/wtb/improvement-plan/2026-05-09_sitescout-improvement-plan.md §8 G-22,
docs-vault:docs/08-knowledge/wtb/improvement-plan/2026-05-09_sitescout-implementation-phases.md §18.
"""
from __future__ import annotations

import json
import logging
import math
import os
import tempfile
import threading
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal, Protocol, runtime_checkable

from src.agentic_layer.schemas.knowledge_graph import (
    KGEntity,
    derive_entity_id,
    normalize_canonical_name,
)
from src.agentic_layer.services.kg_store import KGStoreInterface

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Documented resolution-method labels
# ---------------------------------------------------------------------------

METHOD_OVERRIDE: Literal["override"] = "override"
METHOD_DETERMINISTIC: Literal["deterministic"] = "deterministic"
METHOD_EMBEDDING: Literal["embedding"] = "embedding"
METHOD_LLM: Literal["llm"] = "llm"
METHOD_FRESH: Literal["fresh"] = "fresh"
METHOD_DEGRADED: Literal["degraded"] = "degraded"

ALL_RESOLUTION_METHODS: tuple[str, ...] = (
    METHOD_OVERRIDE,
    METHOD_DETERMINISTIC,
    METHOD_EMBEDDING,
    METHOD_LLM,
    METHOD_FRESH,
    METHOD_DEGRADED,
)

# Default cosine threshold for Level 2. Below this, the entity is treated
# as a new entity rather than a candidate match. Above this, the entity
# is either returned (Level 2, single match) or handed to the LLM
# (Level 3, multi-match).
DEFAULT_COSINE_THRESHOLD: float = 0.85


# ---------------------------------------------------------------------------
# Pluggable adapter Protocols
# ---------------------------------------------------------------------------


@runtime_checkable
class EmbeddingProvider(Protocol):
    """Adapter for producing a fixed-length vector from a normalized name.

    Production: any provider whose embeddings are stable across runs.
    Default: `_OfflineEmbeddingProvider` returns `None` everywhere so
    the resolver falls back to deterministic-only behavior.
    """

    name: str

    def embed(self, *, text: str) -> list[float] | None: ...


@runtime_checkable
class LLMDisambiguator(Protocol):
    """Adapter for tie-breaking when multiple cosine matches clear the
    threshold. Production: small LLM prompt. Default:
    `_HighestCosineDisambiguator` returns the candidate with the highest
    score so offline runs still produce a deterministic result.
    """

    name: str

    def disambiguate(
        self,
        *,
        query: dict[str, Any],
        candidates: list[tuple[KGEntity, float]],
    ) -> KGEntity: ...


# ---------------------------------------------------------------------------
# Offline-default adapters
# ---------------------------------------------------------------------------


class _OfflineEmbeddingProvider:
    """Returns `None` for every embed call.

    The resolver treats `None` as "no embedding available" and short-circuits
    Level 2; the run still gets a deterministic-only result without crashing.
    """

    name = "offline_default"

    def embed(self, *, text: str) -> list[float] | None:
        return None


class _HighestCosineDisambiguator:
    """Tie-breaks by returning the candidate with the highest cosine
    score. Deterministic: same inputs → same output across runs.
    Note: this is a *deterministic* disambiguator, not "no
    disambiguator." A real LLM adapter plugs in behind this Protocol
    when credentials are wired.
    """

    name = "highest_cosine"

    def disambiguate(
        self,
        *,
        query: dict[str, Any],
        candidates: list[tuple[KGEntity, float]],
    ) -> KGEntity:
        if not candidates:
            raise ValueError("disambiguate() requires at least one candidate")
        # Tie-break: highest cosine, then lexicographically smallest entity_id.
        ranked = sorted(candidates, key=lambda pair: (-pair[1], pair[0].entity_id))
        return ranked[0][0]


# ---------------------------------------------------------------------------
# Persistent operator-override store
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class EntityOverride:
    """One operator-supplied merge directive.

    Documented contract: `(country_iso2, normalized_query_name) →
    target_entity_id`. Mapping is one-way: querying the override store
    with a *query* name returns the *target* id. The same target id can
    appear multiple times (many-to-one merges); the same query name can
    only appear once per country (overrides are unique).
    """

    country_iso2: str
    normalized_query_name: str
    target_entity_id: str
    operator: str
    reason: str
    created_at: str  # ISO-8601 UTC

    def key(self) -> tuple[str, str]:
        return (self.country_iso2, self.normalized_query_name)

    def to_dict(self) -> dict[str, Any]:
        return {
            "country_iso2": self.country_iso2,
            "normalized_query_name": self.normalized_query_name,
            "target_entity_id": self.target_entity_id,
            "operator": self.operator,
            "reason": self.reason,
            "created_at": self.created_at,
        }


class EntityOverrideStore:
    """Append-only on-disk override store.

    Persists to `cache/kg_overrides/v1.json` by default. Atomic write via
    tmp-file + replace. Thread-safe via a single per-instance lock.
    """

    DEFAULT_FILENAME = Path("cache") / "kg_overrides" / "v1.json"

    def __init__(
        self,
        *,
        path: Path | None = None,
        repo_root: Path | None = None,
    ) -> None:
        if path is not None:
            self._path = Path(path)
        else:
            base = repo_root if repo_root is not None else Path.cwd()
            self._path = Path(base) / self.DEFAULT_FILENAME
        self._lock = threading.Lock()
        self._overrides: dict[tuple[str, str], EntityOverride] = {}
        self._load()

    @property
    def path(self) -> Path:
        return self._path

    def _load(self) -> None:
        if not self._path.exists():
            return
        try:
            raw = json.loads(self._path.read_text(encoding="utf-8"))
        except Exception as exc:
            logger.warning(
                "EntityOverrideStore: corrupt file at %s (%s); ignoring.", self._path, exc
            )
            return
        if not isinstance(raw, dict):
            return
        for record in raw.get("overrides", []):
            if not isinstance(record, dict):
                continue
            try:
                override = EntityOverride(
                    country_iso2=str(record["country_iso2"]).upper(),
                    normalized_query_name=str(record["normalized_query_name"]),
                    target_entity_id=str(record["target_entity_id"]),
                    operator=str(record.get("operator") or "unknown"),
                    reason=str(record.get("reason") or ""),
                    created_at=str(record.get("created_at") or ""),
                )
            except (KeyError, ValueError):
                continue
            self._overrides[override.key()] = override

    def _flush(self) -> None:
        self._path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "version": "1.0.0",
            "overrides": [o.to_dict() for o in self._overrides.values()],
        }
        # Atomic write — never leave a half-written file on disk.
        fd, tmp_path = tempfile.mkstemp(
            prefix="kg_overrides_", suffix=".json", dir=str(self._path.parent)
        )
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                json.dump(payload, fh, indent=2, sort_keys=True)
            os.replace(tmp_path, self._path)
        except Exception:
            try:
                os.unlink(tmp_path)
            except OSError:
                pass
            raise

    def get(
        self, *, country_iso2: str, normalized_query_name: str
    ) -> EntityOverride | None:
        key = (str(country_iso2 or "").upper(), str(normalized_query_name or "").lower())
        with self._lock:
            return self._overrides.get(key)

    def upsert(
        self,
        *,
        country_iso2: str,
        query_name: str,
        target_entity_id: str,
        operator: str,
        reason: str = "",
    ) -> EntityOverride:
        normalized = normalize_canonical_name(query_name)
        if not normalized:
            raise ValueError("query_name normalizes to empty; refusing to store override")
        override = EntityOverride(
            country_iso2=str(country_iso2 or "").upper(),
            normalized_query_name=normalized,
            target_entity_id=str(target_entity_id),
            operator=str(operator or "unknown"),
            reason=str(reason or ""),
            created_at=datetime.now(timezone.utc).isoformat(),
        )
        with self._lock:
            self._overrides[override.key()] = override
            self._flush()
        return override

    def remove(self, *, country_iso2: str, query_name: str) -> bool:
        normalized = normalize_canonical_name(query_name)
        key = (str(country_iso2 or "").upper(), normalized)
        with self._lock:
            if key not in self._overrides:
                return False
            del self._overrides[key]
            self._flush()
            return True

    def all(self) -> list[EntityOverride]:
        with self._lock:
            return list(self._overrides.values())


# ---------------------------------------------------------------------------
# Resolution result
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ResolutionResult:
    """Outcome of `EntityResolver.resolve(...)`.

    `entity_id` is what callers should use for the upsert. `method`
    records which level of the documented hierarchy produced this id, so
    operators reading per-resolution telemetry can answer "did Phase 15
    actually help, or did everything fall back to deterministic?"
    """

    entity_id: str
    canonical_name: str
    country_iso2: str | None
    method: str
    confidence: float
    candidate_matches: list[str] = field(default_factory=list)
    notes: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "entity_id": self.entity_id,
            "canonical_name": self.canonical_name,
            "country_iso2": self.country_iso2,
            "method": self.method,
            "confidence": float(self.confidence),
            "candidate_matches": list(self.candidate_matches),
            "notes": self.notes,
        }


@dataclass
class ResolverTelemetry:
    """Per-run counters surfaced into the registry's `kg_telemetry` block."""

    resolutions: int = 0
    method_counts: dict[str, int] = field(
        default_factory=lambda: {m: 0 for m in ALL_RESOLUTION_METHODS}
    )

    def record(self, method: str) -> None:
        self.resolutions += 1
        self.method_counts[method] = self.method_counts.get(method, 0) + 1

    def to_dict(self) -> dict[str, Any]:
        return {
            "resolutions": self.resolutions,
            "method_counts": dict(self.method_counts),
        }


# ---------------------------------------------------------------------------
# EntityResolver
# ---------------------------------------------------------------------------


def _cosine_similarity(a: list[float], b: list[float]) -> float:
    if not a or not b or len(a) != len(b):
        return 0.0
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(y * y for y in b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return float(dot / (norm_a * norm_b))


def _normalized_name_prefix(canonical: str, n_tokens: int = 2) -> str:
    """First N tokens of the normalized canonical name. Used as the
    documented G-22 blocking key alongside `country_iso2`.

    Default is 2 tokens because realistic cross-run merges differ at
    token 3 (e.g. "PeerC Plantation" vs. "PeerC Plantations"
    — singular/plural). A 3-token prefix would split those into
    different blocks, defeating the whole point of Level 2."""
    tokens = canonical.split()
    if not tokens:
        return ""
    return " ".join(tokens[:n_tokens])


class EntityResolver:
    """Phase 15 (G-22) cross-run entity resolution.

    Composes the deterministic floor with an optional embedding-cosine
    layer and an optional LLM disambiguator. Offline-by-default: no
    adapters wired → behaves identically to Phase 7.

    Wire from `GraphRAGExtractor`: every triplet's subject + object name
    goes through `resolve(...)` before `KGStore.upsert_entity(...)`.
    """

    def __init__(
        self,
        *,
        kg_store: KGStoreInterface,
        embedding_provider: EmbeddingProvider | None = None,
        llm_disambiguator: LLMDisambiguator | None = None,
        override_store: EntityOverrideStore | None = None,
        cosine_threshold: float = DEFAULT_COSINE_THRESHOLD,
        enabled: bool = True,
    ) -> None:
        self._kg_store = kg_store
        self._embedding_provider: EmbeddingProvider = (
            embedding_provider or _OfflineEmbeddingProvider()
        )
        self._llm_disambiguator: LLMDisambiguator = (
            llm_disambiguator or _HighestCosineDisambiguator()
        )
        self._override_store = override_store
        self._cosine_threshold = float(cosine_threshold)
        self._enabled = bool(enabled)
        self._telemetry = ResolverTelemetry()

    @property
    def enabled(self) -> bool:
        return self._enabled

    @property
    def telemetry(self) -> ResolverTelemetry:
        return self._telemetry

    @property
    def override_store(self) -> EntityOverrideStore | None:
        return self._override_store

    @property
    def cosine_threshold(self) -> float:
        return self._cosine_threshold

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def resolve(
        self,
        *,
        canonical_name: str,
        country_iso2: str | None,
        entity_type: str = "company",
        asset_class: str | None = None,
        run_ref: str | None = None,
    ) -> ResolutionResult:
        """Resolve a `(country, canonical_name)` query to an `entity_id`.

        Returns a `ResolutionResult` recording which level of the
        hierarchy produced the answer. Never raises: on any exception
        in Levels 0–3, falls through to Level 4 (deterministic floor) so
        the upsert path is never blocked.
        """
        normalized = normalize_canonical_name(canonical_name or "")
        country = (country_iso2 or "").strip().upper() or None
        deterministic_id = derive_entity_id(
            country_iso2=country, canonical_name=canonical_name
        )

        if not self._enabled or not normalized:
            self._telemetry.record(METHOD_DETERMINISTIC)
            return ResolutionResult(
                entity_id=deterministic_id,
                canonical_name=canonical_name,
                country_iso2=country,
                method=METHOD_DETERMINISTIC,
                confidence=1.0,
                notes="resolver disabled or empty name → deterministic floor",
            )

        # Value-Aware Selection (VAS) Check: check if previously rejected by operator
        if self._is_previously_rejected(canonical_name, asset_class):
            result = ResolutionResult(
                entity_id=deterministic_id,
                canonical_name=canonical_name,
                country_iso2=country,
                method=METHOD_DEGRADED,
                confidence=0.1,
                notes="Value-Aware Selection: candidate was previously rejected or dropped by operator in AL Queue."
            )
            self._telemetry.record(result.method)
            return result

        # Level 0 — operator override.
        try:
            result = self._try_override(
                canonical_name=canonical_name,
                normalized=normalized,
                country=country or "",
            )
        except Exception as exc:  # noqa: BLE001 — defensive
            logger.warning("EntityResolver override path failed: %s", exc)
            result = None
        if result is not None:
            self._telemetry.record(result.method)
            return result

        # Level 1 — deterministic blocking. If the KG already has this id,
        # the same `(country, normalized name)` was seen before — done.
        existing = self._kg_store.get_entity(deterministic_id)
        if existing is not None:
            result = ResolutionResult(
                entity_id=deterministic_id,
                canonical_name=canonical_name,
                country_iso2=country,
                method=METHOD_DETERMINISTIC,
                confidence=1.0,
            )
            self._telemetry.record(result.method)
            return result

        # Level 2/3 — embedding cosine + (optional) LLM tie-break.
        try:
            result = self._try_embedding_match(
                canonical_name=canonical_name,
                normalized=normalized,
                country=country,
                entity_type=entity_type,
                asset_class=asset_class,
            )
        except Exception as exc:  # noqa: BLE001 — defensive
            logger.warning("EntityResolver embedding path failed: %s", exc)
            result = ResolutionResult(
                entity_id=deterministic_id,
                canonical_name=canonical_name,
                country_iso2=country,
                method=METHOD_DEGRADED,
                confidence=0.5,
                notes=f"embedding path failed: {type(exc).__name__}: {exc}",
            )
        if result is not None:
            self._telemetry.record(result.method)
            return result

        # Level 4 — fresh entity (deterministic floor).
        fresh = ResolutionResult(
            entity_id=deterministic_id,
            canonical_name=canonical_name,
            country_iso2=country,
            method=METHOD_FRESH,
            confidence=1.0,
        )
        self._telemetry.record(fresh.method)
        return fresh

    def _is_previously_rejected(self, canonical_name: str, asset_class: str | None) -> bool:
        """VAS check: Query active learning queue index to see if this name/asset class was rejected."""
        try:
            from src.agentic_layer.services.active_learning_queue import get_active_learning_queue
            q = get_active_learning_queue()
            normalized = normalize_canonical_name(canonical_name)
            with q._connect() as conn:
                row = conn.execute(
                    "SELECT COUNT(*) FROM active_learning_queue "
                    "WHERE canonical_name = ? AND category = ? AND status = 'resolved' "
                    "AND (resolution_note LIKE '%reject%' OR resolution_note LIKE '%drop%')",
                    (normalized, asset_class or "")
                ).fetchone()
                return bool(row and row[0] > 0)
        except Exception as exc:  # noqa: BLE001
            logger.debug("VAS: previously rejected check failed (non-fatal): %s", exc)
            return False

    # ------------------------------------------------------------------
    # Level 0 — operator override
    # ------------------------------------------------------------------

    def _try_override(
        self,
        *,
        canonical_name: str,
        normalized: str,
        country: str,
    ) -> ResolutionResult | None:
        if self._override_store is None:
            return None
        override = self._override_store.get(
            country_iso2=country, normalized_query_name=normalized
        )
        if override is None:
            return None
        return ResolutionResult(
            entity_id=override.target_entity_id,
            canonical_name=canonical_name,
            country_iso2=country or None,
            method=METHOD_OVERRIDE,
            confidence=1.0,
            candidate_matches=[override.target_entity_id],
            notes=(
                f"operator={override.operator}; reason={override.reason}; "
                f"created_at={override.created_at}"
            ),
        )

    # ------------------------------------------------------------------
    # Levels 2/3 — embedding cosine + LLM disambiguation
    # ------------------------------------------------------------------

    def _try_embedding_match(
        self,
        *,
        canonical_name: str,
        normalized: str,
        country: str | None,
        entity_type: str,
        asset_class: str | None,
    ) -> ResolutionResult | None:
        query_embedding = self._embedding_provider.embed(text=normalized)
        if not query_embedding:
            return None  # offline default → fall through to Level 4

        # Blocking: same country, same first-2-token normalized prefix.
        prefix = _normalized_name_prefix(normalized, n_tokens=2)
        candidates: list[tuple[KGEntity, float]] = []
        for candidate in self._iter_blocking_candidates(
            country=country, prefix=prefix, entity_type=entity_type
        ):
            entity_text = normalize_canonical_name(candidate.canonical_name)
            entity_embedding = self._embedding_provider.embed(text=entity_text)
            if not entity_embedding:
                continue
            cosine = _cosine_similarity(query_embedding, entity_embedding)
            if cosine >= self._cosine_threshold:
                candidates.append((candidate, cosine))

        if not candidates:
            return None

        if len(candidates) == 1:
            entity, cosine = candidates[0]
            return ResolutionResult(
                entity_id=entity.entity_id,
                canonical_name=canonical_name,
                country_iso2=country,
                method=METHOD_EMBEDDING,
                confidence=cosine,
                candidate_matches=[entity.entity_id],
                notes=f"single cosine match ≥ {self._cosine_threshold}",
            )

        # Level 3 — multiple candidates; hand to LLM disambiguator.
        chosen = self._llm_disambiguator.disambiguate(
            query={
                "canonical_name": canonical_name,
                "country_iso2": country,
                "entity_type": entity_type,
                "asset_class": asset_class,
            },
            candidates=candidates,
        )
        cosine = next((c for ent, c in candidates if ent.entity_id == chosen.entity_id), 0.0)
        return ResolutionResult(
            entity_id=chosen.entity_id,
            canonical_name=canonical_name,
            country_iso2=country,
            method=METHOD_LLM,
            confidence=cosine,
            candidate_matches=[entity.entity_id for entity, _ in candidates],
            notes=f"{len(candidates)} candidates cleared threshold; LLM chose {chosen.entity_id}",
        )

    def _iter_blocking_candidates(
        self,
        *,
        country: str | None,
        prefix: str,
        entity_type: str,
    ) -> list[KGEntity]:
        """Return entities sharing the documented blocking keys: same
        country, same first-N-token normalized-name prefix, same entity_type.

        Roadmap 4.2 — prefers the store's public `iter_entities_for_blocking`
        method (the Postgres backend implements this as a single indexed
        SQL query). Falls back to walking the legacy private `_entities`
        dict so JSON installs without the new method still work.
        """
        # Path 1 (preferred) — public KGStoreInterface method. Implemented
        # by both the JSON and Postgres backends; Postgres uses an indexed
        # SQL query for O(log N) blocking.
        public_blocking = getattr(self._kg_store, "iter_entities_for_blocking", None)
        if callable(public_blocking):
            try:
                return list(public_blocking(country=country, prefix=prefix, entity_type=entity_type))
            except Exception as exc:  # noqa: BLE001 — defensive
                logger.warning(
                    "EntityResolver: iter_entities_for_blocking failed (%s); "
                    "falling back to private dict walk.", exc,
                )
        # Path 2 (legacy fallback) — walk the private `_entities` dict.
        out: list[KGEntity] = []
        iter_entities = getattr(self._kg_store, "_entities", None)
        if not isinstance(iter_entities, dict):
            return out
        for entity in iter_entities.values():
            if entity_type and entity.entity_type != entity_type:
                continue
            if country and (entity.country_iso2 or "").upper() != country:
                continue
            entity_prefix = _normalized_name_prefix(
                normalize_canonical_name(entity.canonical_name), n_tokens=2
            )
            if not prefix or not entity_prefix:
                continue
            if entity_prefix != prefix:
                continue
            out.append(entity)
        return out


__all__ = (
    "ALL_RESOLUTION_METHODS",
    "DEFAULT_COSINE_THRESHOLD",
    "EmbeddingProvider",
    "EntityOverride",
    "EntityOverrideStore",
    "EntityResolver",
    "LLMDisambiguator",
    "METHOD_DEGRADED",
    "METHOD_DETERMINISTIC",
    "METHOD_EMBEDDING",
    "METHOD_FRESH",
    "METHOD_LLM",
    "METHOD_OVERRIDE",
    "ResolutionResult",
    "ResolverTelemetry",
)
