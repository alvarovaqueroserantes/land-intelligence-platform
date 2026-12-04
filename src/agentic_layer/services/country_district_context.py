"""CountryDistrictContextService — Phase 11 (G-19).

Auto-enrichment of the discovery plan with country/district commercial
assumptions (`SyntheticBusinessContext` — servicing costs, electricity tariff,
corporate tax rate, FiT, land price, carbon credit, FX, market_insights).

Flow:
  1. The discovery plan resolves a `(country_iso2, district)` pair from its
     `location_context` block.
  2. `CountryDistrictContextService.lookup_or_generate()` checks the
     on-disk cache at `data/04_external/synthetic_contexts/`.
  3. Cache hit → return the cached context with `source: "cache"`.
  4. Cache miss → invoke the agent's `hunt_market()` (LLM-powered) to
     generate a fresh context; persist; return with `source: "fresh"`.
  5. LLM unavailable / generation failure → skip auto-enrichment, return
     a `degraded` record with a populated `degradation` reason; the plan
     falls back to the global default and the Decision Room provenance
     ribbon renders the reason.

The service is *additive* — it never blocks the sweep on a generation
failure. Phase-0 invariant preserved.

Reference: docs-vault:docs/08-knowledge/wtb/improvement-plan/2026-05-09_sitescout-improvement-plan.md §8 G-19,
docs-vault:docs/08-knowledge/wtb/improvement-plan/2026-05-09_sitescout-implementation-phases.md §14.
"""
from __future__ import annotations

import hashlib
import json
import logging
import re
import threading
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Callable, Protocol

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Documented source labels — Decision Room renders these in the provenance ribbon
# ---------------------------------------------------------------------------

SOURCE_PER_DISTRICT = "per_district"  # cache hit on (country, district)
SOURCE_COUNTRY_DEFAULT = "country_default"  # cache hit on country only
SOURCE_FRESH = "fresh"  # newly generated this run
SOURCE_GLOBAL = "global_default"  # no enrichment available; global fallback
SOURCE_DEGRADED = "degraded"  # generation attempted and failed

ALL_SOURCES: tuple[str, ...] = (
    SOURCE_PER_DISTRICT,
    SOURCE_COUNTRY_DEFAULT,
    SOURCE_FRESH,
    SOURCE_GLOBAL,
    SOURCE_DEGRADED,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


_DISTRICT_SLUG_RE = re.compile(r"[^A-Za-z0-9]+")


def normalize_country_iso2(value: str | None) -> str:
    if not value:
        return ""
    cleaned = value.strip().upper()
    return cleaned if len(cleaned) == 2 and cleaned.isalpha() else ""


def slugify_district(value: str | None) -> str:
    if not value:
        return ""
    cleaned = _DISTRICT_SLUG_RE.sub("_", value.strip().lower()).strip("_")
    return cleaned


def cache_filename(*, country_iso2: str, district: str | None) -> str:
    """File-naming convention from `docs-vault:docs/08-knowledge/re-os/technical-design/2026-07-06_data-models.md`:
       `<country>[_<district>]_business_context.json`."""
    country = (country_iso2 or "global").strip().lower()
    district_slug = slugify_district(district)
    if district_slug:
        return f"{country}_{district_slug}_business_context.json"
    return f"{country}_business_context.json"


def cache_key(*, country_iso2: str, district: str | None) -> tuple[str, str]:
    return (
        normalize_country_iso2(country_iso2) or "GLOBAL",
        slugify_district(district),
    )


# ---------------------------------------------------------------------------
# Result dataclass
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ContextLookupResult:
    """Outcome of one lookup_or_generate() call.

    `cache_path` is the documented absolute filesystem path so the registry
    can embed it as a verifiable reference. `source` is the documented
    label the Decision Room renders.
    """

    country_iso2: str
    district: str | None
    cache_path: Path | None
    cache_path_relative: str | None
    source: str
    context: dict[str, Any]
    degradation: str | None = None
    cache_hit: bool = False
    generated_at: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "country_iso2": self.country_iso2 or None,
            "district": self.district,
            "cache_path": str(self.cache_path) if self.cache_path else None,
            "cache_path_relative": self.cache_path_relative,
            "source": self.source,
            "context": dict(self.context) if self.context else {},
            "degradation": self.degradation,
            "cache_hit": self.cache_hit,
            "generated_at": self.generated_at,
        }


# ---------------------------------------------------------------------------
# Generator protocol — what the service needs from the agent or test stub
# ---------------------------------------------------------------------------


class _ContextGenerator(Protocol):
    """The minimal contract every backend must implement.

    The live implementation calls the agent's `hunt_market(country, district)`
    method. Tests pass deterministic stubs.
    """

    def generate(
        self, *, country: str, district: str | None
    ) -> dict[str, Any]: ...


@dataclass
class _AgentBackedGenerator:
    """Live implementation that delegates to the agent's `hunt_market()`."""

    agent: Any

    def generate(self, *, country: str, district: str | None) -> dict[str, Any]:
        # `hunt_market` returns a dict that includes the SyntheticBusinessContext.
        return self.agent.hunt_market(country=country, district=district)


@dataclass
class _CallableGenerator:
    """Generator that wraps a plain callable — used in tests."""

    callable_: Callable[..., dict[str, Any]]

    def generate(self, *, country: str, district: str | None) -> dict[str, Any]:
        return self.callable_(country=country, district=district)


# ---------------------------------------------------------------------------
# Service
# ---------------------------------------------------------------------------


class CountryDistrictContextService:
    """Phase 11 enrichment service. Stateless except for an in-memory cache
    layer that mirrors the on-disk cache; concurrent lookups for the same
    `(country, district)` pair coalesce.

    Constructor accepts:
      • `cache_root`        — directory holding the per-country JSON files.
      • `country_lookup`    — required generator for live LLM-powered
                              generation, OR a callable for tests.
      • `district_lookup`   — optional separate generator for per-district
                              calls. Defaults to `country_lookup`.
      • `enabled`           — global switch; when False, every call returns
                              `SOURCE_GLOBAL` without touching the generator.
    """

    DEFAULT_CACHE_SUBDIR = Path("data") / "04_external" / "synthetic_contexts"

    def __init__(
        self,
        *,
        cache_root: Path | str | None = None,
        agent: Any = None,
        country_lookup: Callable[..., dict[str, Any]] | None = None,
        district_lookup: Callable[..., dict[str, Any]] | None = None,
        enabled: bool = True,
        repo_root: Path | str | None = None,
    ) -> None:
        self._lock = threading.RLock()
        self._enabled = bool(enabled)

        repo_root = Path(repo_root) if repo_root is not None else None
        if cache_root is not None:
            self._cache_root = Path(cache_root)
        elif repo_root is not None:
            self._cache_root = repo_root / self.DEFAULT_CACHE_SUBDIR
        else:
            from src.config.settings import config
            self._cache_root = config.Paths.BASE_DIR / self.DEFAULT_CACHE_SUBDIR
        self._cache_root.mkdir(parents=True, exist_ok=True)
        self._repo_root = repo_root

        # Pick the live or stubbed generator. `country_lookup` (when callable)
        # wins; otherwise we wrap the agent. `district_lookup` falls through.
        if country_lookup is not None:
            self._country_gen: _ContextGenerator = _CallableGenerator(callable_=country_lookup)
        elif agent is not None:
            self._country_gen = _AgentBackedGenerator(agent=agent)
        else:
            self._country_gen = None  # type: ignore[assignment]
        if district_lookup is not None:
            self._district_gen: _ContextGenerator | None = _CallableGenerator(callable_=district_lookup)
        else:
            self._district_gen = self._country_gen

        # In-process cache so repeated lookups within a single sweep don't
        # repeatedly stat the filesystem.
        self._memo: dict[tuple[str, str], ContextLookupResult] = {}

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    @property
    def enabled(self) -> bool:
        return self._enabled

    @property
    def cache_root(self) -> Path:
        return self._cache_root

    def cache_path_for(
        self, *, country_iso2: str, district: str | None
    ) -> Path:
        return self._cache_root / cache_filename(
            country_iso2=country_iso2, district=district
        )

    def lookup_or_generate(
        self,
        *,
        country_iso2: str | None,
        district: str | None = None,
    ) -> ContextLookupResult:
        """Phase-11 entry point. See module docstring for the full flow."""
        country = normalize_country_iso2(country_iso2)
        if not country:
            return self._global_default(country_iso2=None, district=district)

        if not self._enabled:
            return self._global_default(country_iso2=country, district=district)

        key = cache_key(country_iso2=country, district=district)
        with self._lock:
            cached = self._memo.get(key)
            if cached is not None:
                return cached

        # 1) Per-district cache hit?
        if district:
            district_path = self.cache_path_for(country_iso2=country, district=district)
            cached_blob = self._read_cache(district_path)
            if cached_blob is not None:
                result = self._build_result(
                    country_iso2=country,
                    district=district,
                    cache_path=district_path,
                    source=SOURCE_PER_DISTRICT,
                    context=cached_blob,
                    cache_hit=True,
                )
                self._memo_put(key, result)
                return result

        # 2) Country-default cache hit?
        country_path = self.cache_path_for(country_iso2=country, district=None)
        cached_blob = self._read_cache(country_path)
        if cached_blob is not None and not district:
            result = self._build_result(
                country_iso2=country,
                district=None,
                cache_path=country_path,
                source=SOURCE_COUNTRY_DEFAULT,
                context=cached_blob,
                cache_hit=True,
            )
            self._memo_put(key, result)
            return result

        # 3) Cache miss — generate.
        gen = self._district_gen if district else self._country_gen
        if gen is None:
            return self._global_default(
                country_iso2=country,
                district=district,
                degradation="No generator configured for synthetic context.",
            )

        try:
            payload = gen.generate(country=country, district=district)
        except Exception as exc:
            logger.warning(
                "Phase-11 country/district generation failed for %s/%s: %s",
                country, district, exc,
            )
            return self._build_result(
                country_iso2=country,
                district=district,
                cache_path=None,
                source=SOURCE_DEGRADED,
                context={},
                degradation=f"generation_failed: {exc}",
                cache_hit=False,
            )

        if not isinstance(payload, dict):
            return self._build_result(
                country_iso2=country,
                district=district,
                cache_path=None,
                source=SOURCE_DEGRADED,
                context={},
                degradation=f"generator returned {type(payload).__name__}, expected dict",
                cache_hit=False,
            )

        target_path = self.cache_path_for(country_iso2=country, district=district)
        self._write_cache(target_path, payload)
        result = self._build_result(
            country_iso2=country,
            district=district,
            cache_path=target_path,
            source=SOURCE_FRESH,
            context=payload,
            cache_hit=False,
        )
        self._memo_put(key, result)
        return result

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _build_result(
        self,
        *,
        country_iso2: str | None,
        district: str | None,
        cache_path: Path | None,
        source: str,
        context: dict[str, Any],
        cache_hit: bool,
        degradation: str | None = None,
    ) -> ContextLookupResult:
        rel = self._relative_to_repo(cache_path) if cache_path else None
        return ContextLookupResult(
            country_iso2=country_iso2 or "",
            district=district,
            cache_path=cache_path,
            cache_path_relative=rel,
            source=source,
            context=context,
            degradation=degradation,
            cache_hit=cache_hit,
            generated_at=datetime.now(UTC).isoformat(),
        )

    def _global_default(
        self,
        *,
        country_iso2: str | None,
        district: str | None,
        degradation: str | None = None,
    ) -> ContextLookupResult:
        return self._build_result(
            country_iso2=country_iso2,
            district=district,
            cache_path=None,
            source=SOURCE_GLOBAL,
            context={},
            cache_hit=False,
            degradation=degradation,
        )

    def _read_cache(self, path: Path) -> dict[str, Any] | None:
        if not path.exists():
            return None
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            logger.warning(
                "Phase-11 cache read failed for %s: %s; ignoring corrupt entry.",
                path, exc,
            )
            return None

    def _write_cache(self, path: Path, payload: dict[str, Any]) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(path.suffix + ".tmp")
        try:
            tmp.write_text(
                json.dumps(payload, indent=2, ensure_ascii=False, default=str),
                encoding="utf-8",
            )
            tmp.replace(path)
        except OSError as exc:
            logger.warning(
                "Phase-11 cache write failed for %s: %s; in-memory only.", path, exc,
            )

    def _memo_put(self, key: tuple[str, str], result: ContextLookupResult) -> None:
        with self._lock:
            self._memo[key] = result

    def _relative_to_repo(self, path: Path) -> str | None:
        try:
            base = self._repo_root or self._cache_root.parents[2]  # data/04_external/synthetic_contexts → repo root
            return str(path.resolve().relative_to(base.resolve()))
        except Exception:
            return str(path)


# ---------------------------------------------------------------------------
# Hash helper for downstream telemetry — stable across runs in same input
# ---------------------------------------------------------------------------


def stable_context_hash(payload: dict[str, Any]) -> str:
    """Phase-13 schema enforcement may want to verify a context didn't drift
    silently. SHA-256 of canonical JSON gives a stable hash."""
    blob = json.dumps(payload, sort_keys=True, ensure_ascii=False, default=str).encode("utf-8")
    return "sha256:" + hashlib.sha256(blob).hexdigest()
