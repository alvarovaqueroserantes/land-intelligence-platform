"""S2 — Universal Entity Resolver.

Cascades candidate-name + country lookups across Wikidata → OpenCorporates →
GLEIF → ROR, producing a `UniversalIdSet` for every operator. Used by:

  1. The qualify-stage post-LLM hook — every accepted verdict gets its
     universal IDs filled in opportunistically so the KG accumulates
     cross-country / cross-run entity unification.
  2. The country-bootstrap discovery agent (S4) — to seed expected
     operator counts when drafting a new country pack.
  3. Tests + the operator-dossier builder (H3.C) — for cross-country
     clustering of operators that appear in multiple countries
     (PeerE, PeerF, PEERG, PeerH, PeerC).

Design notes:

  - Each enricher is independent; missing/disabled enrichers degrade
    gracefully (the resolver still returns whatever IDs it could find).
  - Network calls are wrapped in a per-source 7-day on-disk cache at
    `data/.cache/universal_ids/`, keyed by `(canonical_name, country_iso2)`.
  - Env flag `REOS_USE_UNIVERSAL_IDS` (default `false`) gates the cascade
    so this code path is opt-in until S2 is fully validated.
  - The OpenCorporates enricher requires an API key
    (`OPENCORPORATES_API_KEY`); when absent, that step is a graceful
    no-op rather than a hard failure (S2 PO decision queued).

Reference: *BLINK* (Wu et al. 2020) for the entity-linking pattern;
*Microsoft GraphRAG* for the KG-based entity-claim store this resolver
feeds. Implementation choices keep the cascade rule-based (not LLM-
chosen) so it doesn't compound with the WildToolBench < 15 % multi-tool
accuracy ceiling we cited in H3.B.
"""
from __future__ import annotations

import hashlib
import json
import os
import time
from dataclasses import asdict, dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any

from src.config.logger import get_logger
from src.config.settings import config

logger = get_logger("UniversalEntityResolver")


CACHE_DIR_DEFAULT = "data/.cache/universal_ids"
CACHE_TTL_DAYS_DEFAULT = 7


@dataclass(frozen=True)
class UniversalIdSet:
    """The result of one resolver run — at most one ID per registry.

    All four ID slots are optional. A real-world entity may carry e.g.
    only a Wikidata Q-number (no LEI, no OC ID) — that's fine.
    """
    wikidata_qid: str | None = None
    opencorporates_id: str | None = None
    gleif_lei: str | None = None
    ror_id: str | None = None
    sources_consulted: tuple[str, ...] = field(default_factory=tuple)
    cache_hits: tuple[str, ...] = field(default_factory=tuple)
    warnings: tuple[str, ...] = field(default_factory=tuple)

    def is_empty(self) -> bool:
        return not any([
            self.wikidata_qid,
            self.opencorporates_id,
            self.gleif_lei,
            self.ror_id,
        ])

    def to_audit_dict(self) -> dict[str, Any]:
        return asdict(self)


# ── Feature flag ───────────────────────────────────────────────────────────


def universal_ids_enabled() -> bool:
    """Master switch — default off. Set `REOS_USE_UNIVERSAL_IDS=true` to
    opt into the resolver cascade for live runs. Tests can set it
    explicitly via monkeypatch."""
    v = os.getenv("REOS_USE_UNIVERSAL_IDS", "false").strip().lower()
    return v in {"1", "true", "yes", "on"}


# ── On-disk cache ──────────────────────────────────────────────────────────


def _cache_dir() -> Path:
    override = os.getenv("REOS_UNIVERSAL_IDS_CACHE_DIR")
    if override:
        return Path(override).expanduser().resolve()
    return config.Paths.BASE_DIR / CACHE_DIR_DEFAULT


def _cache_key(source: str, name: str, country_iso2: str | None) -> str:
    payload = f"{source}|{(name or '').strip().lower()}|{(country_iso2 or '').upper()}"
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:24]


def _cache_path(source: str, name: str, country_iso2: str | None) -> Path:
    return _cache_dir() / f"{source}_{_cache_key(source, name, country_iso2)}.json"


def _cache_read(source: str, name: str, country_iso2: str | None) -> dict[str, Any] | None:
    path = _cache_path(source, name, country_iso2)
    if not path.exists():
        return None
    ttl_days = int(os.getenv("REOS_UNIVERSAL_IDS_CACHE_TTL_DAYS",
                              str(CACHE_TTL_DAYS_DEFAULT)))
    age_days = (time.time() - path.stat().st_mtime) / 86400
    if age_days > ttl_days:
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def _cache_write(source: str, name: str, country_iso2: str | None, payload: dict[str, Any]) -> None:
    cache_dir = _cache_dir()
    cache_dir.mkdir(parents=True, exist_ok=True)
    path = _cache_path(source, name, country_iso2)
    try:
        path.write_text(json.dumps(payload), encoding="utf-8")
    except OSError as exc:
        logger.debug("Universal-IDs cache write failed for %s: %s", source, exc)


# ── Resolver ───────────────────────────────────────────────────────────────


class UniversalEntityResolver:
    """Cascade: Wikidata → OpenCorporates → GLEIF → ROR.

    Construction is cheap (no network). Each `resolve()` call may hit
    up to 4 enrichers; each enricher consults its on-disk cache first.
    """

    SOURCE_WIKIDATA = "wikidata"
    SOURCE_OPENCORPORATES = "opencorporates"
    SOURCE_GLEIF = "gleif"
    SOURCE_ROR = "ror"

    def resolve(
        self,
        *,
        canonical_name: str,
        country_iso2: str | None = None,
        category: str | None = None,
    ) -> UniversalIdSet:
        """Run the full cascade and return whatever IDs were found."""
        # Master kill-switch keeps the qualify path TPM-neutral until
        # this resolver is fully validated in production.
        if not universal_ids_enabled():
            return UniversalIdSet(
                sources_consulted=(),
                warnings=("disabled_by_feature_flag",),
            )

        canonical = (canonical_name or "").strip()
        if not canonical:
            return UniversalIdSet(
                sources_consulted=(),
                warnings=("empty_canonical_name",),
            )

        ids: dict[str, str | None] = {
            "wikidata_qid": None,
            "opencorporates_id": None,
            "gleif_lei": None,
            "ror_id": None,
        }
        consulted: list[str] = []
        cache_hits: list[str] = []
        warnings: list[str] = []

        # 1. Wikidata (free, fast SPARQL endpoint).
        qid, src_status = self._resolve_one(
            self.SOURCE_WIKIDATA,
            canonical, country_iso2, category,
        )
        if src_status == "cached":
            cache_hits.append(self.SOURCE_WIKIDATA)
        if src_status not in {"skipped_unavailable",}:
            consulted.append(self.SOURCE_WIKIDATA)
        if qid:
            ids["wikidata_qid"] = qid

        # 2. OpenCorporates (jurisdiction-aware; opt-in via API key).
        oc, src_status = self._resolve_one(
            self.SOURCE_OPENCORPORATES,
            canonical, country_iso2, category,
        )
        if src_status == "cached":
            cache_hits.append(self.SOURCE_OPENCORPORATES)
        if src_status == "skipped_no_api_key":
            warnings.append("opencorporates_no_api_key")
        elif src_status not in {"skipped_unavailable"}:
            consulted.append(self.SOURCE_OPENCORPORATES)
        if oc:
            ids["opencorporates_id"] = oc

        # 3. GLEIF (free, no key required).
        lei, src_status = self._resolve_one(
            self.SOURCE_GLEIF,
            canonical, country_iso2, category,
        )
        if src_status == "cached":
            cache_hits.append(self.SOURCE_GLEIF)
        if src_status not in {"skipped_unavailable",}:
            consulted.append(self.SOURCE_GLEIF)
        if lei:
            ids["gleif_lei"] = lei

        # 4. ROR (research-org-only — only fires when category looks
        # academic). Skipped for industrial operators by default.
        if (category or "").lower() in {"research", "academic", "ror_eligible"}:
            ror, src_status = self._resolve_one(
                self.SOURCE_ROR,
                canonical, country_iso2, category,
            )
            if src_status == "cached":
                cache_hits.append(self.SOURCE_ROR)
            if src_status not in {"skipped_unavailable",}:
                consulted.append(self.SOURCE_ROR)
            if ror:
                ids["ror_id"] = ror

        return UniversalIdSet(
            wikidata_qid=ids["wikidata_qid"],
            opencorporates_id=ids["opencorporates_id"],
            gleif_lei=ids["gleif_lei"],
            ror_id=ids["ror_id"],
            sources_consulted=tuple(consulted),
            cache_hits=tuple(cache_hits),
            warnings=tuple(warnings),
        )

    # ── Internals ──────────────────────────────────────────────────────────

    def _resolve_one(
        self,
        source: str,
        canonical_name: str,
        country_iso2: str | None,
        category: str | None,
    ) -> tuple[str | None, str]:
        """Returns (id_or_None, status). Status is one of:
        - "fresh"               : network lookup, succeeded, cached
        - "fresh_empty"         : network lookup, no match, cached negative
        - "cached"              : returned from local cache
        - "skipped_no_api_key"  : enricher disabled because the API key is missing (OC)
        - "skipped_unavailable" : enricher module not installed / not wired
        - "error"               : enricher raised; treated as no-match
        """
        # 1. Check cache first.
        cached = _cache_read(source, canonical_name, country_iso2)
        if cached is not None:
            return cached.get("id"), "cached"

        # 2. Resolve via the enricher (lazy import → avoids cycles).
        try:
            if source == self.SOURCE_WIKIDATA:
                from src.agentic_layer.specialists.enrichers.wikidata_enricher import (
                    WikidataEnricher,
                )
                enricher = WikidataEnricher()
                qid = enricher.resolve_qid(
                    canonical_name=canonical_name,
                    country_iso2=country_iso2,
                )
                result_id = qid
            elif source == self.SOURCE_OPENCORPORATES:
                from src.agentic_layer.specialists.enrichers.opencorporates_enricher import (
                    OpenCorporatesEnricher,
                )
                enricher = OpenCorporatesEnricher()
                if not enricher.is_configured():
                    return None, "skipped_no_api_key"
                oc_id = enricher.resolve_company_id(
                    canonical_name=canonical_name,
                    country_iso2=country_iso2,
                )
                result_id = oc_id
            elif source == self.SOURCE_GLEIF:
                from src.agentic_layer.specialists.enrichers.gleif_enricher import (
                    GleifEnricher,
                )
                enricher = GleifEnricher()
                lei = enricher.resolve_lei(
                    canonical_name=canonical_name,
                    country_iso2=country_iso2,
                )
                result_id = lei
            elif source == self.SOURCE_ROR:
                # ROR enricher not implemented in S2 — placeholder.
                return None, "skipped_unavailable"
            else:
                return None, "skipped_unavailable"
        except ImportError:
            return None, "skipped_unavailable"
        except Exception as exc:  # noqa: BLE001
            logger.debug("Universal resolver %s raised: %s", source, exc)
            return None, "error"

        # 3. Cache the result (positive or negative — both reduce future
        # network round-trips).
        _cache_write(source, canonical_name, country_iso2, {"id": result_id})
        return result_id, ("fresh" if result_id else "fresh_empty")


# ── Singleton ──────────────────────────────────────────────────────────────


_singleton: UniversalEntityResolver | None = None


def get_universal_entity_resolver() -> UniversalEntityResolver:
    global _singleton
    if _singleton is None:
        _singleton = UniversalEntityResolver()
    return _singleton


@lru_cache(maxsize=0)  # for symmetry with other reset helpers
def _reset_marker() -> None:  # pragma: no cover
    return None


def reset_universal_entity_resolver() -> None:
    """Test helper: drop the singleton so the next call rebuilds it."""
    global _singleton
    _singleton = None
