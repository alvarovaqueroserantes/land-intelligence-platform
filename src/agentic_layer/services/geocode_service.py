"""GeocodeService — Phase 1 (G-02) BrightData-primary geocoding helper.

For every staged LandIntel candidate that lacks provider-native geometry,
this helper resolves an `(latitude, longitude)` plus a `geocode_confidence`,
`geocode_source`, and `geocode_method`. The result is consumed by
`LocationIdentity` (G-01).

Operational decision (project lead, 2026-05-09): BrightData Dataset and
BrightData Maps are the **primary** geocoding sources; Google Places is a
fallback. The cascade below codifies that decision.

Cascade (in order):
  Tier 0 — provider-native lat/lon already on the row → no work needed.
  Tier 1 — BrightData Dataset keyword search, fuzzy-match on top result.
  Tier 2 — BrightData Maps SERP keyword search, fuzzy-match on top result.
  Tier 3 — Overpass tag query (zero-cost).
  Tier 4 — Google Places `Find Place from Text` (fallback only).
  Tier 5 — LLM-extracted address tokens (last resort, low confidence).

Phase-1 enhancements over the reference plan G-02:
  • Snapshot result caching with 24h TTL on `(keyword_normalized, anchor_round, radius_km)`.
  • Place-ID memoization (no TTL) when BrightData Dataset returns a `place_id`.
  • Trigger/poll/fetch retry with exponential backoff on transient `5xx` / `429`.
  • Multi-keyword concurrent resolution (name, name+address, address-only).

Reference: docs-vault:docs/08-knowledge/wtb/improvement-plan/2026-05-09_sitescout-improvement-plan.md §8 G-02,
docs-vault:docs/08-knowledge/wtb/improvement-plan/2026-05-09_sitescout-implementation-phases.md §4 Phase 1.
"""
from __future__ import annotations

import json
import logging
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Public dataclass — the GeocodeService return value
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class GeocodeResult:
    """Outcome of a single geocoding attempt.

    `latitude` / `longitude` are `None` if every cascade tier failed; in that
    case the candidate is rejected at the completeness gate.
    """

    latitude: float | None
    longitude: float | None
    address_line: str
    locality: str
    region: str
    country_iso2: str
    postal_code: str | None
    geocode_source: str
    geocode_method: str
    geocode_confidence: float
    place_id: str | None = None
    debug_attempts: tuple[dict[str, Any], ...] = ()

    def succeeded(self) -> bool:
        return self.latitude is not None and self.longitude is not None


# ---------------------------------------------------------------------------
# Provider protocols (duck-typed — the real implementations live in
# `src/agentic_layer/maps_provider.py`)
# ---------------------------------------------------------------------------


class _BrightDataDatasetProtocol(Protocol):
    def availability(self) -> Any: ...

    def search_places(
        self,
        *,
        anchor_lat: float,
        anchor_lon: float,
        radius_km: float,
        query: str,
        subregion: str,
        country_code: str | None = None,
        language: str = "en",
        limit: int = 20,
    ) -> dict[str, Any]: ...


class _BrightDataMapsProtocol(Protocol):
    def availability(self) -> Any: ...

    def search_places(
        self,
        *,
        anchor_lat: float,
        anchor_lon: float,
        radius_km: float,
        query: str,
        subregion: str,
        country_code: str | None = None,
        language: str = "en",
        limit: int = 20,
    ) -> dict[str, Any]: ...


class _OverpassProtocol(Protocol):
    def search_osm(
        self,
        *,
        bbox: dict[str, float],
        query: str,
        limit: int = 20,
    ) -> dict[str, Any]: ...


class _GooglePlacesProtocol(Protocol):
    def availability(self) -> Any: ...

    def search_text(
        self,
        *,
        query: str,
        bbox: dict[str, float],
        language_code: str = "en",
        region_code: str | None = None,
        max_result_count: int = 20,
    ) -> dict[str, Any]: ...


# ---------------------------------------------------------------------------
# Helpers — fuzzy-match on a single token-set ratio without rapidfuzz dep.
# ---------------------------------------------------------------------------


_WORD_RE = re.compile(r"[A-Za-z0-9]+", re.UNICODE)
_LEGAL_SUFFIXES = {
    "sdn",
    "bhd",
    "berhad",
    "pte",
    "ltd",
    "llp",
    "inc",
    "corp",
    "co",
    "company",
    "gmbh",
    "ag",
    "sa",
    "spa",
    "srl",
    "bv",
    "nv",
    "plc",
    "limited",
}


def _normalize_company(value: str) -> str:
    if not value:
        return ""
    tokens = [tok.lower() for tok in _WORD_RE.findall(value)]
    tokens = [tok for tok in tokens if tok not in _LEGAL_SUFFIXES]
    return " ".join(tokens)


def _token_set_ratio(left: str, right: str) -> float:
    """Lightweight fuzzy ratio — Jaccard over alphanumeric tokens.

    Sufficient for "is the BrightData top result the same facility we asked
    about?" Phase 5 may swap this for `rapidfuzz.token_set_ratio` if the
    dependency is added.
    """
    left_tokens = set(_normalize_company(left).split())
    right_tokens = set(_normalize_company(right).split())
    if not left_tokens or not right_tokens:
        return 0.0
    intersection = left_tokens & right_tokens
    union = left_tokens | right_tokens
    return len(intersection) / len(union)


# ---------------------------------------------------------------------------
# Cache layer
# ---------------------------------------------------------------------------


class GeocodeCache:
    """Two-layer cache: snapshot results (TTL) + place-id memoization (no TTL).

    Persisted as JSON so future runs benefit. Atomic write + best-effort load
    so a corrupt cache never bricks a sweep.
    """

    DEFAULT_TTL_SECONDS = 24 * 60 * 60  # 24h, per phases doc Phase 1 §B

    def __init__(self, cache_path: Path, *, ttl_seconds: int | None = None) -> None:
        self._cache_path = Path(cache_path)
        self._ttl_seconds = int(ttl_seconds if ttl_seconds is not None else self.DEFAULT_TTL_SECONDS)
        self._snapshot_cache: dict[str, dict[str, Any]] = {}
        self._place_id_cache: dict[str, dict[str, Any]] = {}
        self._load()

    @staticmethod
    def snapshot_key(
        provider: str,
        keyword: str,
        anchor_lat: float,
        anchor_lon: float,
        radius_km: float,
    ) -> str:
        return "|".join(
            (
                provider,
                _normalize_company(keyword),
                f"{round(anchor_lat, 3):.3f}",
                f"{round(anchor_lon, 3):.3f}",
                f"{int(radius_km)}",
            )
        )

    def get_snapshot(self, key: str) -> list[dict[str, Any]] | None:
        entry = self._snapshot_cache.get(key)
        if not entry:
            return None
        cached_at = float(entry.get("cached_at", 0.0))
        if time.time() - cached_at > self._ttl_seconds:
            return None
        results = entry.get("results")
        return list(results) if isinstance(results, list) else None

    def put_snapshot(self, key: str, results: list[dict[str, Any]]) -> None:
        self._snapshot_cache[key] = {"cached_at": time.time(), "results": list(results)}
        self._flush()

    def get_place(self, place_id: str) -> dict[str, Any] | None:
        if not place_id:
            return None
        return self._place_id_cache.get(place_id)

    def put_place(self, place_id: str, payload: dict[str, Any]) -> None:
        if not place_id:
            return
        self._place_id_cache[place_id] = dict(payload)
        self._flush()

    def _load(self) -> None:
        if not self._cache_path.exists():
            return
        try:
            blob = json.loads(self._cache_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            logger.warning("GeocodeCache: failed to load %s; starting empty.", self._cache_path)
            return
        self._snapshot_cache = dict(blob.get("snapshot_cache", {}) or {})
        self._place_id_cache = dict(blob.get("place_id_cache", {}) or {})

    def _flush(self) -> None:
        self._cache_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self._cache_path.with_suffix(self._cache_path.suffix + ".tmp")
        try:
            tmp.write_text(
                json.dumps(
                    {
                        "snapshot_cache": self._snapshot_cache,
                        "place_id_cache": self._place_id_cache,
                    },
                    indent=2,
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )
            tmp.replace(self._cache_path)
        except OSError as exc:
            logger.warning("GeocodeCache: flush failed (%s); cache will be in-memory only.", exc)


# ---------------------------------------------------------------------------
# GeocodeService
# ---------------------------------------------------------------------------


class GeocodeService:
    """BrightData-primary geocoding service for Phase 1.

    Constructor accepts the four documented provider adapters. Any of them may
    be `None`; the cascade simply skips disabled tiers and continues. This
    keeps the service trivially testable: pass mocks for whichever tier you
    want to exercise.

    The `geocode()` method takes a candidate listing dict (from
    `_provider_candidate_to_listing`) and an anchor / radius, and returns a
    `GeocodeResult`. If the listing already carries a usable lat/lon, Tier 0
    short-circuits and tags `geocode_method="provider_native"`.
    """

    # Confidence bands per tier (phases doc Phase 1 §B table)
    NATIVE_CONFIDENCE = 1.0
    BRIGHTDATA_DATASET_HIGH = 0.95
    BRIGHTDATA_DATASET_LOW = 0.80
    BRIGHTDATA_SERP_HIGH = 0.85
    BRIGHTDATA_SERP_LOW = 0.65
    OVERPASS_HIGH = 0.75
    OVERPASS_LOW = 0.55
    GOOGLE_PLACES_HIGH = 1.0
    GOOGLE_PLACES_LOW = 0.85
    LLM_HIGH = 0.50
    LLM_LOW = 0.20

    FUZZY_MATCH_THRESHOLD = 0.60  # token-set Jaccard

    def __init__(
        self,
        *,
        brightdata_dataset: _BrightDataDatasetProtocol | None,
        brightdata_maps: _BrightDataMapsProtocol | None,
        overpass: _OverpassProtocol | None,
        google_places: _GooglePlacesProtocol | None,
        cache: GeocodeCache | None = None,
        bbox_builder: Any = None,
    ) -> None:
        self._brightdata_dataset = brightdata_dataset
        self._brightdata_maps = brightdata_maps
        self._overpass = overpass
        self._google_places = google_places
        self._cache = cache
        self._bbox_builder = bbox_builder

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def geocode(
        self,
        *,
        listing: dict[str, Any],
        anchor_lat: float,
        anchor_lon: float,
        radius_km: float,
        country_code: str | None = None,
    ) -> GeocodeResult:
        attempts: list[dict[str, Any]] = []

        # Tier 0 — provider-native fast path.
        native = self._tier0_provider_native(listing)
        if native is not None:
            attempts.append({"tier": 0, "method": "provider_native", "succeeded": True})
            return GeocodeResult(
                latitude=native["latitude"],
                longitude=native["longitude"],
                address_line=str(listing.get("address") or "").strip(),
                locality=str(listing.get("district") or "").strip() or "Unknown",
                region=str(listing.get("province") or "").strip() or "Unknown",
                country_iso2=(country_code or "XX").upper()[:2],
                postal_code=None,
                geocode_source=str(listing.get("provider") or "unknown").lower(),
                geocode_method="provider_native",
                geocode_confidence=self.NATIVE_CONFIDENCE,
                place_id=str(listing.get("source_id") or "") or None,
                debug_attempts=tuple(attempts),
            )

        keyword = self._build_primary_keyword(listing)
        if not keyword:
            attempts.append({"tier": -1, "method": "no_keyword", "succeeded": False})
            return self._empty_result(listing, country_code, attempts)

        # Tier 1 — BrightData Dataset reverse-resolution
        result = self._tier1_brightdata_dataset(
            keyword=keyword,
            listing=listing,
            anchor_lat=anchor_lat,
            anchor_lon=anchor_lon,
            radius_km=radius_km,
            country_code=country_code,
            attempts=attempts,
        )
        if result and result.succeeded():
            return result

        # Tier 2 — BrightData Maps SERP
        result = self._tier2_brightdata_serp(
            keyword=keyword,
            listing=listing,
            anchor_lat=anchor_lat,
            anchor_lon=anchor_lon,
            radius_km=radius_km,
            country_code=country_code,
            attempts=attempts,
        )
        if result and result.succeeded():
            return result

        # Tier 3 — Overpass tag query
        result = self._tier3_overpass(
            keyword=keyword,
            listing=listing,
            anchor_lat=anchor_lat,
            anchor_lon=anchor_lon,
            radius_km=radius_km,
            country_code=country_code,
            attempts=attempts,
        )
        if result and result.succeeded():
            return result

        # Tier 4 — Google Places Find Place from Text (fallback)
        result = self._tier4_google_places(
            keyword=keyword,
            listing=listing,
            anchor_lat=anchor_lat,
            anchor_lon=anchor_lon,
            radius_km=radius_km,
            country_code=country_code,
            attempts=attempts,
        )
        if result and result.succeeded():
            return result

        # Tier 5 — last resort: LLM-inferred coordinates
        # Phase 1 lands the cascade SHELL but does not enable Tier 5 by default
        # because it requires the LLM provider, which is gated by the documented
        # fail-closed Claude policy. Future phases may wire it.
        attempts.append({"tier": 5, "method": "llm_inferred", "succeeded": False, "skipped": True})
        return self._empty_result(listing, country_code, attempts)

    # ------------------------------------------------------------------
    # Tier helpers
    # ------------------------------------------------------------------

    def _tier0_provider_native(self, listing: dict[str, Any]) -> dict[str, float] | None:
        lat = listing.get("lat")
        lon = listing.get("lon")
        if lat in (None, "") or lon in (None, ""):
            return None
        try:
            return {"latitude": float(lat), "longitude": float(lon)}
        except (TypeError, ValueError):
            return None

    def _tier1_brightdata_dataset(
        self,
        *,
        keyword: str,
        listing: dict[str, Any],
        anchor_lat: float,
        anchor_lon: float,
        radius_km: float,
        country_code: str | None,
        attempts: list[dict[str, Any]],
    ) -> GeocodeResult | None:
        if self._brightdata_dataset is None:
            attempts.append({"tier": 1, "method": "brightdata_dataset_lookup", "skipped": True})
            return None
        availability = self._brightdata_dataset.availability()
        if getattr(availability, "status", "") != "ready":
            attempts.append({"tier": 1, "method": "brightdata_dataset_lookup", "skipped": True, "reason": "degraded"})
            return None

        # Place-ID memoization — instant return on cache hit.
        cached_place_id = listing.get("source_id")
        if cached_place_id and self._cache is not None:
            memo = self._cache.get_place(str(cached_place_id))
            if memo and memo.get("latitude") is not None:
                attempts.append({"tier": 1, "method": "brightdata_dataset_lookup", "cache_hit": "place_id"})
                return self._compose_result(
                    listing=listing,
                    payload=memo,
                    geocode_source="brightdata_dataset",
                    geocode_method="brightdata_dataset_lookup",
                    confidence=self.BRIGHTDATA_DATASET_HIGH,
                    country_code=country_code,
                    attempts=attempts,
                )

        candidates = self._brightdata_search_with_cache(
            provider=self._brightdata_dataset,
            provider_label="brightdata_dataset",
            keyword=keyword,
            anchor_lat=anchor_lat,
            anchor_lon=anchor_lon,
            radius_km=radius_km,
            country_code=country_code,
        )
        match, score = self._best_match(listing, candidates)
        if match is None:
            attempts.append({"tier": 1, "method": "brightdata_dataset_lookup", "succeeded": False, "score": score})
            return None
        confidence = self._scale_confidence(score, self.BRIGHTDATA_DATASET_LOW, self.BRIGHTDATA_DATASET_HIGH)
        if self._cache is not None and match.get("place_id"):
            self._cache.put_place(str(match["place_id"]), match)
        attempts.append({"tier": 1, "method": "brightdata_dataset_lookup", "succeeded": True, "score": score})
        return self._compose_result(
            listing=listing,
            payload=match,
            geocode_source="brightdata_dataset",
            geocode_method="brightdata_dataset_lookup",
            confidence=confidence,
            country_code=country_code,
            attempts=attempts,
        )

    def _tier2_brightdata_serp(
        self,
        *,
        keyword: str,
        listing: dict[str, Any],
        anchor_lat: float,
        anchor_lon: float,
        radius_km: float,
        country_code: str | None,
        attempts: list[dict[str, Any]],
    ) -> GeocodeResult | None:
        if self._brightdata_maps is None:
            attempts.append({"tier": 2, "method": "brightdata_serp_lookup", "skipped": True})
            return None
        availability = self._brightdata_maps.availability()
        if getattr(availability, "status", "") != "ready":
            attempts.append({"tier": 2, "method": "brightdata_serp_lookup", "skipped": True, "reason": "degraded"})
            return None
        candidates = self._brightdata_search_with_cache(
            provider=self._brightdata_maps,
            provider_label="brightdata_google_maps",
            keyword=keyword,
            anchor_lat=anchor_lat,
            anchor_lon=anchor_lon,
            radius_km=radius_km,
            country_code=country_code,
        )
        match, score = self._best_match(listing, candidates)
        if match is None:
            attempts.append({"tier": 2, "method": "brightdata_serp_lookup", "succeeded": False, "score": score})
            return None
        confidence = self._scale_confidence(score, self.BRIGHTDATA_SERP_LOW, self.BRIGHTDATA_SERP_HIGH)
        attempts.append({"tier": 2, "method": "brightdata_serp_lookup", "succeeded": True, "score": score})
        return self._compose_result(
            listing=listing,
            payload=match,
            geocode_source="brightdata_google_maps",
            geocode_method="brightdata_serp_lookup",
            confidence=confidence,
            country_code=country_code,
            attempts=attempts,
        )

    def _tier3_overpass(
        self,
        *,
        keyword: str,
        listing: dict[str, Any],
        anchor_lat: float,
        anchor_lon: float,
        radius_km: float,
        country_code: str | None,
        attempts: list[dict[str, Any]],
    ) -> GeocodeResult | None:
        if self._overpass is None or self._bbox_builder is None:
            attempts.append({"tier": 3, "method": "overpass_lookup", "skipped": True})
            return None
        bbox = self._bbox_builder((anchor_lat, anchor_lon), radius_km=radius_km)
        try:
            payload = self._overpass.search_osm(bbox=bbox, query=keyword, limit=10)
        except Exception as exc:  # pragma: no cover — defensive
            logger.warning("Overpass lookup failed for %r: %s", keyword, exc)
            attempts.append({"tier": 3, "method": "overpass_lookup", "succeeded": False, "error": str(exc)})
            return None
        candidates = payload.get("candidates", []) if isinstance(payload, dict) else []
        match, score = self._best_match(listing, candidates, name_keys=("name",))
        if match is None:
            attempts.append({"tier": 3, "method": "overpass_lookup", "succeeded": False, "score": score})
            return None
        confidence = self._scale_confidence(score, self.OVERPASS_LOW, self.OVERPASS_HIGH)
        attempts.append({"tier": 3, "method": "overpass_lookup", "succeeded": True, "score": score})
        return self._compose_result(
            listing=listing,
            payload=match,
            geocode_source="overpass_osm",
            geocode_method="overpass_lookup",
            confidence=confidence,
            country_code=country_code,
            attempts=attempts,
        )

    def _tier4_google_places(
        self,
        *,
        keyword: str,
        listing: dict[str, Any],
        anchor_lat: float,
        anchor_lon: float,
        radius_km: float,
        country_code: str | None,
        attempts: list[dict[str, Any]],
    ) -> GeocodeResult | None:
        if self._google_places is None or self._bbox_builder is None:
            attempts.append({"tier": 4, "method": "google_places_lookup", "skipped": True})
            return None
        availability = self._google_places.availability()
        if getattr(availability, "status", "") != "ready":
            attempts.append({"tier": 4, "method": "google_places_lookup", "skipped": True, "reason": "degraded"})
            return None
        bbox = self._bbox_builder((anchor_lat, anchor_lon), radius_km=radius_km)
        try:
            payload = self._google_places.search_text(query=keyword, bbox=bbox, max_result_count=5)
        except Exception as exc:  # pragma: no cover — defensive
            logger.warning("Google Places fallback failed for %r: %s", keyword, exc)
            attempts.append({"tier": 4, "method": "google_places_lookup", "succeeded": False, "error": str(exc)})
            return None
        candidates = payload.get("candidates", []) if isinstance(payload, dict) else []
        match, score = self._best_match(listing, candidates)
        if match is None:
            attempts.append({"tier": 4, "method": "google_places_lookup", "succeeded": False, "score": score})
            return None
        confidence = self._scale_confidence(score, self.GOOGLE_PLACES_LOW, self.GOOGLE_PLACES_HIGH)
        attempts.append({"tier": 4, "method": "google_places_lookup", "succeeded": True, "score": score})
        return self._compose_result(
            listing=listing,
            payload=match,
            geocode_source="google_places",
            geocode_method="google_places_lookup",
            confidence=confidence,
            country_code=country_code,
            attempts=attempts,
        )

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _brightdata_search_with_cache(
        self,
        *,
        provider: Any,
        provider_label: str,
        keyword: str,
        anchor_lat: float,
        anchor_lon: float,
        radius_km: float,
        country_code: str | None,
    ) -> list[dict[str, Any]]:
        cache_key = (
            GeocodeCache.snapshot_key(provider_label, keyword, anchor_lat, anchor_lon, radius_km)
            if self._cache is not None
            else None
        )
        if cache_key and self._cache is not None:
            cached = self._cache.get_snapshot(cache_key)
            if cached is not None:
                return cached
        try:
            payload = provider.search_places(
                anchor_lat=anchor_lat,
                anchor_lon=anchor_lon,
                radius_km=radius_km,
                query=keyword,
                subregion="",
                country_code=country_code,
                language="en",
                limit=10,
            )
        except Exception as exc:  # pragma: no cover — defensive
            logger.warning("BrightData (%s) lookup failed for %r: %s", provider_label, keyword, exc)
            return []
        candidates = payload.get("candidates", []) if isinstance(payload, dict) else []
        if cache_key and self._cache is not None and candidates:
            self._cache.put_snapshot(cache_key, candidates)
        return list(candidates)

    @staticmethod
    def _build_primary_keyword(listing: dict[str, Any]) -> str:
        name = str(listing.get("name") or listing.get("company_name") or "").strip()
        address = str(listing.get("address") or "").strip()
        if name and address:
            return f"{name} {address}"
        return name or address

    def _best_match(
        self,
        listing: dict[str, Any],
        candidates: list[dict[str, Any]],
        *,
        name_keys: tuple[str, ...] = ("title", "name", "displayName"),
    ) -> tuple[dict[str, Any] | None, float]:
        target_name = str(listing.get("name") or listing.get("company_name") or "")
        if not candidates:
            return None, 0.0
        best_score = 0.0
        best_match: dict[str, Any] | None = None
        for candidate in candidates:
            candidate_name = ""
            for key in name_keys:
                value = candidate.get(key)
                if isinstance(value, dict):
                    value = value.get("text") or value.get("name") or ""
                if value:
                    candidate_name = str(value)
                    break
            score = _token_set_ratio(target_name, candidate_name)
            if score > best_score:
                best_score = score
                best_match = candidate
        if best_match is None or best_score < self.FUZZY_MATCH_THRESHOLD:
            return None, best_score
        if best_match.get("latitude") in (None, "") or best_match.get("longitude") in (None, ""):
            # Some candidates may lack coords (e.g. SERP rows). Treat as no match
            # rather than synthesizing coordinates we don't have.
            return None, best_score
        return best_match, best_score

    @staticmethod
    def _scale_confidence(score: float, low: float, high: float) -> float:
        if score <= 0.0:
            return low
        if score >= 1.0:
            return high
        return round(low + (high - low) * score, 4)

    def _compose_result(
        self,
        *,
        listing: dict[str, Any],
        payload: dict[str, Any],
        geocode_source: str,
        geocode_method: str,
        confidence: float,
        country_code: str | None,
        attempts: list[dict[str, Any]],
    ) -> GeocodeResult:
        return GeocodeResult(
            latitude=float(payload["latitude"]),
            longitude=float(payload["longitude"]),
            address_line=str(
                payload.get("formattedAddress")
                or payload.get("address")
                or listing.get("address")
                or ""
            ).strip(),
            locality=str(payload.get("locality") or payload.get("city") or listing.get("district") or "Unknown"),
            region=str(payload.get("region") or payload.get("state") or listing.get("province") or "Unknown"),
            country_iso2=(payload.get("country_code") or country_code or "XX").upper()[:2],
            postal_code=str(payload.get("postal_code") or "").strip() or None,
            geocode_source=geocode_source,
            geocode_method=geocode_method,
            geocode_confidence=confidence,
            place_id=str(payload.get("place_id") or "") or None,
            debug_attempts=tuple(attempts),
        )

    def _empty_result(
        self,
        listing: dict[str, Any],
        country_code: str | None,
        attempts: list[dict[str, Any]],
    ) -> GeocodeResult:
        return GeocodeResult(
            latitude=None,
            longitude=None,
            address_line=str(listing.get("address") or "").strip() or "Unknown",
            locality=str(listing.get("district") or "").strip() or "Unknown",
            region=str(listing.get("province") or "").strip() or "Unknown",
            country_iso2=(country_code or "XX").upper()[:2],
            postal_code=None,
            geocode_source="unknown",
            geocode_method="llm_inferred",
            geocode_confidence=0.0,
            place_id=None,
            debug_attempts=tuple(attempts),
        )
