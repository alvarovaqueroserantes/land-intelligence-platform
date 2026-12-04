"""Sentinel-2 fetcher with disk caching + cassette mode (Roadmap 4.1 — Step 9).

Sits on top of the existing `_Sentinel2STACFetcher` in `facility_verifier.py`.
Adds three properties that the bare STAC fetcher lacks:

  1. **Disk cache** — STAC responses are pinned to `cache/sentinel/` for a
     configurable TTL (default 7 days, matching Sentinel-2's revisit
     cadence). A second run against the same lat/lon within the TTL
     window reads the cached JSON instead of paying for a new STAC call.

  2. **Cassette mode** — when `REOS_SENTINEL_CASSETTE_DIR` is set, all
     reads go to that directory. This makes CI deterministic: tests
     ship `tests/fixtures/sentinel/*.json` cassettes and the fetcher
     replays them verbatim, with no network access.

  3. **Stable cache keys** — lat/lon are quantised to a 4-decimal grid
     (~11m at the equator) so candidates clustered within an industrial
     site share cached imagery, multiplying the hit rate.

The fetcher conforms to the existing `SatelliteImageFetcher` Protocol so
it drops into `FacilityVerifier` without any contract change.

Reference: docs-vault:docs/08-knowledge/wtb/improvement-plan/2026-05-18_research-roadmap.md §4.1.
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from src.agentic_layer.services.facility_verifier import (
    SatelliteImage,
    SatelliteImageFetcher,
    _Sentinel2STACFetcher,
)
from src.config.settings import config

logger = logging.getLogger(__name__)


DEFAULT_CACHE_TTL_DAYS = 7
DEFAULT_GRID_DECIMAL_PLACES = 4  # ~11m at the equator → industrial-site scale


def _resolve_cassette_dir() -> Path | None:
    """Read `REOS_SENTINEL_CASSETTE_DIR` and return it if set + exists.

    Cassette mode disables network access entirely — the fetcher reads
    only from this directory. Used in CI for deterministic tests.
    """
    raw = os.getenv("REOS_SENTINEL_CASSETTE_DIR")
    if not raw or not raw.strip():
        return None
    path = Path(raw.strip()).expanduser()
    if not path.exists() or not path.is_dir():
        logger.warning(
            "REOS_SENTINEL_CASSETTE_DIR=%s does not exist; cassette mode disabled.",
            path,
        )
        return None
    return path


def _resolve_cache_dir() -> Path:
    """Default cache dir: `<config.Paths.CACHE_DIR>/sentinel/`."""
    raw = (os.getenv("REOS_SENTINEL_CACHE_DIR") or "").strip()
    if raw:
        return Path(raw).expanduser()
    return Path(config.Paths.CACHE_DIR) / "sentinel"


def _resolve_cache_ttl_days() -> int:
    raw = os.getenv("REOS_SENTINEL_CACHE_TTL_DAYS")
    try:
        return max(1, int(raw)) if raw and raw.strip() else DEFAULT_CACHE_TTL_DAYS
    except (TypeError, ValueError):
        return DEFAULT_CACHE_TTL_DAYS


def _cache_key(lat: float, lon: float, *, grid_decimals: int = DEFAULT_GRID_DECIMAL_PLACES) -> str:
    """Deterministic cache key for a (lat, lon) point.

    Quantises both coordinates to `grid_decimals` decimal places so two
    candidates within ~11m share the same key.
    """
    try:
        qlat = round(float(lat), grid_decimals)
        qlon = round(float(lon), grid_decimals)
    except (TypeError, ValueError):
        qlat, qlon = 0.0, 0.0
    raw = f"{qlat:.{grid_decimals}f}_{qlon:.{grid_decimals}f}"
    digest = hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]
    return f"{qlat:.{grid_decimals}f}_{qlon:.{grid_decimals}f}_{digest}"


@dataclass(frozen=True)
class CachedSentinelRecord:
    """The shape persisted to cache/cassette JSON files.

    Mirrors `SatelliteImage` but uses ISO strings for timestamps so the
    JSON is human-readable and roundtrips cleanly through `json.load`.
    """

    image_id: str
    captured_at_iso: str
    thumbnail_url: str | None
    raw_payload: dict[str, Any]
    cached_at_iso: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "image_id": self.image_id,
            "captured_at": self.captured_at_iso,
            "thumbnail_url": self.thumbnail_url,
            "raw_payload": dict(self.raw_payload or {}),
            "cached_at": self.cached_at_iso,
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "CachedSentinelRecord":
        return cls(
            image_id=str(payload.get("image_id") or ""),
            captured_at_iso=str(payload.get("captured_at") or ""),
            thumbnail_url=payload.get("thumbnail_url"),
            raw_payload=dict(payload.get("raw_payload") or {}),
            cached_at_iso=str(payload.get("cached_at") or ""),
        )

    def to_satellite_image(self) -> SatelliteImage:
        try:
            captured = datetime.fromisoformat(self.captured_at_iso.replace("Z", "+00:00"))
        except (TypeError, ValueError):
            captured = datetime.now(timezone.utc)
        return SatelliteImage(
            image_id=self.image_id,
            captured_at=captured,
            thumbnail_url=self.thumbnail_url,
            raw_payload=dict(self.raw_payload or {}),
        )


class CachedSentinel2Fetcher:
    """Disk-cached + cassette-replay wrapper around `_Sentinel2STACFetcher`.

    Conforms to the `SatelliteImageFetcher` Protocol:

      - `name` discriminator on the verifier telemetry
      - `fetch(lat, lon, candidate_id)` returns a `SatelliteImage` or None

    Behaviour:
      1. If `REOS_SENTINEL_CASSETTE_DIR` is set, ALL reads go through that
         directory (no network calls). Tests use this for determinism.
      2. Otherwise, check `cache/sentinel/<key>.json`. If present AND not
         older than the configured TTL, return the cached record.
      3. Otherwise, delegate to the upstream fetcher (the STAC client) and
         persist the result to cache before returning it.

    A `None` upstream result is NOT cached — we want a subsequent run to
    retry rather than persisting a negative result.
    """

    name = "sentinel2_cached"

    def __init__(
        self,
        *,
        upstream: SatelliteImageFetcher | None = None,
        cache_dir: Path | None = None,
        cassette_dir: Path | None = None,
        ttl_days: int | None = None,
        grid_decimals: int = DEFAULT_GRID_DECIMAL_PLACES,
    ) -> None:
        self._upstream = upstream or _Sentinel2STACFetcher()
        self._cache_dir = (cache_dir or _resolve_cache_dir()).expanduser()
        self._cassette_dir = cassette_dir if cassette_dir is not None else _resolve_cassette_dir()
        self._ttl_days = int(ttl_days) if ttl_days is not None else _resolve_cache_ttl_days()
        self._grid_decimals = int(grid_decimals)

    @property
    def cassette_mode(self) -> bool:
        return self._cassette_dir is not None

    @property
    def cache_dir(self) -> Path:
        return self._cache_dir

    @property
    def upstream(self) -> SatelliteImageFetcher:
        return self._upstream

    # ── Disk I/O ──────────────────────────────────────────────────────

    def _cache_path(self, lat: float, lon: float) -> Path:
        key = _cache_key(lat, lon, grid_decimals=self._grid_decimals)
        return self._cache_dir / f"{key}.json"

    def _cassette_path(self, lat: float, lon: float) -> Path | None:
        if self._cassette_dir is None:
            return None
        key = _cache_key(lat, lon, grid_decimals=self._grid_decimals)
        return self._cassette_dir / f"{key}.json"

    def _read_record(self, path: Path) -> CachedSentinelRecord | None:
        if not path.exists():
            return None
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            logger.warning("CachedSentinel2Fetcher: corrupt cache file %s (%s)", path, exc)
            return None
        if not isinstance(payload, dict):
            return None
        return CachedSentinelRecord.from_dict(payload)

    def _write_record(self, path: Path, record: CachedSentinelRecord) -> None:
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(
                json.dumps(record.to_dict(), indent=2, default=str),
                encoding="utf-8",
            )
        except OSError as exc:
            logger.warning("CachedSentinel2Fetcher: failed to write cache %s (%s)", path, exc)

    @staticmethod
    def _is_fresh(record: CachedSentinelRecord, ttl_days: int) -> bool:
        if not record.cached_at_iso:
            return False
        try:
            cached_at = datetime.fromisoformat(record.cached_at_iso.replace("Z", "+00:00"))
        except (TypeError, ValueError):
            return False
        age = (datetime.now(timezone.utc) - cached_at).total_seconds() / 86400.0
        return age <= ttl_days

    # ── Public fetch ──────────────────────────────────────────────────

    def fetch(
        self, *, lat: float, lon: float, candidate_id: str
    ) -> SatelliteImage | None:
        # Cassette mode: read-only from fixtures. No network, no cache write.
        cassette_path = self._cassette_path(lat, lon)
        if cassette_path is not None:
            record = self._read_record(cassette_path)
            if record is None:
                logger.debug(
                    "CachedSentinel2Fetcher: cassette miss for %s (lat=%.4f, lon=%.4f)",
                    candidate_id, lat, lon,
                )
                return None
            return record.to_satellite_image()

        # Live mode: check disk cache first.
        cache_path = self._cache_path(lat, lon)
        record = self._read_record(cache_path)
        if record is not None and self._is_fresh(record, self._ttl_days):
            return record.to_satellite_image()

        # Cache miss → delegate to upstream.
        image = self._upstream.fetch(lat=lat, lon=lon, candidate_id=candidate_id)
        if image is None:
            return None
        # Persist for the next run.
        captured_iso = (
            image.captured_at.astimezone(timezone.utc).isoformat()
            if isinstance(image.captured_at, datetime)
            else datetime.now(timezone.utc).isoformat()
        )
        record_to_persist = CachedSentinelRecord(
            image_id=image.image_id,
            captured_at_iso=captured_iso,
            thumbnail_url=image.thumbnail_url,
            raw_payload=dict(image.raw_payload or {}),
            cached_at_iso=datetime.now(timezone.utc).isoformat(),
        )
        self._write_record(cache_path, record_to_persist)
        return image


__all__ = (
    "CachedSentinel2Fetcher",
    "CachedSentinelRecord",
    "DEFAULT_CACHE_TTL_DAYS",
    "DEFAULT_GRID_DECIMAL_PLACES",
    "_cache_key",
    "_resolve_cassette_dir",
    "_resolve_cache_dir",
    "_resolve_cache_ttl_days",
)
