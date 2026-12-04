"""Google reverse-geocoder (A4) — lat/lon → country ISO-2, land detection.

Used by the Autonomous Land Swarm's region sampler to (a) drop open-ocean
cells precisely (Google returns no country offshore) and (b) tag each region
with its real country, which sharpens A2 per-region type detection + KG seeding.

Key-gated (`GOOGLE_GEOCODING_API_KEY` → `GOOGLE_PLACES_API_KEY` → `GOOGLE_MAPS_API_KEY`)
and disk-cached: one call per cell, content-addressed by rounded (lat, lon), so a
full planet walk geocodes each cell once and never again. Uses the shared
`tls_verify()` HTTP policy. When no key is configured, :meth:`available` is False
and callers fall back to the offline bbox land filter.
"""

from __future__ import annotations

import json
import os
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx

from src.config.logger import get_logger
from src.config.settings import config
from src.runtime.net import tls_verify

logger = get_logger("Swarm.ReverseGeocoder")

_OCEAN_SENTINEL = ""  # cached value meaning "no country here" (ocean / unresolved)


@dataclass(frozen=True)
class ReverseGeocode:
    """The address components for a coordinate, from the Geocoding API."""

    country_iso2: str | None = None
    locality: str | None = None
    region: str | None = None
    formatted_address: str | None = None
    place_id: str | None = None


def _clean_env(*keys: str) -> str | None:
    for key in keys:
        value = os.getenv(key, "").strip().strip('"').strip("'")
        if value:
            return value
    return None


class GoogleReverseGeocoder:
    """Reverse-geocodes a coordinate to a country ISO-2 (or None offshore)."""

    endpoint = "https://maps.googleapis.com/maps/api/geocode/json"

    def __init__(
        self,
        *,
        api_key: str | None = None,
        cache_path: Path | None = None,
        timeout_seconds: float | None = None,
        precision: int = 2,
    ) -> None:
        self.api_key = api_key or _clean_env(
            "GOOGLE_GEOCODING_API_KEY", "GOOGLE_PLACES_API_KEY", "GOOGLE_MAPS_API_KEY"
        )
        self.timeout_seconds = float(
            timeout_seconds
            if timeout_seconds is not None
            else os.getenv("REOS_GOOGLE_PLACES_TIMEOUT_SECONDS", "30")
        )
        self._precision = int(precision)
        self._cache_path = cache_path or (
            config.Paths.CACHE_DIR / "google_geocode" / "reverse.json"
        )
        self._rich_cache_path = self._cache_path.with_name("reverse_rich.json")
        self._lock = threading.RLock()
        self._cache: dict[str, str] = self._load_cache()
        self._rich_cache: dict[str, dict[str, Any]] = self._load_rich_cache()

    def available(self) -> bool:
        return bool(self.api_key)

    # ── cache ─────────────────────────────────────────────────────────────────

    def _key(self, lat: float, lon: float) -> str:
        return f"{round(lat, self._precision)},{round(lon, self._precision)}"

    def _load_cache(self) -> dict[str, str]:
        try:
            if self._cache_path.exists():
                data = json.loads(self._cache_path.read_text(encoding="utf-8"))
                return {str(k): str(v) for k, v in data.items()} if isinstance(data, dict) else {}
        except Exception as exc:  # noqa: BLE001
            logger.warning("Reverse-geocode cache unreadable (%s) — starting fresh.", exc)
        return {}

    def _persist_cache(self) -> None:
        try:
            self._cache_path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self._cache_path.with_suffix(".json.tmp")
            tmp.write_text(json.dumps(self._cache), encoding="utf-8")
            os.replace(tmp, self._cache_path)
        except Exception as exc:  # noqa: BLE001 — cache write must never be fatal
            logger.debug("Reverse-geocode cache write skipped: %s", exc)

    # ── lookup ────────────────────────────────────────────────────────────────

    def country_of(self, lat: float, lon: float) -> str | None:
        """Return the ISO-2 country at (lat, lon), or None if offshore /
        unavailable. Cached; one HTTP call per unique rounded coordinate."""
        if not self.available():
            return None
        cache_key = self._key(lat, lon)
        with self._lock:
            if cache_key in self._cache:
                return self._cache[cache_key] or None

        iso2 = self._fetch_country(lat, lon)
        with self._lock:
            self._cache[cache_key] = iso2 or _OCEAN_SENTINEL
            self._persist_cache()
        return iso2

    def _fetch_country(self, lat: float, lon: float) -> str | None:
        params = {
            "latlng": f"{lat},{lon}",
            "result_type": "country",
            "key": self.api_key or "",
        }
        try:
            with httpx.Client(timeout=self.timeout_seconds, verify=tls_verify()) as client:
                response = client.get(self.endpoint, params=params)
            response.raise_for_status()
            body = response.json()
        except Exception as exc:  # noqa: BLE001 — transient errors → treat as unresolved
            logger.warning("Reverse geocode failed for %s,%s: %s", lat, lon, exc)
            return None
        return self._extract_iso2(body)

    @staticmethod
    def _extract_iso2(body: dict[str, Any]) -> str | None:
        if not isinstance(body, dict) or body.get("status") != "OK":
            return None
        for result in body.get("results", []) or []:
            for component in result.get("address_components", []) or []:
                if "country" in (component.get("types") or []):
                    short = str(component.get("short_name") or "").strip().upper()
                    if len(short) == 2:
                        return short
        return None

    # ── full address resolution (locality / region / formatted address) ─────────

    def _load_rich_cache(self) -> dict[str, dict[str, Any]]:
        try:
            if self._rich_cache_path.exists():
                data = json.loads(self._rich_cache_path.read_text(encoding="utf-8"))
                return {str(k): dict(v) for k, v in data.items()} if isinstance(data, dict) else {}
        except Exception as exc:  # noqa: BLE001
            logger.warning("Reverse-geocode rich cache unreadable (%s) — starting fresh.", exc)
        return {}

    def _persist_rich_cache(self) -> None:
        try:
            self._rich_cache_path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self._rich_cache_path.with_suffix(".json.tmp")
            tmp.write_text(json.dumps(self._rich_cache), encoding="utf-8")
            os.replace(tmp, self._rich_cache_path)
        except Exception as exc:  # noqa: BLE001 — cache write must never be fatal
            logger.debug("Reverse-geocode rich cache write skipped: %s", exc)

    def resolve(self, lat: float, lon: float) -> ReverseGeocode | None:
        """Reverse-geocode (lat, lon) to full address components — country,
        locality (city/town), region (admin-1), formatted address, place_id.

        Cached separately from :meth:`country_of` (one HTTP call per unique
        rounded coordinate). Returns ``None`` when unavailable / offshore."""
        if not self.available():
            return None
        cache_key = self._key(lat, lon)
        with self._lock:
            if cache_key in self._rich_cache:
                cached = self._rich_cache[cache_key]
                return ReverseGeocode(**cached) if cached else None

        body = self._fetch_full(lat, lon)
        resolved = self._extract_components(body) if body else None
        with self._lock:
            self._rich_cache[cache_key] = resolved.__dict__ if resolved else {}
            self._persist_rich_cache()
        return resolved

    def _fetch_full(self, lat: float, lon: float) -> dict[str, Any] | None:
        params = {"latlng": f"{lat},{lon}", "key": self.api_key or ""}
        try:
            with httpx.Client(timeout=self.timeout_seconds, verify=tls_verify()) as client:
                response = client.get(self.endpoint, params=params)
            response.raise_for_status()
            return response.json()
        except Exception as exc:  # noqa: BLE001 — transient errors → unresolved
            logger.warning("Reverse geocode (full) failed for %s,%s: %s", lat, lon, exc)
            return None

    @staticmethod
    def _extract_components(body: dict[str, Any]) -> ReverseGeocode | None:
        if not isinstance(body, dict) or body.get("status") != "OK":
            return None
        results = body.get("results") or []
        if not results:
            return None
        # Collapse every result's components into a type → long/short lookup,
        # preferring the most specific (first) result for the formatted string.
        long_by_type: dict[str, str] = {}
        short_by_type: dict[str, str] = {}
        for result in results:
            for component in result.get("address_components", []) or []:
                long_name = str(component.get("long_name") or "").strip()
                short_name = str(component.get("short_name") or "").strip()
                for kind in component.get("types") or []:
                    long_by_type.setdefault(kind, long_name)
                    short_by_type.setdefault(kind, short_name)

        country_iso2 = (short_by_type.get("country") or "").upper() or None
        if country_iso2 and len(country_iso2) != 2:
            country_iso2 = None
        # Locality: prefer city/town; fall back through finer admin divisions.
        locality = next(
            (
                long_by_type[k]
                for k in ("locality", "postal_town", "sublocality", "administrative_area_level_2")
                if long_by_type.get(k)
            ),
            None,
        )
        region = long_by_type.get("administrative_area_level_1") or None
        first = results[0] if isinstance(results[0], dict) else {}
        formatted = str(first.get("formatted_address") or "").strip() or None
        place_id = str(first.get("place_id") or "").strip() or None
        if not any((country_iso2, locality, region, formatted, place_id)):
            return None
        return ReverseGeocode(
            country_iso2=country_iso2,
            locality=locality,
            region=region,
            formatted_address=formatted,
            place_id=place_id,
        )


__all__ = ["GoogleReverseGeocoder", "ReverseGeocode"]
