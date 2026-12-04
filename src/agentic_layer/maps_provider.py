"""Provider abstraction for staged Google-Maps-style sourcing."""
from __future__ import annotations

import logging
import os
import time
import urllib.parse
from dataclasses import dataclass
from typing import Any

import httpx

from src.runtime.net import tls_verify

logger = logging.getLogger(__name__)


def _clean_env(*keys: str) -> str | None:
    for key in keys:
        value = os.getenv(key, "").strip().strip('"').strip("'")
        if value:
            return value
    return None


def brightdata_retired() -> bool:
    """Whether BrightData is retired (the 2026-06-04 default).

    The platform substitutes **Google Places** (discovery) + **Google Place
    Details** (enrichment) + **Overpass/OSM** (free safety net), and keeps
    **Brave** for web evidence. BrightData failed *silently* in production
    (run ``20260602T160535Z`` returned zero records despite 590× HTTP 200), so
    it is off by default. Every BrightData provider's :meth:`availability`
    reports ``degraded`` while retired, which removes it from the discovery
    cascade, the enrichment seam, and the geocoding cascade at once (all three
    gate on ``availability().status == "ready"``). Set ``REOS_BRIGHTDATA_ENABLED=1``
    to opt back in.
    """
    return os.getenv("REOS_BRIGHTDATA_ENABLED", "0").strip().lower() not in {
        "1", "true", "yes", "on",
    }


def _brightdata_retired_availability(provider_name: str) -> ProviderAvailability:
    return ProviderAvailability(
        provider=provider_name,
        configured=False,
        status="degraded",
        message=(
            "BrightData is retired (REOS_BRIGHTDATA_ENABLED=0). Discovery uses "
            "Google Places + Overpass; enrichment uses Google Place Details. "
            "Set REOS_BRIGHTDATA_ENABLED=1 to re-enable."
        ),
    )


def _radius_km_to_zoom_level(radius_km: float) -> int:
    """Map a search radius (km) to a Google Maps tile zoom level (1–21).

    BrightData's `discover_by=location` mode takes a `zoom_level` instead of
    a radius. The Mercator-tile heuristic at the equator:

        zoom 14 ≈   2 km radius coverage
        zoom 13 ≈   5 km
        zoom 12 ≈  10 km
        zoom 11 ≈  25 km
        zoom 10 ≈  50 km
        zoom  9 ≈ 100 km

    We pick the tightest zoom that still covers the requested radius, so
    the trigger doesn't over-fetch (BrightData bills per record discovered).
    """
    if radius_km <= 0:
        return 14
    if radius_km <= 3:
        return 14
    if radius_km <= 7:
        return 13
    if radius_km <= 15:
        return 12
    if radius_km <= 35:
        return 11
    if radius_km <= 70:
        return 10
    if radius_km <= 150:
        return 9
    return 8


@dataclass(frozen=True)
class ProviderAvailability:
    provider: str
    configured: bool
    status: str
    message: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "provider": self.provider,
            "configured": self.configured,
            "status": self.status,
            "message": self.message,
        }


class BrightDataMapsProvider:
    """Thin provider wrapper around an env-configured Bright Data Maps endpoint."""

    provider_name = "brightdata_google_maps"
    default_endpoint = "https://api.brightdata.com/request"
    default_zone = "serp_api1"

    def __init__(self) -> None:
        self.api_key = _clean_env("REOS_BRIGHTDATA_API_KEY", "BRIGHTDATA_API_KEY")
        self.endpoint = _clean_env("REOS_BRIGHTDATA_MAPS_ENDPOINT", "BRIGHTDATA_MAPS_ENDPOINT") or self.default_endpoint
        self.zone = _clean_env("REOS_BRIGHTDATA_ZONE", "BRIGHTDATA_ZONE") or self.default_zone
        self.timeout_seconds = float(os.getenv("REOS_BRIGHTDATA_TIMEOUT_SECONDS", "45"))

    def availability(self) -> ProviderAvailability:
        if brightdata_retired():
            return _brightdata_retired_availability(self.provider_name)
        if not self.api_key:
            return ProviderAvailability(
                provider=self.provider_name,
                configured=False,
                status="degraded",
                message="Bright Data maps provider is unavailable because REOS_BRIGHTDATA_API_KEY / BRIGHTDATA_API_KEY is missing.",
            )
        return ProviderAvailability(
            provider=self.provider_name,
            configured=True,
            status="ready",
            message=f"Bright Data maps provider is configured via {self.endpoint}.",
        )

    @staticmethod
    def _coerce_listings(payload: Any) -> list[dict[str, Any]]:
        if isinstance(payload, list):
            return [item for item in payload if isinstance(item, dict)]
        if isinstance(payload, dict):
            for key in ("results", "items", "listings", "data", "places", "snack_pack", "local"):
                value = payload.get(key)
                if isinstance(value, list):
                    return [item for item in value if isinstance(item, dict)]
        return []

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
    ) -> dict[str, Any]:
        availability = self.availability()
        if availability.status != "ready":
            return {
                **availability.to_dict(),
                "query": query,
                "subregion": subregion,
                "candidates": [],
            }

        maps_query = urllib.parse.quote(f"{query} {subregion}".strip())
        query_suffix = f"?hl={language}"
        if country_code:
            query_suffix = f"?gl={country_code.lower()}&hl={language}"
        maps_url = (
            f"https://www.google.com/maps/search/{maps_query}/"
            f"@{float(anchor_lat):.5f},{float(anchor_lon):.5f},12z"
            f"{query_suffix}"
        )
        request_payload = {
            "zone": self.zone,
            "url": maps_url,
            "format": "json",
            "method": "GET",
            "data_format": "json",
        }
        if country_code:
            request_payload["country"] = country_code.lower()

        try:
            with httpx.Client(timeout=self.timeout_seconds, verify=tls_verify()) as client:
                response = client.post(
                    self.endpoint or "",
                    headers={
                        "Authorization": f"Bearer {self.api_key}",
                        "Content-Type": "application/json",
                    },
                    json=request_payload,
                )
            response.raise_for_status()
            payload = response.json()
        except httpx.HTTPStatusError as exc:
            try:
                body = exc.response.text
            except Exception:
                body = ""
            return {
                "provider": self.provider_name,
                "configured": True,
                "status": "error",
                "message": f"Bright Data request failed with HTTP {exc.response.status_code}: {body or exc}",
                "query": query,
                "subregion": subregion,
                "candidates": [],
            }
        except httpx.HTTPError as exc:
            return {
                "provider": self.provider_name,
                "configured": True,
                "status": "error",
                "message": f"Bright Data request failed: {exc}",
                "query": query,
                "subregion": subregion,
                "candidates": [],
            }
        except Exception as exc:  # pragma: no cover - defensive runtime protection
            return {
                "provider": self.provider_name,
                "configured": True,
                "status": "error",
                "message": f"Bright Data request failed: {exc}",
                "query": query,
                "subregion": subregion,
                "candidates": [],
            }

        return {
            "provider": self.provider_name,
            "configured": True,
            "status": "ok",
            "message": "Bright Data search completed.",
            "query": query,
            "subregion": subregion,
            "radius_km": float(radius_km),
            "endpoint": self.endpoint,
            "zone": self.zone,
            "candidates": self._coerce_listings(payload),
        }


class BrightDataDatasetProvider:
    """BrightData Dataset API — structured Google Maps business listings.

    Empirically confirmed URLs (probed against the live API 2026-05-11):

      • Trigger (async):  POST /datasets/v3/trigger      → 200, {"snapshot_id": ...}
      • Scrape  (sync):   POST /datasets/v3/scrape       → 200 with inline data
                                                          OR 202 {"snapshot_id": ...}
                                                          when the underlying scrape exceeds
                                                          the sync timeout (~60s).
      • Monitor:          GET  /datasets/v3/progress/{snapshot_id}     → status
      • Download:         GET  /datasets/v3/snapshot/{snapshot_id}     ← SINGULAR
                          ?format=json                                 → records

    Previous code used `/datasets/v3/snapshots/{id}` (plural) for both monitor
    and download — those return 404 "Cannot GET". This produced silent empty
    results across every sweep until a probe exposed it (run 20260511T105902Z).

    Uses BRIGHTDATA_API_KEY (UUID-format Bearer token). The 12-char
    scraping-browser proxy password is NOT a valid API token here.
    """

    provider_name = "brightdata_dataset"
    _scrape_url = "https://api.brightdata.com/datasets/v3/scrape"  # sync attempt
    _trigger_url = "https://api.brightdata.com/datasets/v3/trigger"  # async start
    _progress_url = "https://api.brightdata.com/datasets/v3/progress"  # status (singular)
    _download_url = "https://api.brightdata.com/datasets/v3/snapshot"  # results (singular!)
    _default_dataset_id = "gd_m8ebnr0q2qlklc02fz"

    def __init__(self) -> None:
        self.api_key = _clean_env("BRIGHTDATA_API_KEY", "REOS_BRIGHTDATA_DATASET_API_KEY")
        self.dataset_id = (
            _clean_env("BRIGHTDATA_DATASET_ID", "REOS_BRIGHTDATA_DATASET_ID") or self._default_dataset_id
        )
        self.timeout_seconds = float(os.getenv("REOS_BRIGHTDATA_DATASET_TIMEOUT_SECONDS", "120"))
        self.poll_interval = float(os.getenv("REOS_BRIGHTDATA_POLL_INTERVAL_SECONDS", "5.0"))
        # Exponential backoff caps the polling rate so a 12-minute
        # snapshot doesn't burn ~150 progress requests at the fixed
        # 5s cadence — confirmed in run 20260519: snapshot
        # sd_mpba4p8w1qj3hjt0t9 took 53 polls over ~5 minutes at the
        # old fixed cadence. With these defaults (5s → 30s, ×1.5) the
        # same snapshot completes in ~14 polls.
        self.poll_interval_max = float(
            os.getenv("REOS_BRIGHTDATA_POLL_INTERVAL_MAX_SECONDS", "30.0")
        )
        self.poll_backoff_multiplier = float(
            os.getenv("REOS_BRIGHTDATA_POLL_BACKOFF_MULTIPLIER", "1.5")
        )
        # BrightData Google-Maps-Places discovery snapshots routinely
        # take 3-12 minutes for multi-keyword batches. Confirmed against
        # snapshot sd_mp142hym1ehn7ysiar 2026-05-11: 5 keywords took 727s
        # (~12 min) to complete. 900s = 15 min gives the documented
        # worst case enough headroom without unbounded waits.
        self.max_wait_seconds = float(os.getenv("REOS_BRIGHTDATA_MAX_WAIT_SECONDS", "900"))

    def _next_poll_interval(self, current: float) -> float:
        """Grow the poll interval by `poll_backoff_multiplier`, capped at
        `poll_interval_max`. Returns the new interval to use next iteration.
        """
        bumped = max(self.poll_interval, current) * self.poll_backoff_multiplier
        return min(bumped, self.poll_interval_max)

    def _headers(self) -> dict[str, str]:
        return {"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"}

    def availability(self) -> ProviderAvailability:
        if brightdata_retired():
            return _brightdata_retired_availability(self.provider_name)
        if not self.api_key:
            return ProviderAvailability(
                provider=self.provider_name,
                configured=False,
                status="degraded",
                message="BrightData Dataset provider unavailable: BRIGHTDATA_API_KEY missing.",
            )
        return ProviderAvailability(
            provider=self.provider_name,
            configured=True,
            status="ready",
            message=f"BrightData Dataset provider configured (dataset: {self.dataset_id}).",
        )

    def _trigger(
        self,
        *,
        keyword: str,
        lat: float,
        lon: float,
        radius_km: float,
        country_code: str | None,
        limit: int,
    ) -> str | None:
        # BrightData Google-Maps-Places "discover_new by location" schema —
        # confirmed by the example BrightData supplied for this dataset:
        #   POST /datasets/v3/trigger
        #     ?dataset_id=<id>&notify=false&include_errors=true
        #     &type=discover_new&discover_by=location
        #   Body: [{country: "<ISO-2 upper>", lat: <float>, long: <float>,
        #           zoom_level: <int 1-21>, keyword: "<str>"}]
        # Notes: field is `long` (not `lon`), country is uppercase ISO-2,
        # geographic scope is a zoom level rather than a radius in meters.
        input_record: dict[str, Any] = {
            "keyword": keyword,
            "lat": float(lat),
            "long": float(lon),
            "zoom_level": _radius_km_to_zoom_level(radius_km),
        }
        if country_code:
            input_record["country"] = country_code.upper()[:2]

        params: dict[str, str] = {
            "dataset_id": self.dataset_id,
            "notify": "false",
            "include_errors": "true",
            "type": "discover_new",
            "discover_by": "location",
        }
        if limit > 0:
            params["limit_per_input"] = str(limit)

        try:
            with httpx.Client(timeout=self.timeout_seconds, verify=tls_verify()) as client:
                response = client.post(
                    self._trigger_url,
                    headers=self._headers(),
                    params=params,
                    json=[input_record],
                )
            response.raise_for_status()
            data = response.json()
            snapshot_id = str(data.get("snapshot_id") or "").strip()
            return snapshot_id or None
        except httpx.HTTPStatusError as exc:
            body = ""
            try:
                body = exc.response.text[:300]
            except Exception:
                pass
            logger.warning(
                "BrightData trigger HTTP %s for keyword=%r: %s",
                exc.response.status_code, keyword, body,
            )
            return None
        except Exception as exc:
            logger.warning("BrightData trigger failed for keyword=%r: %s", keyword, exc)
            return None

    def _poll_ready(self, snapshot_id: str) -> bool:
        """Poll `/datasets/v3/progress/{snapshot_id}` until status == "ready".

        Returns True once the snapshot is downloadable, False on terminal
        failure or timeout. Empirically: a small Google Maps Places
        discovery snapshot becomes ready in ~30-90s; the default
        max_wait_seconds=120 catches the common case.

        Phase 17.8-D — partial-fetch fallback. Once the snapshot has been
        running ≥ `REOS_BRIGHTDATA_PARTIAL_FETCH_AFTER_SECONDS` (default
        600s) AND the progress endpoint reports `rows_collected > 0`,
        treat the snapshot as ready-enough. Caller `_fetch(...)` will
        download whatever rows are available — run 20260511T152803Z's
        100km tier sat at `status=running` for 900s and contributed 0
        records; with this fallback the same snapshot delivers the
        ~200+ rows that had already accumulated.
        """
        deadline = time.monotonic() + self.max_wait_seconds
        partial_fetch_after = float(
            os.getenv("REOS_BRIGHTDATA_PARTIAL_FETCH_AFTER_SECONDS", "600")
        )
        partial_deadline = time.monotonic() + partial_fetch_after
        last_status = "unknown"
        current_interval = self.poll_interval
        while time.monotonic() < deadline:
            try:
                with httpx.Client(timeout=15.0, verify=tls_verify()) as client:
                    response = client.get(
                        f"{self._progress_url}/{snapshot_id}",
                        headers=self._headers(),
                    )
                response.raise_for_status()
                payload = response.json()
                last_status = str(payload.get("status", "")).lower()
                if last_status == "ready":
                    return True
                if last_status in {"failed", "cancelled", "error"}:
                    logger.warning(
                        "BrightData snapshot %s terminal status=%s payload=%s",
                        snapshot_id, last_status, str(payload)[:200],
                    )
                    return False
                # Phase 17.8-D — partial-fetch path. Once we're past the
                # `partial_deadline` AND BrightData says rows have been
                # collected, accept what's ready rather than waiting out
                # the full `max_wait_seconds`. The download endpoint
                # serves an in-progress snapshot's accumulated rows.
                if time.monotonic() >= partial_deadline:
                    rows_collected = int(
                        payload.get("rows_collected")
                        or payload.get("records_collected")
                        or payload.get("records")
                        or 0
                    )
                    if rows_collected > 0:
                        logger.warning(
                            "BrightData snapshot %s still %s after %.0fs but has "
                            "%d rows ready — partial-fetch path accepting in-flight snapshot.",
                            snapshot_id, last_status, partial_fetch_after, rows_collected,
                        )
                        return True
            except httpx.HTTPStatusError as exc:
                logger.warning(
                    "BrightData /progress/%s returned HTTP %s",
                    snapshot_id, exc.response.status_code,
                )
                return False
            except Exception as exc:
                logger.debug("BrightData poll transient error: %s", exc)
            time.sleep(current_interval)
            current_interval = self._next_poll_interval(current_interval)
        logger.warning(
            "BrightData snapshot %s did not become ready within %.0fs (last status=%s)",
            snapshot_id, self.max_wait_seconds, last_status,
        )
        return False

    def _fetch(self, snapshot_id: str, limit: int) -> list[dict[str, Any]]:
        """Download a ready snapshot via `/datasets/v3/snapshot/{id}` (singular!)."""
        try:
            with httpx.Client(timeout=60.0, verify=tls_verify()) as client:
                response = client.get(
                    f"{self._download_url}/{snapshot_id}",
                    headers=self._headers(),
                    params={"format": "json"},
                )
            response.raise_for_status()
            data = response.json()
        except httpx.HTTPStatusError as exc:
            logger.warning(
                "BrightData /snapshot/%s returned HTTP %s: %s",
                snapshot_id, exc.response.status_code, str(exc.response.text)[:200],
            )
            return []
        except Exception as exc:
            logger.warning("BrightData fetch failed for %s: %s", snapshot_id, exc)
            return []

        records: list[Any] = []
        if isinstance(data, list):
            records = data
        elif isinstance(data, dict):
            for key in ("records", "data", "results", "items"):
                candidate = data.get(key)
                if isinstance(candidate, list):
                    records = candidate
                    break
        return [r for r in records if isinstance(r, dict)][:limit if limit > 0 else len(records)]

    def _scrape_sync(
        self,
        inputs: list[dict[str, Any]],
        *,
        limit_per_input: int,
        sync_timeout: float = 120.0,
    ) -> tuple[list[dict[str, Any]] | None, str | None]:
        """Try the synchronous `/datasets/v3/scrape` endpoint.

        Returns `(records, None)` on inline success, `(None, snapshot_id)`
        when BrightData returns 202 Accepted (work continues async — caller
        should poll progress + download), or `(None, None)` on hard error
        (with a warning logged).
        """
        params: dict[str, str] = {
            "dataset_id": self.dataset_id,
            "notify": "false",
            "include_errors": "true",
            "type": "discover_new",
            "discover_by": "location",
        }
        if limit_per_input > 0:
            params["limit_per_input"] = str(limit_per_input)
        body = {"input": inputs}
        try:
            with httpx.Client(timeout=sync_timeout, verify=tls_verify()) as client:
                response = client.post(
                    self._scrape_url,
                    headers=self._headers(),
                    params=params,
                    json=body,
                )
        except Exception as exc:
            logger.warning("BrightData /scrape transport error: %s", exc)
            return None, None

        # 202 → falls back to async (snapshot_id provided)
        if response.status_code == 202:
            try:
                snapshot_id = str(response.json().get("snapshot_id", "")).strip()
            except Exception:
                snapshot_id = ""
            if snapshot_id:
                logger.info(
                    "BrightData /scrape returned 202 — falling back to async snapshot %s",
                    snapshot_id,
                )
                return None, snapshot_id
            logger.warning("BrightData /scrape 202 without snapshot_id; body=%s", response.text[:200])
            return None, None
        # 200 inline — payload is the records (or {records: [...]}).
        if response.status_code == 200:
            try:
                payload = response.json()
            except Exception as exc:
                logger.warning("BrightData /scrape JSON parse failed: %s", exc)
                return None, None
            records: list[Any] = []
            if isinstance(payload, list):
                records = payload
            elif isinstance(payload, dict):
                for key in ("records", "data", "results", "items"):
                    cand = payload.get(key)
                    if isinstance(cand, list):
                        records = cand
                        break
            return [r for r in records if isinstance(r, dict)], None
        # Any other status → log and bail.
        logger.warning(
            "BrightData /scrape HTTP %s: %s",
            response.status_code, response.text[:300],
        )
        return None, None

    def _trigger_batch(
        self,
        inputs: list[dict[str, Any]],
        *,
        limit_per_input: int,
    ) -> str | None:
        """Async-only sibling of `_scrape_sync` — posts ALL inputs as one
        batch to `/datasets/v3/trigger` and returns the snapshot_id.

        BrightData accepts the same input array on both endpoints; the
        difference is only that `/trigger` is documented async, so it
        never wastes time pretending it might return inline. Use this
        whenever the batch is large enough that the sync window is
        guaranteed to be exceeded.
        """
        params: dict[str, str] = {
            "dataset_id": self.dataset_id,
            "notify": "false",
            "include_errors": "true",
            "type": "discover_new",
            "discover_by": "location",
        }
        if limit_per_input > 0:
            params["limit_per_input"] = str(limit_per_input)
        try:
            with httpx.Client(timeout=self.timeout_seconds, verify=tls_verify()) as client:
                response = client.post(
                    self._trigger_url,
                    headers=self._headers(),
                    params=params,
                    json=inputs,
                )
            response.raise_for_status()
            data = response.json()
            snapshot_id = str(data.get("snapshot_id") or "").strip()
            if not snapshot_id:
                logger.warning(
                    "BrightData /trigger returned no snapshot_id (body=%s)",
                    str(data)[:200],
                )
                return None
            logger.info(
                "BrightData /trigger accepted batch of %d inputs — snapshot %s",
                len(inputs), snapshot_id,
            )
            return snapshot_id
        except httpx.HTTPStatusError as exc:
            body = ""
            try:
                body = exc.response.text[:300]
            except Exception:
                pass
            logger.warning(
                "BrightData /trigger HTTP %s for %d-input batch: %s",
                exc.response.status_code, len(inputs), body,
            )
            return None
        except Exception as exc:
            logger.warning(
                "BrightData /trigger transport error for %d-input batch: %s",
                len(inputs), exc,
            )
            return None

    def search_places_batch(
        self,
        *,
        anchor_lat: float,
        anchor_lon: float,
        radius_km: float,
        keywords: list[str],
        country_code: str | None = None,
        limit_per_keyword: int = 20,
    ) -> dict[str, list[dict[str, Any]]]:
        """Issue ALL `keywords` in a single BrightData snapshot.

        This is the production-fast path: one /scrape (or /trigger →
        /progress → /snapshot) call covers the whole tier instead of
        ~30 separate per-keyword calls. Returns `{keyword: [records]}`
        with the records grouped by the original keyword string.
        """
        if not keywords or not self.api_key:
            return {kw: [] for kw in keywords}
        zoom = _radius_km_to_zoom_level(radius_km)
        inputs: list[dict[str, Any]] = []
        for kw in keywords:
            rec = {
                "keyword": kw,
                "lat": float(anchor_lat),
                "long": float(anchor_lon),
                "zoom_level": zoom,
            }
            if country_code:
                rec["country"] = country_code.upper()[:2]
            inputs.append(rec)

        # BrightData's /scrape has an undocumented sync timeout (~60s).
        # Batches above ~20 keywords always exceed it and respond with
        # 202 + a snapshot_id (confirmed across runs 20260511/20260519/
        # 20260522). Attempting sync first wastes ~60s per tier on a
        # guaranteed timeout. Skip straight to the async path when the
        # batch is large; keep sync for small refreshes where it can
        # actually return inline.
        sync_input_max = max(
            1, int(os.getenv("REOS_BRIGHTDATA_SYNC_INPUT_MAX", "20") or "20")
        )
        records: list[dict[str, Any]] | None = None
        async_snapshot_id: str | None = None
        if len(inputs) <= sync_input_max:
            records, async_snapshot_id = self._scrape_sync(
                inputs, limit_per_input=limit_per_keyword
            )
        else:
            logger.info(
                "BrightData batch size %d > %d — skipping sync /scrape and "
                "going directly to async /trigger to save ~60s.",
                len(inputs), sync_input_max,
            )
            async_snapshot_id = self._trigger_batch(
                inputs, limit_per_input=limit_per_keyword
            )
        if records is None and async_snapshot_id:
            if self._poll_ready(async_snapshot_id):
                records = self._fetch(async_snapshot_id, limit=len(keywords) * max(limit_per_keyword, 1))
            else:
                records = []
        records = records or []
        logger.info(
            "BrightData batch returned %d records for %d keywords (radius=%.0fkm, zoom=%d)",
            len(records), len(keywords), radius_km, zoom,
        )
        return self._group_records_by_keyword(records, keywords)

    @staticmethod
    def _group_records_by_keyword(
        records: list[dict[str, Any]], keywords: list[str]
    ) -> dict[str, list[dict[str, Any]]]:
        """Group records by the keyword they were discovered for.

        BrightData echoes each input row on every discovered record under
        the `discovery_input` field, e.g.:
            record["discovery_input"]["keyword"] == "industrial land"

        Confirmed against snapshot `sd_mp142hym1ehn7ysiar` 2026-05-11:
        all 71 returned records carried the originating keyword inside
        `discovery_input`. We also probe top-level `keyword` and the
        nested `input` as defensive fallbacks. Records that match none of
        the requested keywords land in the first bucket so they're not
        silently dropped (rare path; would indicate a BrightData schema
        change).
        """
        buckets: dict[str, list[dict[str, Any]]] = {kw: [] for kw in keywords}
        keywords_lower = {kw.lower(): kw for kw in keywords}
        fallback_kw = keywords[0] if keywords else ""
        for record in records:
            kw_raw = ""
            # Primary: `discovery_input.keyword` (confirmed BrightData shape).
            di = record.get("discovery_input")
            if isinstance(di, dict):
                kw_raw = str(di.get("keyword") or "").strip().lower()
            # Fallback 1: top-level `keyword` (legacy / sync /scrape shape).
            if not kw_raw:
                kw_raw = str(record.get("keyword") or "").strip().lower()
            # Fallback 2: nested `input.keyword`.
            if not kw_raw:
                inp = record.get("input")
                if isinstance(inp, dict):
                    kw_raw = str(inp.get("keyword") or "").strip().lower()
            target = keywords_lower.get(kw_raw, fallback_kw)
            if target:
                buckets[target].append(record)
        return buckets

    @staticmethod
    def _normalize(record: dict[str, Any]) -> dict[str, Any]:
        """Reshape a BrightData dataset record to the LandIntel candidate contract."""
        loc = record.get("location") or {}
        lat = (
            record.get("latitude")
            or record.get("lat")
            or (loc.get("lat") if isinstance(loc, dict) else None)
        )
        lon = (
            record.get("longitude")
            or record.get("lng")
            or record.get("lon")
            or (loc.get("lng") or loc.get("lon") if isinstance(loc, dict) else None)
        )
        name = str(
            record.get("name") or record.get("title") or record.get("business_name") or "Unknown"
        ).strip()
        return {
            "place_id": str(record.get("place_id") or record.get("id") or name),
            "name": name,
            "title": name,
            "lat": float(lat) if lat is not None else None,
            "lon": float(lon) if lon is not None else None,
            "latitude": float(lat) if lat is not None else None,
            "longitude": float(lon) if lon is not None else None,
            "address": str(record.get("address") or record.get("full_address") or "").strip(),
            "category": str(
                record.get("main_category") or record.get("category") or record.get("type") or ""
            ).strip(),
            "main_category": str(
                record.get("main_category") or record.get("category") or ""
            ).strip(),
            "rating": record.get("rating"),
            "reviews": record.get("reviews") or record.get("reviews_count"),
            "phone": record.get("phone"),
            # Phase 17.12-A — Google Maps native key is `open_website`.
            "website": (
                record.get("open_website")
                or record.get("website")
                or record.get("site")
            ),
            # Phase 17.12-C — surface `is_claimed` so the qualifier prompt
            # can use it as a real-business signal for the gdv
            # scaled_estimate tier.
            "is_claimed": bool(record.get("is_claimed")) if "is_claimed" in record else None,
            "map_link": str(record.get("link") or record.get("url") or "").strip(),
            "provider": "brightdata_dataset",
        }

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
    ) -> dict[str, Any]:
        availability = self.availability()
        if availability.status != "ready":
            return {**availability.to_dict(), "query": query, "subregion": subregion, "candidates": []}

        keyword = f"{query} {subregion}".strip()
        snapshot_id = self._trigger(
            keyword=keyword,
            lat=anchor_lat,
            lon=anchor_lon,
            radius_km=radius_km,
            country_code=country_code,
            limit=limit,
        )
        if not snapshot_id:
            return {
                "provider": self.provider_name,
                "configured": True,
                "status": "error",
                "message": "BrightData Dataset trigger failed: no snapshot_id returned.",
                "query": query,
                "subregion": subregion,
                "candidates": [],
            }

        if not self._poll_ready(snapshot_id):
            return {
                "provider": self.provider_name,
                "configured": True,
                "status": "error",
                "message": (
                    f"BrightData Dataset snapshot {snapshot_id} did not become ready "
                    f"within {int(self.max_wait_seconds)}s."
                ),
                "query": query,
                "subregion": subregion,
                "snapshot_id": snapshot_id,
                "candidates": [],
            }

        records = self._fetch(snapshot_id, limit)
        candidates = [self._normalize(r) for r in records]
        return {
            "provider": self.provider_name,
            "configured": True,
            "status": "ok" if candidates else "empty",
            "message": f"BrightData Dataset returned {len(candidates)} results (snapshot: {snapshot_id}).",
            "query": query,
            "subregion": subregion,
            "snapshot_id": snapshot_id,
            "dataset_id": self.dataset_id,
            "radius_km": float(radius_km),
            "candidates": candidates,
        }


# ---------------------------------------------------------------------------
# Phase 17.10-C — BrightData Places enrichment provider
# ---------------------------------------------------------------------------


class BrightDataPlacesEnrichmentProvider:
    """Enrich a list of Google-Maps Places with phone/website/hours/ratings.

    Phase 17.10-C — `discover_new` only returns name/address/lat/lon. The
    enrichment endpoint (same dataset, `type=enrichment`) pulls the full
    detail: phone_number, website, business_hours, rating, reviews_count,
    main_image, etc. We run it AFTER dedup + top-N trim so we only pay
    for the candidates that will actually land in the registry.

    Shares auth + URL family with `BrightDataDatasetProvider`. Uses the
    same /scrape sync-first → /trigger async-fallback pattern. Per-place
    cost ~$0.005; for 75 candidates that's ~$0.40/run.
    """

    provider_name = "brightdata_places_enrichment"
    _scrape_url = "https://api.brightdata.com/datasets/v3/scrape"
    _trigger_url = "https://api.brightdata.com/datasets/v3/trigger"
    _progress_url = "https://api.brightdata.com/datasets/v3/progress"
    _download_url = "https://api.brightdata.com/datasets/v3/snapshot"

    def __init__(self) -> None:
        self.api_key = _clean_env("BRIGHTDATA_API_KEY", "REOS_BRIGHTDATA_DATASET_API_KEY")
        # Same dataset id as discovery (per user direction: no separate
        # enrichment dataset available; use what we have).
        self.dataset_id = (
            _clean_env("REOS_BRIGHTDATA_ENRICHMENT_DATASET_ID", "BRIGHTDATA_DATASET_ID")
            or BrightDataDatasetProvider._default_dataset_id
        )
        self.enabled = (os.getenv("REOS_BRIGHTDATA_ENRICHMENT_ENABLED", "true").strip().lower()
                        in {"1", "true", "yes", "on"})
        self.timeout_seconds = float(
            os.getenv("REOS_BRIGHTDATA_ENRICHMENT_TIMEOUT_SECONDS", "120")
        )
        self.poll_interval = float(
            os.getenv("REOS_BRIGHTDATA_POLL_INTERVAL_SECONDS", "5.0")
        )
        self.poll_interval_max = float(
            os.getenv("REOS_BRIGHTDATA_POLL_INTERVAL_MAX_SECONDS", "30.0")
        )
        self.poll_backoff_multiplier = float(
            os.getenv("REOS_BRIGHTDATA_POLL_BACKOFF_MULTIPLIER", "1.5")
        )
        self.max_wait_seconds = float(
            os.getenv("REOS_BRIGHTDATA_ENRICHMENT_MAX_WAIT_SECONDS", "600")
        )

    def _next_poll_interval(self, current: float) -> float:
        bumped = max(self.poll_interval, current) * self.poll_backoff_multiplier
        return min(bumped, self.poll_interval_max)

    def _headers(self) -> dict[str, str]:
        return {"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"}

    def availability(self) -> ProviderAvailability:
        if brightdata_retired():
            return _brightdata_retired_availability(self.provider_name)
        if not self.enabled:
            return ProviderAvailability(
                provider=self.provider_name,
                configured=False,
                status="disabled",
                message="BrightData enrichment disabled (set REOS_BRIGHTDATA_ENRICHMENT_ENABLED=true).",
            )
        if not self.api_key:
            return ProviderAvailability(
                provider=self.provider_name,
                configured=False,
                status="degraded",
                message="BrightData enrichment unavailable: BRIGHTDATA_API_KEY missing.",
            )
        return ProviderAvailability(
            provider=self.provider_name,
            configured=True,
            status="ready",
            message=f"BrightData enrichment configured (dataset: {self.dataset_id}).",
        )

    def enrich_places(
        self,
        *,
        places: list[dict[str, Any]],
        sync_timeout: float = 120.0,
    ) -> dict[str, dict[str, Any]]:
        """Enrich a batch of place records.

        `places` items should carry `place_id` OR `(lat, lon, name)`. The
        BrightData enrichment trigger accepts either input shape; we
        prefer `place_id` because it's the most reliable join key.

        Returns `{place_id: enriched_record}` for every place that the
        endpoint returned data for. Missing IDs simply aren't in the
        result dict (no exception). Callers merge the enrichment back
        onto each candidate dict.
        """
        if not places or not self.api_key or not self.enabled:
            return {}

        # Phase 17.11-F1 — BrightData's Google Maps Places dataset
        # `gd_m8ebnr0q2qlklc02fz` does NOT accept `type=enrichment`. The
        # validator response (run 20260512T070102Z) listed two valid
        # types: `discover_new` (used by discovery) and `url_collection`
        # (the enrichment-by-URL path). We pass each candidate's Google
        # Maps URL (already populated as `evidence_link` after discovery)
        # so BrightData re-fetches the full place record with phone,
        # website, hours, rating, reviews_count, etc.
        from src.runtime.url_safety import is_safe_outbound_url

        url_inputs: list[dict[str, Any]] = []
        for p in places:
            map_link = (
                str(p.get("map_link") or "").strip()
                or str(p.get("url") or "").strip()
                or str(p.get("evidence_link") or "").strip()
            )
            if not map_link:
                continue
            if is_safe_outbound_url(map_link):
                url_inputs.append({"url": map_link})
            else:
                logger.warning("Skipping unsafe candidate URL (SSRF guard, D-007): %s", map_link)

        if not url_inputs:
            return {}

        # Stage 1 — try the synchronous /scrape endpoint.
        params: dict[str, str] = {
            "dataset_id": self.dataset_id,
            "notify": "false",
            "include_errors": "true",
            "type": "url_collection",
        }
        body = {"input": url_inputs}
        records: list[dict[str, Any]] | None = None
        async_snapshot_id: str | None = None
        try:
            with httpx.Client(timeout=sync_timeout, verify=tls_verify()) as client:
                response = client.post(
                    self._scrape_url,
                    headers=self._headers(),
                    params=params,
                    json=body,
                )
            if response.status_code == 200:
                payload = response.json()
                if isinstance(payload, list):
                    records = [r for r in payload if isinstance(r, dict)]
                elif isinstance(payload, dict):
                    for key in ("records", "data", "results", "items"):
                        cand = payload.get(key)
                        if isinstance(cand, list):
                            records = [r for r in cand if isinstance(r, dict)]
                            break
            elif response.status_code == 202:
                try:
                    snapshot_id = str(response.json().get("snapshot_id", "")).strip()
                except Exception:
                    snapshot_id = ""
                if snapshot_id:
                    async_snapshot_id = snapshot_id
                    logger.info(
                        "BrightData enrichment /scrape returned 202 — falling back to async snapshot %s",
                        snapshot_id,
                    )
                else:
                    logger.warning(
                        "BrightData enrichment /scrape 202 without snapshot_id; body=%s",
                        response.text[:200],
                    )
            else:
                logger.warning(
                    "BrightData enrichment /scrape HTTP %s: %s",
                    response.status_code, response.text[:300],
                )
        except Exception as exc:  # noqa: BLE001
            logger.warning("BrightData enrichment /scrape transport error: %s", exc)

        # Stage 2 — async fallback when /scrape returned 202.
        if records is None and async_snapshot_id:
            if self._poll_ready(async_snapshot_id):
                records = self._fetch(async_snapshot_id, limit=len(places) * 2)
            else:
                logger.warning(
                    "BrightData enrichment snapshot %s did not become ready within %.0fs.",
                    async_snapshot_id, self.max_wait_seconds,
                )
                records = []

        records = records or []

        # Build the keyed result dict. The enrichment endpoint typically
        # echoes the input `place_id` back under `place_id` or `pid` or
        # the discovery dataset's `cid`. Walk the candidates and match.
        result: dict[str, dict[str, Any]] = {}
        for record in records:
            place_id_keys = (
                record.get("place_id"),
                record.get("pid"),
                record.get("cid"),
                record.get("input", {}).get("place_id") if isinstance(record.get("input"), dict) else None,
            )
            for k in place_id_keys:
                if k:
                    result[str(k).strip()] = self._normalize(record)
                    break
            # Also key by URL for places that came in via map_link.
            url_keys = (
                record.get("url"),
                record.get("map_link"),
                record.get("input", {}).get("url") if isinstance(record.get("input"), dict) else None,
            )
            for k in url_keys:
                if k:
                    result[str(k).strip()] = self._normalize(record)
                    break
        logger.info(
            "BrightData enrichment returned %d enriched records for %d places (dataset=%s).",
            len(result), len(places), self.dataset_id,
        )
        return result

    @staticmethod
    def _normalize(record: dict[str, Any]) -> dict[str, Any]:
        """Extract the operator-relevant fields from an enrichment record.

        Phase 17.12-A — BrightData's Google-Maps-Places dataset names the
        merchant URL `open_website` (confirmed by the discovery dataset's
        key dump: `['address', ..., 'main_image', 'name', 'open_website',
        'people_also_search', ...]`). Previously we only looked under
        `website` / `site`, so all 300 candidates across the 4 parallel
        runs ended up with `website=None`. The four-key lookup below
        covers the documented Google Maps schema variants.
        """
        hours = record.get("business_hours") or record.get("hours") or record.get("opening_hours")
        if isinstance(hours, list):
            hours_text = "; ".join(str(h) for h in hours if h)
        elif isinstance(hours, dict):
            hours_text = "; ".join(f"{k}: {v}" for k, v in hours.items() if v)
        else:
            hours_text = str(hours).strip() if hours else ""
        rating_raw = record.get("rating") or record.get("rating_average")
        try:
            rating = float(rating_raw) if rating_raw is not None else None
        except (TypeError, ValueError):
            rating = None
        reviews_raw = record.get("reviews_count") or record.get("reviews") or record.get("review_count")
        try:
            reviews_count = int(reviews_raw) if reviews_raw is not None else None
        except (TypeError, ValueError):
            reviews_count = None
        website = (
            record.get("open_website")    # Phase 17.12-A — Google Maps native key
            or record.get("website")
            or record.get("site")
            or record.get("homepage")
        )
        return {
            "phone": str(record.get("phone") or record.get("phone_number") or "").strip() or None,
            "website": str(website or "").strip() or None,
            "hours_text": hours_text or None,
            "rating": rating,
            "reviews_count": reviews_count,
            "main_image_url": str(record.get("main_image") or record.get("image_url") or "").strip() or None,
            "is_claimed": bool(record.get("is_claimed")) if "is_claimed" in record else None,
            "raw_payload": record,
        }

    def _poll_ready(self, snapshot_id: str) -> bool:
        """Reuse the discovery-style poll loop with exponential backoff."""
        deadline = time.monotonic() + self.max_wait_seconds
        last_status = "unknown"
        current_interval = self.poll_interval
        while time.monotonic() < deadline:
            try:
                with httpx.Client(timeout=15.0, verify=tls_verify()) as client:
                    response = client.get(
                        f"{self._progress_url}/{snapshot_id}",
                        headers=self._headers(),
                    )
                response.raise_for_status()
                payload = response.json()
                last_status = str(payload.get("status", "")).lower()
                if last_status == "ready":
                    return True
                if last_status in {"failed", "cancelled", "error"}:
                    logger.warning(
                        "BrightData enrichment snapshot %s terminal status=%s",
                        snapshot_id, last_status,
                    )
                    return False
            except httpx.HTTPStatusError as exc:
                logger.warning(
                    "BrightData enrichment /progress/%s returned HTTP %s",
                    snapshot_id, exc.response.status_code,
                )
                return False
            except Exception as exc:  # noqa: BLE001
                logger.debug("BrightData enrichment poll transient error: %s", exc)
            time.sleep(current_interval)
            current_interval = self._next_poll_interval(current_interval)
        return False

    def _fetch(self, snapshot_id: str, limit: int) -> list[dict[str, Any]]:
        try:
            with httpx.Client(timeout=60.0, verify=tls_verify()) as client:
                response = client.get(
                    f"{self._download_url}/{snapshot_id}",
                    headers=self._headers(),
                    params={"format": "json"},
                )
            response.raise_for_status()
            data = response.json()
        except Exception as exc:  # noqa: BLE001
            logger.warning(
                "BrightData enrichment /snapshot/%s failed: %s",
                snapshot_id, exc,
            )
            return []
        records: list[Any] = []
        if isinstance(data, list):
            records = data
        elif isinstance(data, dict):
            for key in ("records", "data", "results", "items"):
                candidate = data.get(key)
                if isinstance(candidate, list):
                    records = candidate
                    break
        return [r for r in records if isinstance(r, dict)][: limit if limit > 0 else len(records)]


class BraveSearchProvider:
    """Official Brave Search API wrapper for LandIntel evidence and market research."""

    provider_name = "brave_search"
    default_base_url = "https://api.search.brave.com/res/v1"

    def __init__(self) -> None:
        self.api_key = _clean_env("BRAVE_SEARCH_API_KEY")
        self.base_url = _clean_env("REOS_BRAVE_SEARCH_BASE_URL") or self.default_base_url
        self.timeout_seconds = float(os.getenv("REOS_BRAVE_SEARCH_TIMEOUT_SECONDS", "20"))

    def availability(self) -> ProviderAvailability:
        if not self.api_key:
            return ProviderAvailability(
                provider=self.provider_name,
                configured=False,
                status="degraded",
                message="Brave Search is unavailable because BRAVE_SEARCH_API_KEY is missing.",
            )
        return ProviderAvailability(
            provider=self.provider_name,
            configured=True,
            status="ready",
            message=f"Brave Search is configured via {self.base_url.rstrip('/')}/web/search.",
        )

    @staticmethod
    def _coerce_results(payload: Any) -> list[dict[str, Any]]:
        if not isinstance(payload, dict):
            return []
        candidates: list[Any] = []
        web_section = payload.get("web")
        if isinstance(web_section, dict) and isinstance(web_section.get("results"), list):
            candidates = web_section["results"]
        elif isinstance(payload.get("results"), list):
            candidates = payload["results"]

        normalized: list[dict[str, Any]] = []
        for item in candidates:
            if not isinstance(item, dict):
                continue
            normalized.append(
                {
                    "title": str(item.get("title", "")).strip(),
                    "url": str(item.get("url", item.get("profile", {}).get("url", ""))).strip(),
                    "description": str(item.get("description", item.get("snippet", ""))).strip(),
                }
            )
        return normalized

    def search_web(
        self,
        *,
        query: str,
        count: int = 5,
        country: str = "us",
        search_lang: str = "en",
    ) -> dict[str, Any]:
        availability = self.availability()
        if availability.status != "ready":
            return {
                **availability.to_dict(),
                "query": query,
                "results": [],
            }

        endpoint = f"{self.base_url.rstrip('/')}/web/search"
        try:
            with httpx.Client(timeout=self.timeout_seconds, verify=tls_verify()) as client:
                response = client.get(
                    endpoint,
                    headers={
                        "Accept": "application/json",
                        "Accept-Encoding": "gzip",
                        "X-Subscription-Token": self.api_key or "",
                    },
                    params={
                        "q": query,
                        "count": max(1, int(count)),
                        "country": country,
                        "search_lang": search_lang,
                    },
                )
            response.raise_for_status()
            body = response.json()
        except httpx.HTTPStatusError as exc:
            return {
                "provider": self.provider_name,
                "configured": True,
                "status": "error",
                "message": f"Brave Search request failed with HTTP {exc.response.status_code}: {exc.response.text}",
                "query": query,
                "results": [],
            }
        except httpx.HTTPError as exc:
            return {
                "provider": self.provider_name,
                "configured": True,
                "status": "error",
                "message": f"Brave Search request failed: {exc}",
                "query": query,
                "results": [],
            }
        except Exception as exc:  # pragma: no cover - defensive runtime protection
            return {
                "provider": self.provider_name,
                "configured": True,
                "status": "error",
                "message": f"Brave Search request failed: {exc}",
                "query": query,
                "results": [],
            }

        results = self._coerce_results(body)
        return {
            "provider": self.provider_name,
            "configured": True,
            "status": "ok" if results else "empty",
            "message": "Brave Search completed." if results else "Brave Search returned no results.",
            "query": query,
            "results": results,
        }


class GooglePlacesProvider:
    """Google Places Text Search provider for anchored pre-ALNS discovery."""

    provider_name = "google_places"
    search_endpoint = "https://places.googleapis.com/v1/places:searchText"
    field_mask = ",".join(
        [
            "places.id",
            "places.displayName",
            "places.formattedAddress",
            "places.location",
            "places.primaryType",
            "places.types",
            "places.googleMapsUri",
        ]
    )

    def __init__(self) -> None:
        # Accept either the new-API-specific GOOGLE_PLACES_API_KEY (preferred —
        # matches the .env section E "Google Places (New)" convention) or
        # the legacy GOOGLE_MAPS_API_KEY (kept for back-compat with deployments
        # that pre-date the 2026-06-03 BrightData→Google Places cutover).
        # Google issues one key for both Maps + Places, so either name works.
        self.api_key = _clean_env("GOOGLE_PLACES_API_KEY") or _clean_env("GOOGLE_MAPS_API_KEY")
        self.timeout_seconds = float(os.getenv("REOS_GOOGLE_PLACES_TIMEOUT_SECONDS", "30"))

    def availability(self) -> ProviderAvailability:
        if not self.api_key:
            return ProviderAvailability(
                provider=self.provider_name,
                configured=False,
                status="degraded",
                message=(
                    "Google Places provider is unavailable — neither "
                    "GOOGLE_PLACES_API_KEY nor GOOGLE_MAPS_API_KEY is set."
                ),
            )
        return ProviderAvailability(
            provider=self.provider_name,
            configured=True,
            status="ready",
            message="Google Places provider is configured.",
        )

    @staticmethod
    def _coerce_places(payload: Any) -> list[dict[str, Any]]:
        if isinstance(payload, dict):
            places = payload.get("places")
            if isinstance(places, list):
                return [item for item in places if isinstance(item, dict)]
        return []

    def search_text(
        self,
        *,
        query: str,
        bbox: dict[str, float],
        language_code: str = "en",
        region_code: str | None = None,
        max_result_count: int = 20,
    ) -> dict[str, Any]:
        availability = self.availability()
        if availability.status != "ready":
            return {
                **availability.to_dict(),
                "query": query,
                "candidates": [],
            }

        payload = {
            "textQuery": query,
            "languageCode": language_code,
            "rankPreference": "RELEVANCE",
            "maxResultCount": int(max_result_count),
            "locationRestriction": {
                "rectangle": {
                    "low": {
                        "latitude": float(bbox["south"]),
                        "longitude": float(bbox["west"]),
                    },
                    "high": {
                        "latitude": float(bbox["north"]),
                        "longitude": float(bbox["east"]),
                    },
                }
            },
        }
        if region_code:
            payload["regionCode"] = str(region_code).upper()

        try:
            with httpx.Client(timeout=self.timeout_seconds, verify=tls_verify()) as client:
                response = client.post(
                    self.search_endpoint,
                    headers={
                        "Content-Type": "application/json",
                        "X-Goog-Api-Key": self.api_key or "",
                        "X-Goog-FieldMask": self.field_mask,
                    },
                    json=payload,
                )
            response.raise_for_status()
            body = response.json()
        except httpx.HTTPStatusError as exc:
            body = exc.response.text
            return {
                "provider": self.provider_name,
                "configured": True,
                "status": "error",
                "message": f"Google Places request failed with HTTP {exc.response.status_code}: {body}",
                "query": query,
                "candidates": [],
            }
        except httpx.HTTPError as exc:
            return {
                "provider": self.provider_name,
                "configured": True,
                "status": "error",
                "message": f"Google Places request failed: {exc}",
                "query": query,
                "candidates": [],
            }
        except Exception as exc:  # pragma: no cover - defensive runtime protection
            return {
                "provider": self.provider_name,
                "configured": True,
                "status": "error",
                "message": f"Google Places request failed: {exc}",
                "query": query,
                "candidates": [],
            }

        return {
            "provider": self.provider_name,
            "configured": True,
            "status": "ok",
            "message": "Google Places search completed.",
            "query": query,
            "candidates": self._coerce_places(body),
        }


class GooglePlaceDetailsProvider:
    """Google Places (New) Place Details enricher — reviews, photos, hours.

    P3 companion to :class:`GooglePlacesProvider`. Where the search provider
    finds candidates, this one *enriches* the Top-N: it fetches per-place
    reviews/photos/rating/hours via ``GET v1/places/{placeId}``. Review text is
    the high-value signal — a review mentioning an explicit parcel size or
    price becomes Tier-1 ``WEB_EVIDENCE_CITED`` for the per-asset-class specialists.

    Opt-in and OFF by default: gated by ``REOS_GOOGLE_PLACE_DETAILS_ENABLED`` in
    addition to the shared ``GOOGLE_PLACES_API_KEY``. Until enabled,
    :meth:`availability` reports ``degraded`` and the enrichment is skipped, so
    no Place Details quota is ever spent implicitly.
    """

    provider_name = "google_place_details"
    details_endpoint = "https://places.googleapis.com/v1/places/{place_id}"
    field_mask = ",".join(
        [
            "id",
            "displayName",
            "formattedAddress",
            "rating",
            "userRatingCount",
            "nationalPhoneNumber",
            "websiteUri",
            "googleMapsUri",
            "regularOpeningHours",
            "reviews",
        ]
    )

    def __init__(self) -> None:
        self.api_key = _clean_env("GOOGLE_PLACES_API_KEY") or _clean_env("GOOGLE_MAPS_API_KEY")
        self.enabled = (os.getenv("REOS_GOOGLE_PLACE_DETAILS_ENABLED", "0").strip().lower()
                        in {"1", "true", "yes", "on"})
        self.timeout_seconds = float(os.getenv("REOS_GOOGLE_PLACES_TIMEOUT_SECONDS", "30"))
        self.max_reviews = int(os.getenv("REOS_GOOGLE_PLACE_DETAILS_MAX_REVIEWS", "5"))

    def availability(self) -> ProviderAvailability:
        if not self.enabled:
            return ProviderAvailability(
                provider=self.provider_name,
                configured=False,
                status="degraded",
                message="Google Place Details is OFF (set REOS_GOOGLE_PLACE_DETAILS_ENABLED=1 to opt in).",
            )
        if not self.api_key:
            return ProviderAvailability(
                provider=self.provider_name,
                configured=False,
                status="degraded",
                message="Google Place Details is unavailable — GOOGLE_PLACES_API_KEY is not set.",
            )
        return ProviderAvailability(
            provider=self.provider_name,
            configured=True,
            status="ready",
            message="Google Place Details provider is configured.",
        )

    def get_place_details(self, place_id: str) -> dict[str, Any]:
        """Fetch raw Place Details for one place id (Places New)."""
        availability = self.availability()
        if availability.status != "ready":
            return {**availability.to_dict(), "placeId": place_id, "details": {}}
        pid = str(place_id or "").strip()
        if not pid:
            return {
                "provider": self.provider_name,
                "configured": True,
                "status": "error",
                "message": "Empty place_id.",
                "placeId": pid,
                "details": {},
            }
        url = self.details_endpoint.format(place_id=pid)
        try:
            with httpx.Client(timeout=self.timeout_seconds, verify=tls_verify()) as client:
                response = client.get(
                    url,
                    headers={
                        "X-Goog-Api-Key": self.api_key or "",
                        "X-Goog-FieldMask": self.field_mask,
                    },
                )
            response.raise_for_status()
            body = response.json()
        except httpx.HTTPStatusError as exc:
            return {
                "provider": self.provider_name,
                "configured": True,
                "status": "error",
                "message": f"Place Details failed with HTTP {exc.response.status_code}: {exc.response.text}",
                "placeId": pid,
                "details": {},
            }
        except Exception as exc:  # pragma: no cover - defensive runtime protection
            return {
                "provider": self.provider_name,
                "configured": True,
                "status": "error",
                "message": f"Place Details request failed: {exc}",
                "placeId": pid,
                "details": {},
            }
        return {
            "provider": self.provider_name,
            "configured": True,
            "status": "ok",
            "message": "Place Details fetched.",
            "placeId": pid,
            "details": body if isinstance(body, dict) else {},
        }

    @staticmethod
    def _normalize_details(details: dict[str, Any], *, max_reviews: int) -> dict[str, Any]:
        """Coerce a raw Place Details body into the same enrichment shape the
        BrightData enricher emits, plus a structured ``reviews`` list."""
        hours = details.get("regularOpeningHours") or {}
        weekday = hours.get("weekdayDescriptions") if isinstance(hours, dict) else None
        reviews_raw = details.get("reviews") if isinstance(details.get("reviews"), list) else []
        reviews: list[dict[str, Any]] = []
        for review in reviews_raw[: max(0, max_reviews)]:
            if not isinstance(review, dict):
                continue
            text_block = review.get("text") or review.get("originalText") or {}
            text = text_block.get("text") if isinstance(text_block, dict) else str(text_block or "")
            author = (review.get("authorAttribution") or {}).get("displayName") if isinstance(
                review.get("authorAttribution"), dict
            ) else None
            reviews.append(
                {
                    "text": str(text or "").strip(),
                    "rating": review.get("rating"),
                    "author": author,
                }
            )
        return {
            "website": details.get("websiteUri"),
            "phone": details.get("nationalPhoneNumber"),
            "hours_text": "; ".join(weekday) if isinstance(weekday, list) else None,
            "rating": details.get("rating"),
            "reviews_count": details.get("userRatingCount"),
            "formatted_address": details.get("formattedAddress"),
            "maps_uri": details.get("googleMapsUri"),
            "reviews": reviews,
        }

    def enrich_places(self, *, places: list[dict[str, Any]]) -> dict[str, Any]:
        """Enrich a batch of places (each ``{place_id, map_link, ...}``).

        Returns a dict keyed by both ``place_id`` and ``map_link`` (mirroring
        the BrightData enricher) so the caller can merge by either identifier.
        Skips entirely when the provider is not ready (no quota spent).
        """
        if self.availability().status != "ready":
            return {}
        out: dict[str, Any] = {}
        for place in places:
            pid = str(place.get("place_id") or "").strip()
            if not pid:
                continue
            result = self.get_place_details(pid)
            if result.get("status") != "ok":
                continue
            normalized = self._normalize_details(result.get("details") or {}, max_reviews=self.max_reviews)
            out[pid] = normalized
            map_link = str(place.get("map_link") or "").strip()
            if map_link:
                out[map_link] = normalized
        return out


class OverpassMapsProvider:
    """Zero-cost OpenStreetMap provider using the Overpass API for industrial/agro discovery."""

    provider_name = "overpass_osm"
    default_endpoint = "https://lz4.overpass-api.de/api/interpreter"

    def __init__(self) -> None:
        self.endpoint = os.getenv("REOS_OVERPASS_ENDPOINT", self.default_endpoint)
        self.timeout_seconds = float(os.getenv("REOS_OVERPASS_TIMEOUT_SECONDS", "15"))
        self.verify_ssl = os.getenv("REOS_VERIFY_SSL", "1").strip() not in {"0", "false", "False"}
        user_agent = os.getenv("REOS_OVERPASS_HTTP_USER_AGENT", "").strip()
        if user_agent:
            self._REQUEST_HEADERS = {**self._REQUEST_HEADERS, "User-Agent": user_agent}

    def availability(self) -> ProviderAvailability:
        return ProviderAvailability(
            provider=self.provider_name,
            configured=True,
            status="ready",
            message=f"Overpass OSM provider is active via {self.endpoint}.",
        )

    @staticmethod
    def _map_query_to_overpass(query: str) -> str:
        """Heuristically map a natural language query to Overpass tags.

        IMPORTANT: OpenStreetMap does NOT catalog real estate listings. There is
        no "land for sale" tag. This method maps queries to the closest OSM
        physical-feature tags — land-use polygons (greenfield, brownfield,
        industrial, etc.) for spatial context, NOT actual parcels available for
        purchase. Real land-parcel discovery MUST come from web search (DDG) +
        real estate portal scraping + LLM extraction.

        The mapped tags provide useful spatial context: existing industrial zones,
        vacant/undeveloped areas, nearby infrastructure — enrichment data for
        real candidates found via web search.
        """
        lowered = query.lower()
        # ── Land / parcel / development queries → undeveloped + development land ─
        if any(token in lowered for token in ("land", "vacant", "parcel", "plot",
                                                "undeveloped", "tanah", "development",
                                                "greenfield", "brownfield", "plot")):
            return (
                '(node["landuse"="greenfield"];node["landuse"="brownfield"];'
                'node["landuse"="industrial"];node["landuse"="commercial"];'
                'way["landuse"="greenfield"];way["landuse"="brownfield"];'
                'way["landuse"="industrial"];way["landuse"="commercial"];)'
            )
        # ── Industrial queries → industrial zones + works ─────────────────────
        if any(token in lowered for token in ("industrial", "factory", "manufacturing",
                                                "perindustrian", "logistics", "warehouse")):
            return (
                '(node["landuse"="industrial"];node["man_made"="works"];'
                'way["landuse"="industrial"];relation["landuse"="industrial"];)'
            )
        # ── Commercial / retail queries ───────────────────────────────────────
        if any(token in lowered for token in ("commercial", "retail", "shop",
                                                "office", "perniagaan", "kedai")):
            return (
                '(node["landuse"="commercial"];node["landuse"="retail"];'
                'way["landuse"="commercial"];way["landuse"="retail"];)'
            )
        # ── Residential / housing queries ─────────────────────────────────────
        if any(token in lowered for token in ("residential", "housing", "perumahan",
                                                "subdivision", "bungalow")):
            return (
                '(node["landuse"="residential"];way["landuse"="residential"];'
                'relation["landuse"="residential"];)'
            )
        # ── Agricultural / farmland queries ───────────────────────────────────
        if any(token in lowered for token in ("agriculture", "farm", "plantation",
                                                "orchard", "paddy", "pertanian",
                                                "ladang", "kebun")):
            return (
                '(node["landuse"="farmland"];node["landuse"="farmyard"];'
                'node["landuse"="orchard"];way["landuse"="farmland"];'
                'way["landuse"="farmyard"];)'
            )
        # ── Brownfield / redevelopment land ───────────────────────────────────
        if any(token in lowered for token in ("brownfield", "landfill", "quarry",
                                                "redevelopment", "derelict")):
            return (
                '(node["landuse"="brownfield"];node["landuse"="landfill"];'
                'way["landuse"="brownfield"];way["landuse"="quarry"];)'
            )
        # ── Construction / active development sites ───────────────────────────
        if any(token in lowered for token in ("construction", "under construction",
                                                "development site")):
            return (
                '(node["landuse"="construction"];way["landuse"="construction"];)'
            )
        # ── Default: broad land-use search for spatial context ────────────────
        return (
            '(node["landuse"];way["landuse"];relation["landuse"];)'
        )

    # Secondary Overpass endpoint used when primary returns non-2xx
    _FALLBACK_ENDPOINT = "https://overpass.kumi.systems/api/interpreter"
    _REQUEST_HEADERS = {
        "User-Agent": "Platform-LandIntel/1.0 (https://arxlandintel.com; user-d94ac8@example.com)",
        "Accept": "application/json",
    }
    _RETRY_DELAYS = (2.0, 5.0)  # seconds between retries
    _rate_limited_until: float = 0.0  # class-level circuit-breaker epoch timestamp

    @classmethod
    def is_circuit_breaker_active(cls) -> bool:
        """Public predicate so the agent's cascade chain can skip this
        provider while the 429 cooldown is still in effect. Returns True
        iff the breaker timestamp is still in the future."""
        return time.time() < cls._rate_limited_until

    @classmethod
    def circuit_breaker_remaining_seconds(cls) -> int:
        """Seconds until the 429 cooldown expires (0 when inactive)."""
        remaining = cls._rate_limited_until - time.time()
        return int(remaining) if remaining > 0 else 0

    def search_osm(
        self,
        *,
        bbox: dict[str, float],
        query: str,
        limit: int = 20,
    ) -> dict[str, Any]:
        """Query Overpass for infrastructure within a bbox."""
        tag_filter = self._map_query_to_overpass(query)
        # Bbox format for Overpass: (south, west, north, east)
        overpass_bbox = f"({bbox['south']},{bbox['west']},{bbox['north']},{bbox['east']})"
        overpass_ql = f"[out:json][timeout:{int(self.timeout_seconds)}];({tag_filter}{overpass_bbox};);out body {limit};"

        endpoints = [self.endpoint]
        if self.endpoint != self._FALLBACK_ENDPOINT:
            endpoints.append(self._FALLBACK_ENDPOINT)

        # Circuit breaker: skip entirely if still cooling down from a prior 429
        if time.time() < OverpassMapsProvider._rate_limited_until:
            remaining = int(OverpassMapsProvider._rate_limited_until - time.time())
            logger.info("Overpass circuit breaker active — skipping (cooldown %ds remaining).", remaining)
            return {
                "provider": self.provider_name,
                "configured": True,
                "status": "rate_limited",
                "message": f"Overpass rate-limited — cooldown {remaining}s remaining.",
                "query": query,
                "candidates": [],
            }

        last_exc: Exception | None = None
        consecutive_5xx = 0  # Phase 17.8-C: engage breaker after 2 consecutive 5xx.
        for attempt, endpoint in enumerate(endpoints):
            if attempt > 0:
                delay = self._RETRY_DELAYS[min(attempt - 1, len(self._RETRY_DELAYS) - 1)]
                time.sleep(delay)
            try:
                with httpx.Client(timeout=self.timeout_seconds, verify=self.verify_ssl) as client:
                    response = client.post(endpoint, data=overpass_ql, headers=self._REQUEST_HEADERS)
                    if response.status_code == 429:
                        cooldown = float(os.getenv("REOS_OVERPASS_COOLDOWN_SECONDS", "120"))
                        OverpassMapsProvider._rate_limited_until = time.time() + cooldown
                        logger.warning(
                            "Overpass returned 429 — circuit breaker engaged for %.0fs.", cooldown
                        )
                        return {
                            "provider": self.provider_name,
                            "configured": True,
                            "status": "rate_limited",
                            "message": "Overpass HTTP 429. Circuit breaker active.",
                            "query": query,
                            "candidates": [],
                        }
                    # Phase 17.8-C: 5xx (504 in particular) is the actual
                    # signal that public Overpass mirrors are overloaded.
                    # Two consecutive 5xx engage a shorter cooldown so
                    # downstream callers (`discover_spatial_pois` running
                    # after the per-tier sweep) don't pile on with
                    # additional 504-generating attempts.
                    if 500 <= response.status_code < 600:
                        consecutive_5xx += 1
                        if consecutive_5xx >= 2:
                            cooldown_5xx = float(os.getenv("REOS_OVERPASS_5XX_COOLDOWN_SECONDS", "60"))
                            OverpassMapsProvider._rate_limited_until = time.time() + cooldown_5xx
                            logger.warning(
                                "Overpass returned %d on %d endpoints — short breaker engaged for %.0fs.",
                                response.status_code, consecutive_5xx, cooldown_5xx,
                            )
                            return {
                                "provider": self.provider_name,
                                "configured": True,
                                "status": "rate_limited",
                                "message": f"Overpass HTTP {response.status_code}. Short breaker active.",
                                "query": query,
                                "candidates": [],
                            }
                    response.raise_for_status()
                    data = response.json()
                break
            except Exception as exc:
                last_exc = exc
                logger.warning("Overpass attempt %d/%d failed (%s): %s", attempt + 1, len(endpoints), endpoint, exc)
        else:
            return {
                "provider": self.provider_name,
                "configured": True,
                "status": "error",
                "message": f"Overpass request failed: {last_exc}",
                "query": query,
                "candidates": [],
            }

        candidates = []
        for element in data.get("elements", []):
            tags = element.get("tags", {})
            candidates.append({
                "source_id": str(element.get("id")),
                "name": tags.get("name") or tags.get("operator") or f"{query} site",
                "lat": element.get("lat"),
                "lon": element.get("lon"),
                "tags": tags,
                "provider": self.provider_name,
            })

        return {
            "provider": self.provider_name,
            "configured": True,
            "status": "ok",
            "message": f"Overpass search found {len(candidates)} sites.",
            "query": query,
            "candidates": candidates,
        }
