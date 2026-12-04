"""OSRM / road-network freshness adapter (Roadmap 1.2 — Step 12).

The existing `graph_extractor.py` fetches the OSM road network once per
new bbox hash and reuses it forever (assuming the same anchor + radius).
That is a reasonable baseline but it does not catch real-world changes
to the road graph — construction, closures, new highway segments, or
the seasonal flooding common to tropical regions. The roadmap's 1.2
proposal is to refresh the local road tile weekly rather than per-run.

This module adds two things:

  1. `RoadNetworkTileCache` — pure age-based freshness logic over the
     existing `overpass_raw_dump.osm` path. Returns "fresh" / "stale" /
     "missing". The decision is configurable via
     `REOS_ROAD_NETWORK_REFRESH_DAYS` (default 7).

  2. `OSRMRouteClient` — HTTP client for an external OSRM service (the
     production deployment runs OSRM in a Docker container outside the
     platform; this client talks to it over its `route/v1/driving/...`
     and `table/v1/driving/...` endpoints). Includes a cassette mode
     for deterministic CI: `REOS_OSRM_CASSETTE_DIR` points at saved JSON
     fixtures.

The graph extractor consumes (1) directly; the OSRM client (2) is the
forward-looking surface for callers that need *route-quality* answers
(travel time, real road distance) rather than raw graph distances.

Reference: docs-vault:docs/08-knowledge/wtb/improvement-plan/2026-05-18_research-roadmap.md §1.2.
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
import time
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Any

import httpx

logger = logging.getLogger(__name__)


# ── Freshness ──────────────────────────────────────────────────────────────


DEFAULT_REFRESH_DAYS = 7
DEFAULT_OSRM_TIMEOUT_SECONDS = 20.0


def resolve_road_network_refresh_days() -> int:
    """Read `REOS_ROAD_NETWORK_REFRESH_DAYS` (default 7, clamped to ≥1)."""
    raw = os.getenv("REOS_ROAD_NETWORK_REFRESH_DAYS", "").strip()
    if not raw:
        return DEFAULT_REFRESH_DAYS
    try:
        value = int(raw)
    except (TypeError, ValueError):
        return DEFAULT_REFRESH_DAYS
    return max(1, value)


def resolve_osrm_endpoint() -> str | None:
    """Read `REOS_OSRM_ENDPOINT` (e.g. http://localhost:5000) or None."""
    raw = os.getenv("REOS_OSRM_ENDPOINT", "").strip()
    return raw or None


def resolve_osrm_cassette_dir() -> Path | None:
    raw = os.getenv("REOS_OSRM_CASSETTE_DIR", "").strip()
    if not raw:
        return None
    path = Path(raw).expanduser()
    if not path.exists() or not path.is_dir():
        logger.warning(
            "REOS_OSRM_CASSETTE_DIR=%s does not exist; cassette mode disabled.", path,
        )
        return None
    return path


class TileFreshness(str, Enum):
    """Outcome of a freshness check.

    - FRESH:   the on-disk tile is within the TTL window — reuse it.
    - STALE:   the tile is older than the TTL — the caller should refresh
               it from Overpass (or another source) on the next opportunity.
    - MISSING: no tile file exists — must fetch from scratch.
    """
    FRESH = "fresh"
    STALE = "stale"
    MISSING = "missing"


@dataclass(frozen=True)
class TileFreshnessReport:
    """Verdict + diagnostics for one freshness check."""

    status: TileFreshness
    path: Path
    age_days: float | None
    ttl_days: int
    refreshed_at_iso: str | None
    reason: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "status": self.status.value,
            "path": str(self.path),
            "age_days": (round(self.age_days, 3) if self.age_days is not None else None),
            "ttl_days": self.ttl_days,
            "refreshed_at": self.refreshed_at_iso,
            "reason": self.reason,
        }


class RoadNetworkTileCache:
    """Age-based freshness wrapper around any on-disk road-tile artefact.

    The cache itself does NOT fetch — it inspects the file's `mtime` and
    answers whether the caller should reuse or refresh. This keeps the
    refresh path pluggable: the extractor decides how to obtain a new
    tile (Overpass-direct, OSRM, Planet OSM), the cache just decides
    *whether* to.

    A companion `<path>.refreshed_at.json` sidecar carries the ISO
    timestamp of the last successful refresh so the freshness check
    survives filesystem mtime quirks (NTFS preserves on copy, some Linux
    FSes don't, etc.). When the sidecar is absent, falls back to mtime.
    """

    def __init__(
        self,
        *,
        tile_path: Path,
        ttl_days: int | None = None,
    ) -> None:
        self._tile_path = Path(tile_path)
        self._ttl_days = int(ttl_days) if ttl_days is not None else resolve_road_network_refresh_days()

    @property
    def tile_path(self) -> Path:
        return self._tile_path

    @property
    def sidecar_path(self) -> Path:
        return self._tile_path.with_suffix(self._tile_path.suffix + ".refreshed_at.json")

    @property
    def ttl_days(self) -> int:
        return self._ttl_days

    # ── Public API ────────────────────────────────────────────────────

    def check(self) -> TileFreshnessReport:
        """Return the freshness verdict + diagnostics."""
        if not self._tile_path.exists():
            return TileFreshnessReport(
                status=TileFreshness.MISSING,
                path=self._tile_path,
                age_days=None,
                ttl_days=self._ttl_days,
                refreshed_at_iso=None,
                reason=f"tile file not found at {self._tile_path}",
            )

        refreshed_iso = self._read_sidecar_iso()
        age_seconds = self._compute_age_seconds(refreshed_iso=refreshed_iso)
        age_days = age_seconds / 86400.0 if age_seconds is not None else None

        if age_days is None:
            # Unable to determine age — fail-conservative as STALE so the
            # caller refreshes rather than reusing an indeterminate file.
            return TileFreshnessReport(
                status=TileFreshness.STALE,
                path=self._tile_path,
                age_days=None,
                ttl_days=self._ttl_days,
                refreshed_at_iso=refreshed_iso,
                reason="age indeterminate (no sidecar + unreadable mtime)",
            )

        if age_days <= self._ttl_days:
            return TileFreshnessReport(
                status=TileFreshness.FRESH,
                path=self._tile_path,
                age_days=age_days,
                ttl_days=self._ttl_days,
                refreshed_at_iso=refreshed_iso,
                reason=f"age {age_days:.2f}d ≤ ttl {self._ttl_days}d",
            )

        return TileFreshnessReport(
            status=TileFreshness.STALE,
            path=self._tile_path,
            age_days=age_days,
            ttl_days=self._ttl_days,
            refreshed_at_iso=refreshed_iso,
            reason=f"age {age_days:.2f}d > ttl {self._ttl_days}d",
        )

    def mark_refreshed(self, *, refreshed_at_iso: str | None = None) -> None:
        """Persist a `refreshed_at` sidecar after a successful fetch.

        The extractor calls this after writing a new tile to disk so the
        next run can decide freshness without relying on mtime.
        """
        try:
            self.sidecar_path.parent.mkdir(parents=True, exist_ok=True)
            payload = {
                "refreshed_at": refreshed_at_iso or self._utcnow_iso(),
                "tile_size_bytes": self._tile_path.stat().st_size if self._tile_path.exists() else None,
            }
            self.sidecar_path.write_text(
                json.dumps(payload, indent=2), encoding="utf-8",
            )
        except OSError as exc:
            logger.warning(
                "RoadNetworkTileCache: failed to write sidecar %s: %s",
                self.sidecar_path, exc,
            )

    # ── Helpers ───────────────────────────────────────────────────────

    def _read_sidecar_iso(self) -> str | None:
        if not self.sidecar_path.exists():
            return None
        try:
            payload = json.loads(self.sidecar_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return None
        if not isinstance(payload, dict):
            return None
        iso = payload.get("refreshed_at")
        return str(iso) if iso else None

    def _compute_age_seconds(self, *, refreshed_iso: str | None) -> float | None:
        # Prefer the sidecar timestamp (survives copy operations).
        if refreshed_iso:
            try:
                from datetime import datetime, timezone

                refreshed = datetime.fromisoformat(refreshed_iso.replace("Z", "+00:00"))
                if refreshed.tzinfo is None:
                    refreshed = refreshed.replace(tzinfo=timezone.utc)
                return max(0.0, (datetime.now(timezone.utc) - refreshed).total_seconds())
            except (TypeError, ValueError):
                pass
        # Fall back to file mtime.
        try:
            mtime = self._tile_path.stat().st_mtime
        except OSError:
            return None
        return max(0.0, time.time() - mtime)

    @staticmethod
    def _utcnow_iso() -> str:
        from datetime import datetime, timezone
        return datetime.now(timezone.utc).isoformat()


# ── OSRM HTTP client ──────────────────────────────────────────────────────


@dataclass(frozen=True)
class OSRMRoute:
    """Compact view of an OSRM `route/v1/driving/...` response.

    The full OSRM payload is dense (route geometry, leg-level metrics,
    annotations). We expose the fields callers need without forcing them
    to learn the full schema.
    """

    distance_m: float
    duration_s: float
    waypoint_count: int
    raw: dict[str, Any]


@dataclass(frozen=True)
class OSRMTable:
    """Distance / duration matrix from `table/v1/driving/...`."""

    distances_m: list[list[float | None]]
    durations_s: list[list[float | None]]
    source_count: int
    destination_count: int
    raw: dict[str, Any]


class OSRMRouteClient:
    """HTTP client over a self-hosted OSRM endpoint.

    Construction is offline-safe: with no endpoint configured AND no
    cassette directory present, every method short-circuits to `None`
    with a warning. The verifier-style "feature-flag everything
    experimental" pattern keeps the default install path identical to
    pre-Step-12 behaviour.

    Cassette mode is the deterministic CI path: set
    `REOS_OSRM_CASSETTE_DIR` to a directory of `<cache_key>.json` files
    and the client reads from disk instead of HTTP. The cache_key is a
    sha256-of-canonical-request so test authors can derive fixture names
    without running the live service.
    """

    def __init__(
        self,
        *,
        endpoint: str | None = None,
        cassette_dir: Path | None = None,
        timeout_seconds: float | None = None,
        http_client: httpx.Client | None = None,
    ) -> None:
        self._endpoint = (endpoint or resolve_osrm_endpoint() or "").rstrip("/")
        self._cassette_dir = cassette_dir if cassette_dir is not None else resolve_osrm_cassette_dir()
        self._timeout = float(timeout_seconds) if timeout_seconds is not None else DEFAULT_OSRM_TIMEOUT_SECONDS
        self._http_client = http_client  # tests inject for full isolation

    @property
    def endpoint(self) -> str | None:
        return self._endpoint or None

    @property
    def cassette_mode(self) -> bool:
        return self._cassette_dir is not None

    @property
    def is_ready(self) -> bool:
        """True when EITHER an endpoint OR a cassette dir is configured."""
        return bool(self._endpoint) or self._cassette_dir is not None

    # ── Public API ────────────────────────────────────────────────────

    def route(
        self,
        *,
        origin: tuple[float, float],
        destination: tuple[float, float],
        profile: str = "driving",
        overview: str = "false",
    ) -> OSRMRoute | None:
        """Driving route from `origin` to `destination` (lat, lon tuples)."""
        if not self.is_ready:
            return None
        path = f"/route/v1/{profile}/{origin[1]:.6f},{origin[0]:.6f};{destination[1]:.6f},{destination[0]:.6f}"
        params = {"overview": overview, "alternatives": "false"}
        payload = self._fetch_json(path=path, params=params)
        if not isinstance(payload, dict):
            return None
        routes = payload.get("routes") or []
        if not routes:
            return None
        primary = routes[0]
        try:
            distance = float(primary.get("distance", 0.0) or 0.0)
            duration = float(primary.get("duration", 0.0) or 0.0)
        except (TypeError, ValueError):
            return None
        waypoints = payload.get("waypoints") or []
        return OSRMRoute(
            distance_m=distance,
            duration_s=duration,
            waypoint_count=len(waypoints),
            raw=payload,
        )

    def table(
        self,
        *,
        sources: list[tuple[float, float]],
        destinations: list[tuple[float, float]] | None = None,
        profile: str = "driving",
    ) -> OSRMTable | None:
        """Distance / duration matrix. `destinations=None` means "use sources"."""
        if not self.is_ready:
            return None
        all_points = list(sources)
        if destinations:
            all_points = all_points + list(destinations)
        if not all_points:
            return None
        coord_str = ";".join(f"{lon:.6f},{lat:.6f}" for lat, lon in all_points)
        path = f"/table/v1/{profile}/{coord_str}"
        params: dict[str, str] = {"annotations": "distance,duration"}
        if destinations:
            n_src = len(sources)
            n_dst = len(destinations)
            params["sources"] = ";".join(str(i) for i in range(n_src))
            params["destinations"] = ";".join(str(i) for i in range(n_src, n_src + n_dst))
        payload = self._fetch_json(path=path, params=params)
        if not isinstance(payload, dict):
            return None
        distances = payload.get("distances")
        durations = payload.get("durations")
        if not isinstance(distances, list) or not isinstance(durations, list):
            return None
        src_count = len(sources)
        dst_count = len(destinations) if destinations else len(sources)
        return OSRMTable(
            distances_m=[[None if v is None else float(v) for v in row] for row in distances],
            durations_s=[[None if v is None else float(v) for v in row] for row in durations],
            source_count=src_count,
            destination_count=dst_count,
            raw=payload,
        )

    # ── Internals ─────────────────────────────────────────────────────

    def _fetch_json(self, *, path: str, params: dict[str, str]) -> Any | None:
        # Cassette path: deterministic CI replay.
        if self._cassette_dir is not None:
            return self._read_cassette(path=path, params=params)
        if not self._endpoint:
            return None
        url = f"{self._endpoint}{path}"
        try:
            client = self._http_client or httpx.Client(timeout=self._timeout)
            close_after = self._http_client is None
            try:
                response = client.get(url, params=params)
                response.raise_for_status()
                return response.json()
            finally:
                if close_after:
                    client.close()
        except (httpx.HTTPError, ValueError, OSError) as exc:
            logger.warning("OSRM request to %s failed: %s", url, exc)
            return None

    def _read_cassette(self, *, path: str, params: dict[str, str]) -> Any | None:
        if self._cassette_dir is None:
            return None
        key = _cassette_key(path=path, params=params)
        cassette_path = self._cassette_dir / f"{key}.json"
        if not cassette_path.exists():
            logger.debug(
                "OSRM cassette miss for key=%s (path=%s params=%s)",
                key, path, params,
            )
            return None
        try:
            return json.loads(cassette_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            logger.warning("OSRM cassette read error %s: %s", cassette_path, exc)
            return None


def _cassette_key(*, path: str, params: dict[str, str]) -> str:
    """Deterministic key for a (path, params) tuple.

    Test authors can compute this with the standalone function:
        >>> _cassette_key(path="/route/v1/driving/...", params={"overview": "false"})

    so fixture filenames are reproducible without spinning up OSRM.
    """
    canonical = json.dumps(
        {"path": path, "params": dict(sorted(params.items()))},
        sort_keys=True,
        separators=(",", ":"),
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:24]


__all__ = (
    "DEFAULT_OSRM_TIMEOUT_SECONDS",
    "DEFAULT_REFRESH_DAYS",
    "OSRMRoute",
    "OSRMRouteClient",
    "OSRMTable",
    "RoadNetworkTileCache",
    "TileFreshness",
    "TileFreshnessReport",
    "_cassette_key",
    "resolve_osrm_cassette_dir",
    "resolve_osrm_endpoint",
    "resolve_road_network_refresh_days",
)
