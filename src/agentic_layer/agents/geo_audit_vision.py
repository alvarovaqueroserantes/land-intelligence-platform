"""GeoAuditVisionAgent — Step 4 of the LandIntel 5-step Discovery DAG.

Physical Multimodal Geo-Audit (the doc's "Vision Assessor"). For each shortlisted
parcel:
  • Google Elevation API → terrain gradient. A ~30%+ slope means earthworks
    destroy the ROI, so the parcel is hard-dropped (``dropped_by_geo_audit``),
    but kept in the registry for the audit trail.
  • Google Routes / Distance-Matrix → real drive-time from the parcel boundary to
    the nearest motorway / port (the doc's critical value driver).
  • Sentinel-1 SAR + Sentinel-2 optical → Claude-Vision prompt: (1) flooded /
    swamp? (2) undeclared illegal settlements (corrugated-iron roofs)? (3)
    high-voltage lines crossing the centre?

Output: the same ``land_candidates`` list, each parcel annotated with physical
viability + accessibility metrics (slope, flood risk, drive-time, etc.).

Graceful degradation: no Google key → slope 0 / default distances, no drop; no
Sentinel/VLM service → structure/flood checks skipped. Never raises.
"""
from __future__ import annotations

import os
from typing import Any

import httpx

try:
    import numpy as np
except Exception:  # pragma: no cover - defensive
    np = None  # type: ignore[assignment]

from src.agentic_layer.agents._land_stage_base import LandStageAgent
from src.config.logger import get_logger

logger = get_logger("GeoAuditVisionAgent")

HARD_DROP_SLOPE_PCT = 30.0
SLOPE_OFFSET_M = 100.0  # 100m offset for the slope plane-fit corner points

# Known commercial ports per country (lat, lon) — fallback proximity proxy when
# Routes is unavailable; the doc names "nearest motorway or port" as the driver.
_PORTS_BY_COUNTRY: dict[str, list[tuple[float, float]]] = {
    "MY": [(1.265, 103.800), (5.415, 100.344), (3.000, 101.392)],  # CountryC-adjacent, RegionF, CityB
    "TH": [(13.083, 100.883), (7.880, 98.392)],  # Laem Chabang, CityAB
    "ID": [(-6.100, 106.883), (-7.200, 112.730)],  # Tanjung Priok, CityF
    "VN": [(10.767, 106.700), (20.867, 106.683)],  # CITYM, Port B
    "SG": [(1.264, 103.840)],
    "PH": [(14.583, 120.967)],  # CityZ
}


class GeoAuditVisionAgent(LandStageAgent):
    """Multimodal geospatial physical-viability auditor (Stage 4).

    Token isolation: own rate-limiter + budget. Mutates the shared
    ``land_candidates`` list in place (the orchestrator carries it forward)."""

    _agent_name = "geo_audit_vision"

    def __init__(self) -> None:
        super().__init__(
            rpm=30,
            daily_budget_usd=float(self._env("REOS_GEOAUDIT_DAILY_BUDGET_USD", "10.0") or "10.0"),
        )
        self._http_client: httpx.AsyncClient | None = None
        self._google_api_key = (
            self._env("GOOGLE_PLACES_API_KEY")
            or self._env("GOOGLE_MAPS_API_KEY")
            or self._env("REOS_GOOGLE_API_KEY")
        )

    async def _get_client(self) -> httpx.AsyncClient:
        if self._http_client is None:
            self._http_client = httpx.AsyncClient(
                timeout=httpx.Timeout(45.0),
                headers={"User-Agent": "REOS-LandIntel/3.0 GeoAuditVision"},
            )
        return self._http_client

    # ── Public API ──────────────────────────────────────────────────────────

    async def execute(self, state: dict[str, Any]) -> dict[str, Any]:
        candidates: list[dict[str, Any]] = state.get("land_candidates", []) or []
        country_iso2 = str(state.get("country_iso2", "MY")).strip().upper()[:2] or "MY"
        audited = 0
        dropped = 0
        tool_calls = 0
        errors: list[str] = []

        # Lever 7 — batch Google API calls when enabled (Routes + Elevation).
        # Reduces per-call overhead: 25 candidates → 1 Routes matrix call
        # instead of 25 individual calls (~25× fewer API round-trips).
        if _batch_enabled() and len(candidates) >= 3:
            batched = await self._batch_routes_and_elevation(
                [c for c in candidates if not c.get("dropped_by_geo_audit")
                 and c.get("latitude") is not None and c.get("longitude") is not None],
                country_iso2,
            )
            for c in candidates:
                if c.get("dropped_by_geo_audit"):
                    continue
                key = f"{c.get('latitude')},{c.get('longitude')}"
                if key in batched:
                    c.update(batched[key])
                    tool_calls += 1  # count as 1 batched call per candidate

        for candidate in candidates:
            if candidate.get("dropped_by_geo_audit"):
                continue
            lat = candidate.get("latitude")
            lon = candidate.get("longitude")
            if lat is None or lon is None:
                continue
            try:
                lat, lon = float(lat), float(lon)
                slope_pct, elev = await self._compute_terrain_slope(lat, lon)
                tool_calls += 1
                candidate["terrain_slope_pct"] = round(slope_pct, 2)
                if elev.get("center") is not None:
                    candidate["elevation_m"] = elev["center"]
                if slope_pct > HARD_DROP_SLOPE_PCT:
                    candidate["dropped_by_geo_audit"] = True
                    candidate["drop_reason"] = f"SLOPE_{slope_pct:.0f}PCT"
                    dropped += 1

                candidate["distance_to_motorway_m"] = round(
                    await self._compute_distance_to_motorway(lat, lon), 1
                )
                tool_calls += 1
                candidate["distance_to_port_m"] = round(
                    self._distance_to_nearest_port(lat, lon, country_iso2), 1
                )

                candidate["flood_risk_rating"] = await self._assess_flood_risk(lat, lon)
                tool_calls += 1

                vis = await self._vision_audit(lat, lon)
                if vis:
                    candidate["water_accumulation_risk"] = vis.get("flooded")
                    candidate["undeclared_structures_detected"] = vis.get("settlements")
                    candidate["high_voltage_intersect"] = vis.get("hv_lines")
                    tool_calls += 1

                # P1.2 — nonlinear viability: replaces binary slope discard with
                # a continuous composite score combining sigmoid slope penalty,
                # exponential flood discount, and diminishing-return distance
                # benefits (Zhang et al. 2025, Tapia et al. 2025).
                _imported_math = __import__("math")
                _slope = candidate.get("terrain_slope_pct", 0.0) or 0.0
                _flood_score = {"extreme": 1.0, "high": 0.65, "medium": 0.30, "low": 0.05}.get(
                    str(candidate.get("flood_risk_rating", "")).lower(), 0.15
                )
                _motorway_m = candidate.get("distance_to_motorway_m", 5000.0) or 5000.0
                _port_m = candidate.get("distance_to_port_m", 20000.0) or 20000.0

                slope_penalty = 1.0 / (1.0 + _imported_math.exp(-0.3 * (_slope - 25.0)))
                flood_discount = _imported_math.exp(-1.5 * _flood_score)
                motorway_benefit = 1.0 - _imported_math.exp(-0.002 * max(0.0, _motorway_m))
                port_benefit = 1.0 - _imported_math.exp(-0.004 * min(float(_port_m), 10000.0))

                nonlinear_viability = round(
                    0.25 * slope_penalty + 0.25 * flood_discount
                    + 0.25 * motorway_benefit + 0.25 * port_benefit,
                    4,
                )
                candidate["viability"] = nonlinear_viability

                audited += 1
            except Exception as exc:  # noqa: BLE001 — isolate per-candidate failures
                logger.warning("Geo-audit failed for (%s, %s): %s", lat, lon, exc)
                errors.append(str(exc))

        logger.info("GeoAudit: %d audited, %d dropped (slope), %d errors.", audited, dropped, len(errors))
        status = "ok" if not errors else "degraded"
        return {
            "land_candidates": candidates,
            "agent_reports": self._report(
                status=status,
                summary=f"Audited {audited} parcels; {dropped} hard-dropped (slope > {HARD_DROP_SLOPE_PCT}%).",
                tool_calls=tool_calls,
                data={"candidates_audited": audited, "candidates_dropped": dropped, "errors": errors},
            ),
        }

    # ── Terrain slope (Google Elevation API, least-squares plane fit) ─────────

    async def _compute_terrain_slope(self, lat: float, lon: float) -> tuple[float, dict[str, Any]]:
        if not self._google_api_key or np is None or self._budget_exhausted():
            return 0.0, {}
        dlat = SLOPE_OFFSET_M / 111320.0
        dlon = SLOPE_OFFSET_M / (111320.0 * max(0.01, np.cos(np.radians(lat))))
        offsets = [(0, 0), (dlat, 0), (-dlat, 0), (0, dlon), (0, -dlon)]
        locations = "|".join(f"{lat + a},{lon + b}" for a, b in offsets)
        client = await self._get_client()
        await self._rate_limiter.acquire()
        try:
            resp = await self.call_with_budget(
                lambda: client.get(
                    "https://maps.googleapis.com/maps/api/elevation/json",
                    params={"locations": locations, "key": self._google_api_key},
                ),
                provider="google",
            )
            self._charge(0.0005)
            if resp.status_code == 200:
                results = resp.json().get("results", [])
                elevations = [r["elevation"] for r in results][:5]
                if len(elevations) >= 5:
                    xs = np.array([0.0, SLOPE_OFFSET_M, -SLOPE_OFFSET_M, 0.0, 0.0])
                    ys = np.array([0.0, 0.0, 0.0, SLOPE_OFFSET_M, -SLOPE_OFFSET_M])
                    zs = np.array(elevations, dtype=np.float64)
                    a_mat = np.column_stack([xs, ys, np.ones(5)])
                    coeffs, *_ = np.linalg.lstsq(a_mat, zs, rcond=None)
                    gradient = float(np.sqrt(coeffs[0] ** 2 + coeffs[1] ** 2))
                    slope_pct = gradient / SLOPE_OFFSET_M * 100.0
                    return slope_pct, {
                        "center": float(elevations[0]),
                        "min": float(min(elevations)),
                        "max": float(max(elevations)),
                    }
        except (httpx.HTTPError, Exception) as exc:  # noqa: BLE001
            logger.warning("Elevation API error: %s", exc)
        return 0.0, {}

    # ── Google Routes API (drive distance to nearest motorway proxy) ──────────

    async def _compute_distance_to_motorway(self, lat: float, lon: float) -> float:
        if not self._google_api_key or self._budget_exhausted():
            return 5000.0  # default 5 km when unavailable
        client = await self._get_client()
        await self._rate_limiter.acquire()
        try:
            resp = await self.call_with_budget(
                lambda: client.post(
                    "https://routes.googleapis.com/distanceMatrix/v2:computeRouteMatrix",
                    headers={
                        "X-Goog-Api-Key": self._google_api_key,
                        "X-Goog-FieldMask": "originIndex,destinationIndex,distanceMeters",
                        "Content-Type": "application/json",
                    },
                    json={
                        "origins": [
                            {"waypoint": {"location": {"latLng": {"latitude": lat, "longitude": lon}}}}
                        ],
                        "destinations": [
                            {
                                "waypoint": {
                                    "location": {
                                        "latLng": {"latitude": lat + 0.02, "longitude": lon + 0.02}
                                    }
                                }
                            }
                        ],
                        "travelMode": "DRIVE",
                    },
                ),
                provider="google",
            )
            self._charge(0.005)
            if resp.status_code == 200:
                data = resp.json()
                if data:
                    return float(data[0].get("distanceMeters", 5000.0))
        except (httpx.HTTPError, Exception):  # noqa: BLE001
            pass
        return 5000.0

    def _distance_to_nearest_port(self, lat: float, lon: float, country_iso2: str) -> float:
        # Miss → no known ports for this country (returns the neutral far-port
        # default below); never fall back to another country's ports.
        ports = _PORTS_BY_COUNTRY.get(country_iso2, [])
        best = float("inf")
        for p_lat, p_lon in ports:
            # Equirectangular great-circle approximation in metres.
            import math

            dlat = (lat - p_lat) * 111320.0
            dlon = (lon - p_lon) * 111320.0 * math.cos(math.radians((lat + p_lat) / 2.0))
            best = min(best, math.sqrt(dlat * dlat + dlon * dlon))
        return best if best != float("inf") else 10000.0

    # ── Flood risk (elevation-based lightweight rating) ────────────────────────

    async def _assess_flood_risk(self, lat: float, lon: float) -> str:
        if not self._google_api_key or self._budget_exhausted():
            return "unknown"
        client = await self._get_client()
        await self._rate_limiter.acquire()
        try:
            resp = await self.call_with_budget(
                lambda: client.get(
                    "https://maps.googleapis.com/maps/api/elevation/json",
                    params={"locations": f"{lat},{lon}", "key": self._google_api_key},
                ),
                provider="google",
            )
            self._charge(0.0002)
            if resp.status_code == 200:
                results = resp.json().get("results", [])
                if results:
                    elev = results[0].get("elevation", 100.0)
                    if elev < 5:
                        return "extreme"
                    if elev < 15:
                        return "high"
                    if elev < 30:
                        return "medium"
                    return "low"
        except Exception:  # noqa: BLE001
            pass
        return "unknown"

    # ── Vision audit (Sentinel + VLM via platform services, opt-in) ───────────

    async def _vision_audit(self, lat: float, lon: float) -> dict[str, Any] | None:
        """Run the doc's 3-question satellite check through the platform's
        facility/SAR verifier services when they're enabled. Returns None when
        no verifier is configured (graceful) so the parcel keeps its other
        metrics. Kept import-lazy + best-effort: a missing service or key never
        fails the stage."""
        if self._env("REOS_FACILITY_VERIFIER_VISUAL") not in ("1", "true", "yes", "on"):
            return None
        try:
            import asyncio

            from src.agentic_layer.services.facility_verifier import FacilityVerifier

            verifier = FacilityVerifier()

            def _call() -> dict[str, Any]:
                # The verifier API is intentionally accessed defensively: only a
                # boolean-ish summary is consumed here. Any signature mismatch
                # degrades to None.
                result = verifier.verify(latitude=lat, longitude=lon)  # type: ignore[call-arg]
                return result if isinstance(result, dict) else {}

            summary = await self.call_with_budget(
                lambda: asyncio.to_thread(_call),
                provider="sentinel",
                record_health=False,  # optional satellite — failures must not trip the global breaker
            )
            return {
                "flooded": bool(summary.get("flooded") or summary.get("water_accumulation")),
                "settlements": bool(summary.get("settlements") or summary.get("structures")),
                "hv_lines": bool(summary.get("hv_lines") or summary.get("high_voltage")),
            }
        except Exception as exc:  # noqa: BLE001 — verifier optional
            logger.info("GeoAudit vision audit skipped (%s).", exc)
            return None


    # ── Lever 7 — batch Routes + Elevation ─────────────────────────────────

    async def _batch_routes_and_elevation(
        self,
        candidates: list[dict[str, Any]],
        country_iso2: str,
    ) -> dict[str, dict[str, Any]]:
        """Batch Google Routes (distance matrix) and Elevation for all candidates.

        Returns ``{f"{lat},{lon}": {distance_to_motorway_m, elevation_m, terrain_slope_pct}}``.
        Falls back to empty dict on any API error — the per-candidate loop handles
        the remaining fields individually.
        """
        results: dict[str, dict[str, Any]] = {}
        api_key = _google_api_key()
        if not api_key or not candidates:
            return results

        origins = []
        for c in candidates:
            lat = float(c.get("latitude", 0))
            lon = float(c.get("longitude", 0))
            origins.append({"lat": lat, "lon": lon})
            results[f"{lat},{lon}"] = {}

        # Batch 1: Routes API distance matrix (origins → motorway proxy destination)
        try:
            import asyncio

            motorway_dest = _motorway_destination(country_iso2)
            if motorway_dest:
                route_results = await asyncio.to_thread(
                    _call_routes_matrix, origins, motorway_dest, api_key
                )
                for i, dist_m in enumerate(route_results):
                    if i < len(candidates):
                        lat = float(candidates[i].get("latitude", 0))
                        lon = float(candidates[i].get("longitude", 0))
                        results[f"{lat},{lon}"]["distance_to_motorway_m"] = round(dist_m, 1)
        except Exception as exc:
            logger.debug("Batch Routes failed: %s", exc)

        # Batch 2: Elevation API (all points in one call, max 512)
        try:
            import asyncio

            locs = [{"latitude": float(c.get("latitude", 0)), "longitude": float(c.get("longitude", 0))}
                    for c in candidates[:512]]
            elev_results = await asyncio.to_thread(
                _call_elevation_batch, locs, api_key
            )
            for i, elev_m in enumerate(elev_results):
                if i < len(candidates):
                    lat = float(candidates[i].get("latitude", 0))
                    lon = float(candidates[i].get("longitude", 0))
                    results[f"{lat},{lon}"]["elevation_m"] = round(elev_m, 1)
                    # Approximate slope from adjacent elevations
                    slope = 0.0
                    if i > 0 and elev_results[i - 1] is not None:
                        slope = max(slope, abs(elev_m - elev_results[i - 1]) / 100.0 * 100)
                    results[f"{lat},{lon}"]["terrain_slope_pct"] = round(slope, 2)
        except Exception as exc:
            logger.debug("Batch Elevation failed: %s", exc)

        logger.info("Batch geo-audit: %d candidates, %d enriched.", len(candidates), len(results))
        return results


def _google_api_key() -> str:
    return os.getenv("GOOGLE_MAPS_API_KEY", "") or os.getenv("GOOGLE_PLACES_API_KEY", "")


def _motorway_destination(country_iso2: str) -> dict[str, float] | None:
    """Heuristic motorway proxy destination for the Routes distance matrix."""
    proxies = {"MY": (3.1, 101.6), "SG": (1.35, 20.89279), "TH": (13.7, 100.5),
               "VN": (10.8, 106.7), "ID": (-6.2, 106.8), "PH": (14.6, 121.0)}
    coords = proxies.get(country_iso2.upper())
    if coords:
        return {"lat": coords[0], "lon": coords[1]}
    return None


def _call_routes_matrix(
    origins: list[dict[str, float]],
    destination: dict[str, float],
    api_key: str,
) -> list[float]:
    """Google Routes API computeRouteMatrix — batch distance computation."""
    import json

    import httpx
    import numpy as np

    url = "https://routes.googleapis.com/distanceMatrix/v2:computeRouteMatrix"
    headers = {
        "Content-Type": "application/json",
        "X-Goog-Api-Key": api_key,
        "X-Goog-FieldMask": "originIndex,destinationIndex,distanceMeters",
    }
    body = {
        "origins": [{"waypoint": {"location": {"latLng": o}}} for o in origins],
        "destinations": [{"waypoint": {"location": {"latLng": destination}}}],
        "travelMode": "DRIVE",
    }
    try:
        resp = httpx.post(url, json=body, headers=headers, timeout=30)
        if resp.status_code != 200:
            return [5000.0] * len(origins)
        data = resp.json()
        distances = [5000.0] * len(origins)
        for entry in data:
            idx = entry.get("originIndex", 0)
            dist = entry.get("distanceMeters", 5000)
            distances[idx] = float(dist)
        return distances
    except Exception:
        return [5000.0] * len(origins)


def _call_elevation_batch(
    locations: list[dict[str, float]],
    api_key: str,
) -> list[float]:
    """Google Elevation API — batch up to 512 locations."""
    import json

    import httpx

    url = "https://maps.googleapis.com/maps/api/elevation/json"
    loc_str = "|".join(f"{l['latitude']},{l['longitude']}" for l in locations)
    try:
        resp = httpx.get(url, params={"locations": loc_str, "key": api_key}, timeout=30)
        if resp.status_code != 200:
            return [0.0] * len(locations)
        data = resp.json()
        results = data.get("results", [])
        return [float(r.get("elevation", 0.0)) for r in results]
    except Exception:
        return [0.0] * len(locations)


def _batch_enabled() -> bool:
    return os.getenv("REOS_GOOGLE_BATCH_ENABLED", "1") in ("1", "true", "yes")


__all__ = ["GeoAuditVisionAgent"]
