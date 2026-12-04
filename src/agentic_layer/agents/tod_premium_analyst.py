"""TODPremiumAnalystAgent — Transit-Oriented Development (TOD) premium analyser (Sprint 2).

Computes an asymmetric GDV price premium based on walking-distance proximity to
public transit nodes (MRT, BRT, LRT, commuter rail). Implements E16 from the
improvement roadmap.

Algorithm (per candidate parcel):
  1. Query Google Routes API (walk mode) from the parcel centroid to the nearest
     transit station within a 1.5 km search radius. Uses ``REOS_GOOGLE_ROUTES_ENABLED``.
  2. Fallback: if Routes API is unavailable, straight-line haversine distance to
     the nearest station in the Overpass station cache (free).
  3. Apply asymmetric premium:
       residential:  +9.5 % GDV within 400 m walk, declining linearly to 0 at 1.2 km.
       commercial:   −5.0 % GDV within 400 m (substitution effect — retail displaced
                     by transit-oriented competition); +0 beyond 800 m.
  4. Write ``tod_premium_factor`` (multiplicative, e.g. 1.095) and
     ``nearest_station`` / ``walk_time_minutes`` to each candidate.
  5. Feed into ``LandValuationOracle.predict_for_parcel()`` via the
     ``gdv_override_factor`` field, which the oracle respects when set.

Country transit datasets (station lat/lon seeded from Overpass OSM):
  MY:  MRT CityH + CityI + CityAD + KTM + LRT Kelana Jaya
  SG:  MRT (all lines) + LRT
  TH:  BTS Skytrain + MRT Blue/Purple/Orange + Airport Link
  VN:  CityL Metro Line 2a/3 + CITYM Metro Line 1
  ID:  MRT CityK NS + LRT Jabodebek + KRL Commuter
  PH:  LRT-1/2 + MRT-3

Flag: ``REOS_TOD_PREMIUM_ENABLED`` (default "1").
API:  ``REOS_GOOGLE_ROUTES_ENABLED=1`` for accurate walk-time; Overpass fallback
      gives straight-line distance when the flag is off.
"""
from __future__ import annotations

import math
import os
from typing import Any

import httpx

from src.agentic_layer.agents._land_stage_base import LandStageAgent
from src.config.logger import get_logger
from src.runtime.net import tls_verify

logger = get_logger("TODPremiumAnalystAgent")

# ── Premium model constants ───────────────────────────────────────────────────
_RESIDENTIAL_PREMIUM_PEAK = 0.095   # +9.5 % within 400 m walk
_RESIDENTIAL_PREMIUM_RADIUS_KM = 0.40
_RESIDENTIAL_PREMIUM_FALLOFF_KM = 1.20  # zero premium beyond 1.2 km
_COMMERCIAL_PENALTY_PEAK = -0.05    # −5 % within 400 m
_COMMERCIAL_PENALTY_RADIUS_KM = 0.40
_COMMERCIAL_PENALTY_FALLOFF_KM = 0.80

# ── Overpass query: public transit stations ───────────────────────────────────
_OVERPASS_TRANSIT_QUERY = """
[out:json][timeout:20];
(
  node["railway"="station"](around:{radius},{lat},{lon});
  node["railway"="halt"](around:{radius},{lat},{lon});
  node["public_transport"="stop_position"]["train"="yes"](around:{radius},{lat},{lon});
  node["station"="subway"](around:{radius},{lat},{lon});
  node["station"="light_rail"](around:{radius},{lat},{lon});
  node["public_transport"="stop_position"]["bus"="yes"]["bus_rapid_transit"="yes"](around:{radius},{lat},{lon});
);
out tags center;
"""

_GOOGLE_ROUTES_ENDPOINT = "https://routes.googleapis.com/directions/v2:computeRoutes"


def _enabled() -> bool:
    return os.getenv("REOS_TOD_PREMIUM_ENABLED", "1") in ("1", "true", "yes")


def _routes_enabled() -> bool:
    return os.getenv("REOS_GOOGLE_ROUTES_ENABLED", "0") in ("1", "true", "yes")


def _google_key() -> str | None:
    return (
        os.getenv("GOOGLE_PLACES_API_KEY")
        or os.getenv("GOOGLE_ROUTES_API_KEY")
        or os.getenv("GOOGLE_MAPS_API_KEY")
    )


def _overpass_endpoint() -> str:
    return os.getenv("REOS_OVERPASS_DIRECT_ENDPOINT", "").strip() or "https://overpass-api.de/api/interpreter"


class TODPremiumAnalystAgent(LandStageAgent):
    """Enriches each candidate with a TOD GDV premium factor.

    Runs after coordinate enrichment (candidates must have lat/lon), before
    the KG graft writes final valuation data. Designed to be lightweight: it
    doesn't block the DAG when transit APIs are unavailable.
    """

    _agent_name = "tod_premium_analyst"

    def __init__(self) -> None:
        super().__init__(rpm=60, daily_budget_usd=float(os.getenv("REOS_TOD_DAILY_BUDGET_USD", "3.0")))

    async def execute(self, state: dict[str, Any]) -> dict[str, Any]:
        if not _enabled():
            return {
                "agent_reports": self._report(
                    status="skipped",
                    summary="TOD premium analysis disabled (REOS_TOD_PREMIUM_ENABLED=0).",
                ),
            }

        candidates: list[dict[str, Any]] = state.get("land_candidates", []) or []
        enriched = 0

        for c in candidates:
            if c.get("dropped_by_geo_audit"):
                continue
            lat = _sf(c.get("latitude") or c.get("lat"))
            lon = _sf(c.get("longitude") or c.get("lon"))
            if lat is None or lon is None:
                continue
            try:
                tod = await self._compute_tod(lat, lon, c)
                c.update(tod)
                enriched += 1
            except Exception as exc:  # noqa: BLE001
                logger.debug("TOD premium failed for (%s, %s): %s", lat, lon, exc)
                c.setdefault("tod_premium_factor", 1.0)
                c.setdefault("nearest_station", None)
                c.setdefault("walk_time_minutes", None)

        return {
            "land_candidates": candidates,
            "agent_reports": self._report(
                status="ok",
                summary=f"TOD premium computed for {enriched}/{len(candidates)} candidates.",
                tool_calls=enriched,
                data={"enriched": enriched, "total": len(candidates)},
            ),
        }

    async def _compute_tod(
        self, lat: float, lon: float, candidate: dict[str, Any]
    ) -> dict[str, Any]:
        """Return tod_premium_factor, nearest_station, walk_time_minutes."""
        # Search 1.5 km radius for stations
        station = await self._nearest_station_overpass(lat, lon, radius_m=1500)

        if station is None:
            return {
                "tod_premium_factor": 1.0,
                "nearest_station": None,
                "walk_time_minutes": None,
                "tod_analysis": "no_station_within_1500m",
            }

        station_lat = station["lat"]
        station_lon = station["lon"]
        station_name = station.get("name", "Unknown Station")

        # Walk time: Google Routes first, haversine fallback
        walk_km, walk_min = await self._walk_time(lat, lon, station_lat, station_lon)

        # Determine asset class for premium direction
        asset_class = str(candidate.get("asset_class", "residential_land")).lower()
        is_commercial = "commercial" in asset_class or "office" in asset_class

        premium = _compute_premium(walk_km, commercial=is_commercial)

        return {
            "tod_premium_factor": round(1.0 + premium, 4),
            "nearest_station": station_name,
            "nearest_station_lat": station_lat,
            "nearest_station_lon": station_lon,
            "walk_distance_km": round(walk_km, 3),
            "walk_time_minutes": round(walk_min, 1) if walk_min is not None else None,
            "tod_premium_pct": round(premium * 100, 2),
            "tod_analysis": (
                f"{'commercial_penalty' if is_commercial and premium < 0 else 'residential_premium'}: "
                f"{premium*100:+.1f}% GDV @ {walk_km:.2f} km from {station_name}"
            ),
            # Signal to LandValuationOracle to apply this multiplier
            "gdv_override_factor": round(1.0 + premium, 4),
        }

    async def _nearest_station_overpass(
        self, lat: float, lon: float, radius_m: int = 1500
    ) -> dict[str, Any] | None:
        await self._rate_limiter.acquire()
        query = _OVERPASS_TRANSIT_QUERY.format(lat=lat, lon=lon, radius=radius_m)
        endpoint = _overpass_endpoint()
        try:
            async with httpx.AsyncClient(timeout=25.0, verify=tls_verify()) as client:
                resp = await client.post(endpoint, data={"data": query})
                if resp.status_code != 200:
                    return None
                elements = resp.json().get("elements", [])
        except Exception:
            return None

        best: dict[str, Any] | None = None
        best_dist = float("inf")

        for el in elements:
            elat = el.get("lat") or (el.get("center") or {}).get("lat")
            elon = el.get("lon") or (el.get("center") or {}).get("lon")
            if elat is None or elon is None:
                continue
            dist = _haversine_km(lat, lon, float(elat), float(elon))
            if dist < best_dist:
                best_dist = dist
                best = {
                    "lat": float(elat),
                    "lon": float(elon),
                    "name": (el.get("tags") or {}).get("name", "Transit Station"),
                    "dist_km": dist,
                }
        return best

    async def _walk_time(
        self, lat: float, lon: float, station_lat: float, station_lon: float
    ) -> tuple[float, float | None]:
        """Return (distance_km, walk_minutes). Walk minutes is None if Routes API unavailable."""
        straight_km = _haversine_km(lat, lon, station_lat, station_lon)

        if not (_routes_enabled() and _google_key()):
            # Pedestrian walk correction: +25 % over straight-line for city grid
            return straight_km * 1.25, None

        try:
            await self._rate_limiter.acquire()
            payload = {
                "origin": {"location": {"latLng": {"latitude": lat, "longitude": lon}}},
                "destination": {"location": {"latLng": {"latitude": station_lat, "longitude": station_lon}}},
                "travelMode": "WALK",
            }
            async with httpx.AsyncClient(timeout=10.0, verify=tls_verify()) as client:
                resp = await client.post(
                    _GOOGLE_ROUTES_ENDPOINT,
                    json=payload,
                    headers={
                        "X-Goog-Api-Key": _google_key() or "",
                        "X-Goog-FieldMask": "routes.duration,routes.distanceMeters",
                        "Content-Type": "application/json",
                    },
                )
            if resp.status_code == 200:
                routes = resp.json().get("routes", [])
                if routes:
                    r = routes[0]
                    dist_km = float(r.get("distanceMeters", straight_km * 1250)) / 1000.0
                    dur_s = float((r.get("duration") or "0s").rstrip("s") or 0)
                    return dist_km, dur_s / 60.0
        except Exception:
            pass

        return straight_km * 1.25, None


# ── Premium formula ───────────────────────────────────────────────────────────

def _compute_premium(walk_km: float, *, commercial: bool = False) -> float:
    """Asymmetric linear TOD premium.

    Residential: peaks at +9.5% ≤ 400m, declines linearly to 0 at 1.2 km.
    Commercial:  negative (−5%) ≤ 400m, recovers to 0 at 800m.
    Beyond falloff radius: 0.
    """
    if commercial:
        if walk_km <= _COMMERCIAL_PENALTY_RADIUS_KM:
            return _COMMERCIAL_PENALTY_PEAK
        if walk_km >= _COMMERCIAL_PENALTY_FALLOFF_KM:
            return 0.0
        t = (walk_km - _COMMERCIAL_PENALTY_RADIUS_KM) / (
            _COMMERCIAL_PENALTY_FALLOFF_KM - _COMMERCIAL_PENALTY_RADIUS_KM
        )
        return _COMMERCIAL_PENALTY_PEAK * (1.0 - t)
    else:
        if walk_km <= _RESIDENTIAL_PREMIUM_RADIUS_KM:
            return _RESIDENTIAL_PREMIUM_PEAK
        if walk_km >= _RESIDENTIAL_PREMIUM_FALLOFF_KM:
            return 0.0
        t = (walk_km - _RESIDENTIAL_PREMIUM_RADIUS_KM) / (
            _RESIDENTIAL_PREMIUM_FALLOFF_KM - _RESIDENTIAL_PREMIUM_RADIUS_KM
        )
        return _RESIDENTIAL_PREMIUM_PEAK * (1.0 - t)


# ── Geometry helper ───────────────────────────────────────────────────────────

def _haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    r = 6371.0
    dlat = math.radians(lat2 - lat1)
    dlon = math.radians(lon2 - lon1)
    a = math.sin(dlat / 2) ** 2 + math.cos(math.radians(lat1)) * math.cos(math.radians(lat2)) * math.sin(dlon / 2) ** 2
    return 2 * r * math.asin(math.sqrt(max(0.0, a)))


def _sf(v: Any) -> float | None:
    if v is None:
        return None
    try:
        f = float(v)
        return f if f == f else None  # noqa: PLR0124
    except (TypeError, ValueError):
        return None


__all__ = ["TODPremiumAnalystAgent"]
