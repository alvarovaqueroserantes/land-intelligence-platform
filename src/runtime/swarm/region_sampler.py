"""Global region sampler (Flow 1 / A1).

Turns "the whole planet" into a finite, systematically-walkable set of regions so
the autonomous swarm can analyse the world **continent by continent, never
repeating a region**, with zero human input.

How it works
------------
- The globe is tiled by **Uber H3** equal-area hexagons (default resolution 2 ≈
  5,882 cells worldwide; ~150 km edge). Each cell's center is a candidate
  *region anchor*; the swarm searches a configurable radius (default 100 km)
  around it.
- Each cell is grouped into a **continent** (coarse lat/lon bounding boxes) and
  filtered to **land** (see ``LandFilter``). Ocean / Antarctica cells are dropped.
- ``next_regions(n)`` hands back the next ``n`` *unvisited* land cells, draining
  one continent fully (in ``continent_order``) before moving to the next, random
  within a continent. Returned cells are recorded in a **durable visited-set** so
  no region is ever repeated; the walk is resumable across restarts. When every
  land cell at the resolution is visited, it returns ``[]`` ("world complete" —
  raise the resolution for finer coverage).

Land precision
--------------
The default land filter is a coarse continent-bbox classifier (offline, no extra
dependency) — it groups + roughly excludes open ocean, but a bbox still contains
sea. For precise land-only sampling install the optional ``global-land-mask``
(``pip install global-land-mask``) — it is auto-detected. The production-grade
filter (Google reverse-geocoding, which *also* yields the country) is wired in
the Google-APIs workstream and can be injected via ``land_filter``.
"""

from __future__ import annotations

import json
import os
import random
import threading
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import h3

from src.config.logger import get_logger

logger = get_logger("Swarm.RegionSampler")

# Coarse continent bounding boxes: (lat_min, lat_max, lon_min, lon_max).
# Antarctica is intentionally excluded (no land relevance). Boxes overlap;
# CLASSIFY_ORDER resolves ties (first match wins). Coarse by design — precise
# country/land comes from the Google reverse-geocode filter (Workstream C).
CONTINENT_BBOXES: dict[str, tuple[float, float, float, float]] = {
    "south_america": (-56.0, 13.0, -82.0, -34.0),
    "north_america": (7.0, 84.0, -168.0, -52.0),
    "oceania": (-48.0, 0.0, 110.0, 180.0),
    "europe": (36.0, 71.0, -25.0, 40.0),
    # asia lat_min reaches below the equator to include SE Asia (CountryA /
    # CountryD / CountryC); oceania is checked first for the lon 110-180 overlap.
    "asia": (-11.0, 78.0, 40.0, 180.0),
    "africa": (-35.0, 37.5, -18.0, 52.0),
}
# Tie-break order for classification (more-specific / less-ambiguous first).
CLASSIFY_ORDER: tuple[str, ...] = (
    "south_america",
    "north_america",
    "oceania",
    "europe",
    "asia",
    "africa",
)
# Default order the swarm *visits* continents (configurable).
DEFAULT_CONTINENT_ORDER: tuple[str, ...] = (
    "asia",
    "europe",
    "africa",
    "north_america",
    "south_america",
    "oceania",
)

# A land filter maps a center (lat, lon) → continent name, or None to drop the
# cell (ocean / Antarctica / uninhabited). Injectable for precision/tests.
LandFilter = Callable[[float, float], str | None]
# A country resolver maps a center (lat, lon) → ISO-2 country, or None.
CountryResolver = Callable[[float, float], str | None]


def google_land_filter(country_of: CountryResolver) -> LandFilter:
    """A4 — precise land filter from a country resolver (e.g. Google reverse
    geocode): a cell is land iff it resolves to a country; the continent bucket
    still comes from the offline bbox classifier (used only for walk ordering)."""

    def _filter(lat: float, lon: float) -> str | None:
        return classify_continent(lat, lon) if country_of(lat, lon) else None

    return _filter


def classify_continent(lat: float, lon: float) -> str | None:
    """Return the continent for a point, or None if it's outside all inhabited
    continent boxes."""
    for name in CLASSIFY_ORDER:
        lat_min, lat_max, lon_min, lon_max = CONTINENT_BBOXES[name]
        if lat_min <= lat <= lat_max and lon_min <= lon <= lon_max:
            return name
    return None


# Trip Nominatim off after this many *consecutive* failures. A dead/unreachable
# public instance would otherwise cost ~11s per cell (10s timeout + 1.1s rate
# limit) forever and silently starve discovery — the swarm walks land cells but
# every one resolves to None, so nothing is ever kept. Once tripped, calls
# short-circuit to None instantly (no sleep, no network) and the operator is told
# once to switch to the Google geocoder.
_NOMINATIM_FAILURE_LIMIT = 8


def nominatim_country_of(lat: float, lon: float) -> str | None:
    """Free OSM Nominatim reverse-geocode: lat/lon → ISO-2 country code.

    Rate-limited to 1 req/sec (Nominatim public instance policy).
    Returns None on any failure — callers fall back to bbox. After
    ``_NOMINATIM_FAILURE_LIMIT`` consecutive failures the geocoder is tripped
    off for the rest of the process to avoid an unbounded timeout stall."""
    import time
    import httpx

    cache: dict[tuple[float, float], str | None] = {}
    # Cache persists across calls as a function attribute so repeated queries
    # for the same H3 cell centre avoid hitting the 1 req/sec rate limiter.
    if not hasattr(nominatim_country_of, "_cache"):
        nominatim_country_of._cache: dict[tuple[float, float], str | None] = {}  # type: ignore
    cache = nominatim_country_of._cache  # type: ignore
    cache_key = (round(lat, 3), round(lon, 3))
    if cache_key in cache:
        return cache[cache_key]

    # Circuit breaker — once tripped, fail fast forever (no sleep, no network).
    if getattr(nominatim_country_of, "_tripped", False):  # type: ignore
        return None
    if not hasattr(nominatim_country_of, "_consecutive_failures"):
        nominatim_country_of._consecutive_failures = 0  # type: ignore

    # Rate limit
    if not hasattr(nominatim_country_of, "_last_call"):
        nominatim_country_of._last_call = 0.0  # type: ignore
    elapsed = time.monotonic() - nominatim_country_of._last_call  # type: ignore
    if elapsed < 1.1:
        time.sleep(1.1 - elapsed)

    try:
        url = (
            f"https://nominatim.openstreetmap.org/reverse"
            f"?lat={lat}&lon={lon}&format=json&zoom=3"
        )
        # Separate connect timeout so an unreachable host / stalled SSL handshake
        # fails in ~4s instead of dragging out the full read window.
        resp = httpx.get(
            url,
            headers={"User-Agent": "Platform-LandIntel/1.0"},
            timeout=httpx.Timeout(10.0, connect=4.0),
        )
        nominatim_country_of._last_call = time.monotonic()  # type: ignore
        if resp.status_code == 200:
            data = resp.json()
            iso2 = (data.get("address", {}) or {}).get("country_code", "")
            result = iso2.upper() if iso2 else None
            nominatim_country_of._consecutive_failures = 0  # type: ignore
            cache[cache_key] = result
            return result
    except Exception:
        nominatim_country_of._last_call = time.monotonic()  # type: ignore
        nominatim_country_of._consecutive_failures += 1  # type: ignore
        if nominatim_country_of._consecutive_failures >= _NOMINATIM_FAILURE_LIMIT:  # type: ignore
            nominatim_country_of._tripped = True  # type: ignore
            logger.error(
                "Nominatim unreachable after %d consecutive failures — tripping the "
                "free reverse-geocoder off for this run. Land cells can no longer be "
                "country-resolved, so discovery will find nothing. Restart the run with "
                "geo_provider=google (REOS_SWARM_LAND_FILTER=google) for a reliable geocoder.",
                _NOMINATIM_FAILURE_LIMIT,
            )
        cache[cache_key] = None
        return None
    cache[cache_key] = None
    return None


def _global_land_mask_is_land() -> Callable[[float, float], bool] | None:
    """Return ``global_land_mask.globe.is_land`` if the optional lib is present,
    else None (coarse mode: rely on the continent bbox alone)."""
    try:
        from global_land_mask import globe  # type: ignore

        return lambda lat, lon: bool(globe.is_land(lat, lon))
    except Exception:  # noqa: BLE001 — optional dependency
        return None


def default_land_filter() -> LandFilter:
    """Continent-bbox classifier, refined by ``global-land-mask`` when available."""
    is_land = _global_land_mask_is_land()
    if is_land is None:
        logger.info(
            "global-land-mask not installed — using coarse continent-bbox land "
            "filter (some ocean cells will be sampled). `pip install "
            "global-land-mask` for precise land-only sampling."
        )

    def _filter(lat: float, lon: float) -> str | None:
        continent = classify_continent(lat, lon)
        if continent is None:
            return None
        if is_land is not None and not is_land(lat, lon):
            return None
        return continent

    return _filter


@dataclass(frozen=True)
class Region:
    """One swarm territory: an H3 cell center + search radius, on a continent."""

    h3_index: str
    continent: str
    latitude: float
    longitude: float
    radius_km: float
    country_iso2: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "h3Index": self.h3_index,
            "continent": self.continent,
            "latitude": self.latitude,
            "longitude": self.longitude,
            "radiusKm": self.radius_km,
            "countryIso2": self.country_iso2,
        }


class RegionSampler:
    """Walks the planet's land cells, continent by continent, never repeating."""

    def __init__(
        self,
        *,
        resolution: int = 2,
        radius_km: float = 100.0,
        state_dir: Path,
        continent_order: tuple[str, ...] = DEFAULT_CONTINENT_ORDER,
        land_filter: LandFilter | None = None,
        country_resolver: CountryResolver | None = None,
        seed: int | None = None,
        cells_by_continent: dict[str, list[str]] | None = None,
        cell_radius_km: dict[str, float] | None = None,
    ) -> None:
        self._resolution = int(resolution)
        self._radius_km = float(radius_km)
        self._state_dir = Path(state_dir)
        self._continent_order = tuple(continent_order)
        self._land_filter = land_filter or default_land_filter()
        self._country_resolver = country_resolver
        self._rng = random.Random(seed)
        self._cells_by_continent = cells_by_continent  # lazy unless injected
        # Optional per-cell search radius (country-focus runs scale the radius to
        # the cell size, so a city-state sweeps locally and a continent broadly).
        # Falls back to the single `radius_km` for any cell not in the map.
        self._cell_radius_km = cell_radius_km or {}
        # Guards the visited-set read-modify-persist cycle so concurrent regions
        # (M3 fan-out) can't both hand out the same cell or race the JSON write.
        self._lock = threading.RLock()
        self._visited = self._load_visited()

    # ── persistence ───────────────────────────────────────────────────────────

    def _visited_path(self) -> Path:
        return self._state_dir / f"regions_visited_res{self._resolution}.json"

    def _load_visited(self) -> set[str]:
        path = self._visited_path()
        if not path.exists():
            return set()
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            return set(data.get("visited", []))
        except Exception as exc:  # noqa: BLE001
            logger.warning("Visited-set unreadable (%s) — starting fresh.", exc)
            return set()

    def _persist_visited(self) -> None:
        self._state_dir.mkdir(parents=True, exist_ok=True)
        path = self._visited_path()
        tmp = path.with_suffix(".json.tmp")
        tmp.write_text(
            json.dumps({"resolution": self._resolution, "visited": sorted(self._visited)}),
            encoding="utf-8",
        )
        os.replace(tmp, path)

    # ── cell enumeration ────────────────────────────────────────────────────────

    def _land_cells_by_continent(self) -> dict[str, list[str]]:
        if self._cells_by_continent is None:
            grouped: dict[str, list[str]] = {name: [] for name in CONTINENT_BBOXES}
            for base in h3.get_res0_cells():
                for cell in h3.cell_to_children(base, self._resolution):
                    lat, lon = h3.cell_to_latlng(cell)
                    continent = self._land_filter(lat, lon)
                    if continent is not None:
                        grouped.setdefault(continent, []).append(cell)
            for cells in grouped.values():
                cells.sort()  # deterministic ordering before shuffling
            self._cells_by_continent = grouped
        return self._cells_by_continent

    # ── walk ─────────────────────────────────────────────────────────────────

    def _active_continent(self) -> str | None:
        """First continent (in visit order) that still has unvisited land cells."""
        cells = self._land_cells_by_continent()
        for name in self._continent_order:
            for cell in cells.get(name, []):
                if cell not in self._visited:
                    return name
        return None

    def _region_for(self, cell: str, continent: str) -> Region:
        lat, lon = h3.cell_to_latlng(cell)
        country = None
        if self._country_resolver is not None:
            try:
                country = self._country_resolver(lat, lon)
            except Exception as exc:  # noqa: BLE001 — country lookup must not halt the walk
                logger.warning("Country resolve failed for %s: %s", cell, exc)
        return Region(
            h3_index=cell,
            continent=continent,
            latitude=round(lat, 6),
            longitude=round(lon, 6),
            radius_km=self._cell_radius_km.get(cell, self._radius_km),
            country_iso2=country,
        )

    def next_regions(self, n: int = 1) -> list[Region]:
        """Return up to ``n`` unvisited regions, finishing each continent (in
        order) before the next; random within a continent. Marks them visited."""
        if n <= 0:
            return []
        cells = self._land_cells_by_continent()
        out: list[Region] = []
        with self._lock:
            for name in self._continent_order:
                if len(out) >= n:
                    break
                unvisited = [c for c in cells.get(name, []) if c not in self._visited]
                if not unvisited:
                    continue
                self._rng.shuffle(unvisited)
                take = unvisited[: n - len(out)]
                for cell in take:
                    self._visited.add(cell)
                    out.append(self._region_for(cell, name))
            if out:
                self._persist_visited()
        return out

    # ── introspection ──────────────────────────────────────────────────────────

    def progress(self) -> dict[str, Any]:
        cells = self._land_cells_by_continent()
        per_continent = {}
        for name in self._continent_order:
            total = len(cells.get(name, []))
            visited = sum(1 for c in cells.get(name, []) if c in self._visited)
            per_continent[name] = {"visited": visited, "total": total}
        total_all = sum(c["total"] for c in per_continent.values())
        visited_all = sum(c["visited"] for c in per_continent.values())
        return {
            "resolution": self._resolution,
            "radiusKm": self._radius_km,
            "activeContinent": self._active_continent(),
            "visited": visited_all,
            "total": total_all,
            "worldComplete": visited_all >= total_all and total_all > 0,
            "perContinent": per_continent,
        }


__all__ = [
    "CONTINENT_BBOXES",
    "DEFAULT_CONTINENT_ORDER",
    "Region",
    "RegionSampler",
    "classify_continent",
    "default_land_filter",
]
