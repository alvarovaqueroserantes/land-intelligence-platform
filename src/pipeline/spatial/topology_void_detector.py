"""TopologyVoidAgent — Step 2 of the LandIntel 5-step Discovery DAG.

Topological Void Detection (the doc's "Mathematical Magic"). For each predictive
catalyst anchor, the agent maps urban density around the point via the Google
Places API, then **reuses the repository's TDA engine** to find *holes*: it does
not search for businesses, it searches for cocycles — zones where nothing has
been built (topological voids) yet which are surrounded by high-value
infrastructure.

Engine reuse (no re-implementation of persistent homology):
    src.topology.persistence_analyzer.TopologicalPersistenceAnalyzer
        .enforce_metric_space         — Floyd-Warshall triangle-inequality repair
        .calculate_dynamic_threshold  — RAM-safe Ripser threshold
        .filter_and_rank_cocycles     — H1 cocycle ranking by persistence SNR
    ripser(distance_matrix=True, maxdim=1, do_cocycles=True)

Output (on the orchestrator state): ``topological_void_polygons`` — a list of
``VoidPolygon``-shaped dicts ranked by SNR. A void carries the H3 cells of its
boundary points (the MarketSweep void-intersection key), a best-effort centroid,
and the catalyst anchor(s) that generated it.

Graceful degradation: no Google key → no point cloud → empty result. ripser or
numpy missing → density-percentile fallback. Never raises.
"""
from __future__ import annotations

import asyncio
import math
import uuid
from typing import Any

try:
    import numpy as np
except Exception:  # pragma: no cover - defensive
    np = None  # type: ignore[assignment]

try:
    import h3
except Exception:  # pragma: no cover - defensive
    h3 = None  # type: ignore[assignment]

try:
    from ripser import ripser
except Exception:  # pragma: no cover - defensive
    ripser = None  # type: ignore[assignment]

import httpx

from src.agentic_layer.agents._land_stage_base import CallBudgetExceeded, LandStageAgent
from src.config.logger import get_logger

logger = get_logger("TopologyVoidAgent")

_EARTH_KM_PER_DEG = 111.32


class TopologyVoidAgent(LandStageAgent):
    """Topological void-polygon detector via the repository's TDA engine (Stage 2).

    Deterministic math (no LLM). Token isolation: its own rate-limiter + a small
    per-run Google Places budget."""

    _agent_name = "topology_void"

    _RINGS_M = [1000, 3000, 5000, 10000]
    _MAX_ANCHORS = 10  # cost control
    _MIN_POINTS = 8  # below this, persistent homology is meaningless

    def __init__(self) -> None:
        super().__init__(
            rpm=60,
            daily_budget_usd=float(self._env("REOS_TOPOLOGY_DAILY_BUDGET_USD", "5.0") or "5.0"),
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
                timeout=httpx.Timeout(30.0),
                headers={"User-Agent": "REOS-LandIntel/3.0 TopologyVoid"},
            )
        return self._http_client

    # ── Public API ──────────────────────────────────────────────────────────

    async def execute(self, state: dict[str, Any]) -> dict[str, Any]:
        anchors = state.get("predictive_anchors", []) or []
        voids: list[dict[str, Any]] = []
        tool_calls = 0
        errors: list[str] = []

        if not anchors:
            return {
                "topological_void_polygons": [],
                "agent_reports": self._report(
                    status="ok",
                    summary="No catalyst anchors provided; skipped void detection.",
                    data={"void_polygons_found": 0},
                ),
            }

        capped = anchors[: self._MAX_ANCHORS]
        points: list[list[float]] = []
        try:
            points, point_h3, point_anchor = await self._build_density_point_cloud(capped)
            tool_calls += len(capped) * len(self._RINGS_M)

            if len(points) >= self._MIN_POINTS and np is not None:
                if ripser is not None:
                    voids = self._detect_voids_via_tda(points, point_h3, point_anchor)
                if not voids:
                    voids = self._density_fallback(points, point_h3, capped)
            elif points:
                voids = self._density_fallback(points, point_h3, capped)
        except Exception as exc:  # noqa: BLE001 — never abort the DAG
            logger.error("TopologyVoidAgent failed: %s", exc)
            errors.append(str(exc))

        status = "ok" if not errors else "degraded"
        return {
            "topological_void_polygons": voids,
            "agent_reports": self._report(
                status=status,
                summary=f"Detected {len(voids)} topological void polygons from {len(anchors)} anchors.",
                findings=[v.get("void_polygon_id", "?") for v in voids[:5]],
                tool_calls=tool_calls,
                data={
                    "void_polygons_found": len(voids),
                    "points_analyzed": len(points),
                    "tda_engine": "src.topology" if ripser is not None else "density_fallback",
                    "errors": errors,
                },
            ),
        }

    # ── Google Places density querying ───────────────────────────────────────

    async def _query_places_density(
        self, lat: float, lon: float, radius_m: int
    ) -> list[dict[str, Any]]:
        if not self._google_api_key or self._budget_exhausted():
            return []
        client = await self._get_client()
        await self._rate_limiter.acquire()
        all_places: list[dict[str, Any]] = []
        page_token: str | None = None
        pages = 0
        try:
            while pages < 2:  # up to 40 results per ring (cost control)
                params: dict[str, Any] = {
                    "location": f"{lat},{lon}",
                    "radius": radius_m,
                    "key": self._google_api_key,
                }
                if page_token:
                    params["pagetoken"] = page_token
                resp = await self.call_with_budget(
                    lambda p=dict(params): client.get(
                        "https://maps.googleapis.com/maps/api/place/nearbysearch/json",
                        params=p,
                    ),
                    provider="google",
                )
                if resp.status_code != 200:
                    break
                data = resp.json()
                if data.get("status") not in ("OK", "ZERO_RESULTS"):
                    break
                for place in data.get("results", []):
                    geo = place.get("geometry", {}).get("location", {})
                    all_places.append({"lat": geo.get("lat", 0.0), "lon": geo.get("lng", 0.0)})
                page_token = data.get("next_page_token")
                if not page_token:
                    break
                await asyncio.sleep(2.1)  # Google requires a delay before next_page_token
                pages += 1
            self._charge(0.001 * (pages + 1))
        except (httpx.HTTPError, CallBudgetExceeded) as exc:
            logger.warning("Google Places API error: %s", exc)
        return all_places

    async def _build_density_point_cloud(
        self, anchors: list[dict[str, Any]]
    ) -> tuple[list[list[float]], list[str], list[str]]:
        """Return (points[[lat,lon]], h3_per_point, anchor_id_per_point)."""
        points: list[list[float]] = []
        point_h3: list[str] = []
        point_anchor: list[str] = []
        for anchor in anchors:
            lat = anchor.get("latitude")
            lon = anchor.get("longitude")
            if lat is None or lon is None:
                continue
            anchor_id = str(anchor.get("anchor_id") or anchor.get("project_name") or "")
            for radius in self._RINGS_M:
                for place in await self._query_places_density(float(lat), float(lon), radius):
                    points.append([float(place["lat"]), float(place["lon"])])
                    point_anchor.append(anchor_id)
                    point_h3.append(self._h3_of(place["lat"], place["lon"]))
        logger.info("TopologyVoid: %d POI points from %d anchors.", len(points), len(anchors))
        return points, point_h3, point_anchor

    # ── TDA via the repository engine ─────────────────────────────────────────

    def _detect_voids_via_tda(
        self,
        points: list[list[float]],
        point_h3: list[str],
        point_anchor: list[str],
    ) -> list[dict[str, Any]]:
        from src.topology.persistence_analyzer import TopologicalPersistenceAnalyzer

        pts = np.array(points, dtype=np.float64)
        lat_ref = float(np.mean(pts[:, 0]))
        # Equirectangular projection to local km so Euclidean distance ≈ ground metric.
        xs = (pts[:, 1] - float(np.mean(pts[:, 1]))) * _EARTH_KM_PER_DEG * math.cos(math.radians(lat_ref))
        ys = (pts[:, 0] - lat_ref) * _EARTH_KM_PER_DEG
        local = np.column_stack([xs, ys]).astype(np.float64)

        # Pairwise Euclidean distance matrix (km).
        diff = local[:, None, :] - local[None, :, :]
        dist = np.sqrt(np.einsum("ijk,ijk->ij", diff, diff)).astype(np.float64)

        analyzer = TopologicalPersistenceAnalyzer(noise_threshold_percentile=90.0)
        strict = analyzer.enforce_metric_space(dist)
        thresh = analyzer.calculate_dynamic_threshold(strict)

        result = ripser(strict, distance_matrix=True, maxdim=1, thresh=thresh, do_cocycles=True)
        diagrams = result.get("dgms", [])
        cocycles = result.get("cocycles", [])
        if len(diagrams) <= 1 or len(cocycles) <= 1:
            return []

        ranked = analyzer.filter_and_rank_cocycles(diagrams[1], cocycles[1])
        voids: list[dict[str, Any]] = []
        for void in ranked:
            boundary = [int(i) for i in void.get("boundary_nodes", []) if 0 <= int(i) < len(points)]
            if not boundary:
                continue
            b_lats = [points[i][0] for i in boundary]
            b_lons = [points[i][1] for i in boundary]
            cells = sorted({point_h3[i] for i in boundary if point_h3[i]})
            anchor_ids = sorted({point_anchor[i] for i in boundary if point_anchor[i]})
            void_id = str(
                uuid.uuid5(
                    uuid.NAMESPACE_URL,
                    f"void::{void.get('warped_birth_m', 0):.3f}::{void.get('warped_death_m', 0):.3f}",
                )
            )
            voids.append(
                {
                    "void_polygon_id": void_id,
                    "rank": int(void.get("rank", 0)),
                    "centroid_lat": float(sum(b_lats) / len(b_lats)),
                    "centroid_lon": float(sum(b_lons) / len(b_lons)),
                    "radius_m": float(void.get("warped_death_m", 0.0)) * 1000.0 / 2.0,
                    "persistence_snr": float(void.get("persistence_snr", 0.0)),
                    "warped_birth_m": float(void.get("warped_birth_m", 0.0)),
                    "warped_death_m": float(void.get("warped_death_m", 0.0)),
                    "h3_cells": cells[:32],
                    "catalyst_anchor_ids": anchor_ids[:8],
                    "method": "persistent_homology",
                }
            )
        logger.info("TopologyVoid: %d ranked voids via src.topology engine.", len(voids))
        return voids

    # ── Density-percentile fallback (no ripser / too few points) ──────────────

    def _density_fallback(
        self, points: list[list[float]], point_h3: list[str], anchors: list[dict[str, Any]]
    ) -> list[dict[str, Any]]:
        cells = [c for c in point_h3 if c]
        if not cells:
            return []
        counts: dict[str, int] = {}
        coords: dict[str, list[list[float]]] = {}
        for i, cell in enumerate(point_h3):
            if not cell:
                continue
            counts[cell] = counts.get(cell, 0) + 1
            coords.setdefault(cell, []).append(points[i])
        if not counts:
            return []
        values = sorted(counts.values())
        # low-density quartile = candidate voids (a hole in the density field)
        cutoff = values[max(0, len(values) // 4)]
        low = [c for c, n in counts.items() if n <= cutoff]
        if not low:
            return []
        anchor_ids = [str(a.get("anchor_id") or a.get("project_name") or "") for a in anchors]
        flat = [pt for c in low for pt in coords[c]]
        clat = sum(p[0] for p in flat) / len(flat)
        clon = sum(p[1] for p in flat) / len(flat)
        void_id = str(uuid.uuid5(uuid.NAMESPACE_URL, f"void::density::{','.join(sorted(low))}"))
        return [
            {
                "void_polygon_id": void_id,
                "rank": 1,
                "centroid_lat": float(clat),
                "centroid_lon": float(clon),
                "radius_m": None,
                "persistence_snr": 0.0,
                "h3_cells": sorted(low)[:32],
                "catalyst_anchor_ids": [a for a in anchor_ids if a][:8],
                "method": "density_fallback",
            }
        ]

    # ── helpers ───────────────────────────────────────────────────────────────

    @staticmethod
    def _h3_of(lat: float, lon: float, res: int = 9) -> str:
        if h3 is None:
            return ""
        try:
            return h3.latlng_to_cell(float(lat), float(lon), res)
        except Exception:
            try:
                return h3.geo_to_h3(float(lat), float(lon), res)
            except Exception:
                return ""


__all__ = ["TopologyVoidAgent"]
