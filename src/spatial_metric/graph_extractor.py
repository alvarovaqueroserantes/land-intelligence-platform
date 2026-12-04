"""Macro-region graph extraction via direct Overpass QL, local caching and 3D elevation enrichment."""
from __future__ import annotations

import json
import math
import os
from pathlib import Path
import shutil
import time
from typing import Any

_OPEN_TOPO_ENDPOINT = "https://api.opentopodata.org/v1/srtm30m"
_OPEN_TOPO_BATCH = 100   # API hard cap per request
_OPEN_TOPO_TIMEOUT = 30  # seconds per request

# Public Overpass mirrors fail unpredictably (504/403/rate-limit) and a
# given mirror's reliability is sticky over hours-to-days. Persisting
# the last-known-good endpoint means the next run skips the dead ones
# and tries the survivor first — for an operator running a daily
# pipeline this turns the cold-start failure cascade (3-4 retries × N
# endpoints) into a single fast attempt. The cache is a flat text
# file, so it's safe to delete by hand if a mirror later breaks.
_OVERPASS_LAST_SUCCESS_FILE = "overpass_last_success.txt"

import networkx as nx
import osmnx as ox
import requests

from src.config.cache_manager import StageCacheManager, fingerprint_file, safe_package_versions
from src.config.logger import get_logger
from src.config.runtime import RunContext, build_legacy_run_context
from src.config.settings import config

logger = get_logger("GraphExtractor")

ARTERIAL_HIGHWAY_PATTERN = (
    "motorway|motorway_link|trunk|trunk_link|primary|primary_link|secondary|secondary_link"
)


def build_direct_overpass_query(
    *,
    south: float,
    west: float,
    north: float,
    east: float,
    timeout_seconds: int,
    memory_bytes: int,
    highway_pattern: str = ARTERIAL_HIGHWAY_PATTERN,
) -> str:
    """Compile a native Overpass QL query using strict BBox semantics.

    The BBox path forces Overpass to use its spatial indices. This avoids the
    polygon-heavy chunking that made OSMnx unsuitable for trans-national macro
    regions on the public API.
    """

    return (
        f"[out:xml][timeout:{int(timeout_seconds)}][maxsize:{int(memory_bytes)}];\n"
        "(\n"
        f'  way["highway"~"{highway_pattern}"]({south},{west},{north},{east});\n'
        ");\n"
        "(._;>;);\n"
        "out body;\n"
    )


def build_graph_preflight_report(run_context: RunContext) -> dict[str, Any]:
    """Return a non-network preflight summary for the anchored topology backend."""

    extractor = TopologyExtractor(run_context=run_context)
    cache_inputs = extractor._cache_inputs()
    cache_entry = extractor.cache_manager.entry("raw_topology", cache_inputs)
    cache_reuse_possible = extractor.cache_manager.is_hit(cache_entry, ["raw_topology.graphml"])
    overpass_endpoints = extractor._candidate_overpass_endpoints()
    if cache_reuse_possible:
        expected_backend = "cache_reuse"
        fallback_backend = None
        reason = "A cached raw topology artifact already matches this anchor and radius."
    else:
        expected_backend = "direct_overpass_bbox"
        fallback_backend = "osmnx_bbox_fallback"
        reason = (
            "Direct Overpass will be attempted first; OSMnx bbox fallback remains available "
            f"across {len(overpass_endpoints)} configured endpoint(s)."
        )
    return {
        "status": "ready" if cache_reuse_possible else "warning",
        "cacheReusePossible": cache_reuse_possible,
        "expectedBackend": expected_backend,
        "fallbackBackend": fallback_backend,
        "reason": reason,
        "overpassEndpoints": overpass_endpoints,
        "cacheKey": cache_entry.cache_key,
    }


class TopologyExtractor:
    def __init__(self, run_context: RunContext | None = None, cache_manager: StageCacheManager | None = None):
        self.run_context = run_context or build_legacy_run_context()
        self.cache_manager = cache_manager or StageCacheManager(policy=self.run_context.cache_policy)
        self.bbox = self.run_context.resolved_bbox
        self.region_name = self.run_context.anchor_label or self.run_context.city_name
        self.raw_xml_path = self.run_context.raw_dir / "overpass_raw_dump.osm"
        self.output_path = self.run_context.raw_dir / "raw_topology.graphml"
        self.elevation_cache_path = config.Paths.CACHE_DIR / "elevation" / f"{self.run_context.city_slug}.json"
        self.cache_hit = False
        self.cache_key: str | None = None
        self.last_overpass_endpoint = config.OSMnx.DIRECT_ENDPOINT
        self.last_extraction_backend = "direct_overpass_bbox"

    def _cache_inputs(self) -> dict[str, Any]:
        return {
            "city": self.run_context.anchor_label or self.run_context.city_name,
            "bbox": self.bbox,
            "network_type": self.run_context.network_type or "drive",
            "base_crs": config.Spatial.BASE_CRS,
            "overpass_endpoint": config.OSMnx.DIRECT_ENDPOINT,
            "overpass_endpoint_candidates": config.OSMnx.DIRECT_ENDPOINT_CANDIDATES(),
            "overpass_timeout_seconds": config.OSMnx.TIMEOUT_SECONDS,
            "overpass_memory_bytes": config.OSMnx.MEMORY_BYTES,
            "highway_pattern": ARTERIAL_HIGHWAY_PATTERN,
            "elevation_mode": "local_first",
            "packages": safe_package_versions(["osmnx", "networkx", "requests"]),
        }

    @staticmethod
    def _normalize_overpass_base_url(endpoint: str) -> str:
        normalized = str(endpoint).strip().rstrip("/")
        if normalized.endswith("/interpreter"):
            return normalized[: -len("/interpreter")]
        return normalized

    @staticmethod
    def _overpass_last_success_path() -> Path:
        return config.Paths.CACHE_DIR / "overpass" / _OVERPASS_LAST_SUCCESS_FILE

    @classmethod
    def _load_last_successful_overpass_endpoint(cls) -> str | None:
        """Return the URL of the Overpass endpoint that last served a
        successful XML dump, or ``None`` when no cache exists yet.

        Defensive: any IO error returns ``None`` so a corrupt or unreadable
        cache file never prevents the pipeline from running.
        """
        path = cls._overpass_last_success_path()
        try:
            if not path.exists():
                return None
            value = path.read_text(encoding="utf-8").strip()
            return value or None
        except OSError:
            return None

    @classmethod
    def _save_last_successful_overpass_endpoint(cls, endpoint: str) -> None:
        """Persist the working endpoint URL so the next run tries it first.

        Defensive: write failures are logged at debug level and swallowed
        — the endpoint cache is a latency optimisation, not a correctness
        requirement.
        """
        path = cls._overpass_last_success_path()
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(str(endpoint).strip() + "\n", encoding="utf-8")
        except OSError as exc:
            logger.debug("Could not persist last-successful Overpass endpoint: %s", exc)

    def _candidate_overpass_endpoints(self) -> list[str]:
        configured = config.OSMnx.DIRECT_ENDPOINT_CANDIDATES()
        last_success = self._load_last_successful_overpass_endpoint()
        if not last_success:
            return configured
        ordered = [last_success]
        for value in configured:
            if value and value != last_success and value not in ordered:
                ordered.append(value)
        return ordered

    @staticmethod
    def _synthetic_dem(lat: float, lon: float) -> float:
        return max(
            0.0,
            150.0 * math.sin(lat * 15.0) * math.cos(lon * 15.0)
            + 50.0 * math.sin(lat * 50.0)
            + 20.0,
        )

    @property
    def _elevation_meta_path(self) -> Path:
        return self.elevation_cache_path.with_suffix(".meta.json")

    def _load_persisted_elevation_cache(self) -> dict[str, float]:
        if not self.elevation_cache_path.exists():
            return {}
        try:
            payload = json.loads(self.elevation_cache_path.read_text(encoding="utf-8"))
        except Exception:
            return {}
        return {str(key): float(value) for key, value in dict(payload).items()}

    def _load_elevation_cache_source(self) -> str:
        """Return the real-data source that populated the cache, or 'unknown'."""
        if not self._elevation_meta_path.exists():
            return "unknown"
        try:
            meta = json.loads(self._elevation_meta_path.read_text(encoding="utf-8"))
            return str(meta.get("source", "unknown"))
        except Exception:
            return "unknown"

    def _save_persisted_elevation_cache(self, payload: dict[str, float], source: str = "unknown") -> None:
        self.elevation_cache_path.parent.mkdir(parents=True, exist_ok=True)
        self.elevation_cache_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        self._elevation_meta_path.write_text(
            json.dumps({"source": source}, indent=2), encoding="utf-8"
        )

    def _load_local_dem_lookup(self) -> dict[str, float]:
        candidates = [
            os.environ.get("REOS_LOCAL_ELEVATION_JSON", "").strip(),
            str(config.Paths.CLIENT_INFRA / "dem_nodes.json"),
        ]
        for candidate in candidates:
            if not candidate:
                continue
            path = Path(candidate)
            if not path.exists():
                continue
            try:
                payload = json.loads(path.read_text(encoding="utf-8"))
            except Exception:
                continue
            return {str(key): float(value) for key, value in dict(payload).items()}
        return {}

    def _fetch_open_topo_data_elevation(
        self, node_coords: list[tuple[str, float, float]]
    ) -> dict[str, float]:
        """Batch-fetch real SRTM30m elevation from Open Topo Data for unmapped nodes.

        Sends at most _OPEN_TOPO_BATCH locations per request. Falls back silently
        to synthetic DEM for any node whose API call fails.
        """
        results: dict[str, float] = {}
        total = len(node_coords)
        logger.info(
            "Fetching real SRTM30m elevation from Open Topo Data for %d nodes...", total
        )
        for batch_start in range(0, total, _OPEN_TOPO_BATCH):
            batch = node_coords[batch_start : batch_start + _OPEN_TOPO_BATCH]
            locations_str = "|".join(f"{lat},{lon}" for _, lat, lon in batch)
            try:
                resp = requests.get(
                    _OPEN_TOPO_ENDPOINT,
                    params={"locations": locations_str},
                    timeout=_OPEN_TOPO_TIMEOUT,
                )
                resp.raise_for_status()
                payload = resp.json()
                api_results = payload.get("results", [])
                for i, entry in enumerate(api_results):
                    if i >= len(batch):
                        break
                    node_id = batch[i][0]
                    elevation = entry.get("elevation")
                    if elevation is not None:
                        results[node_id] = float(elevation)
            except Exception as exc:
                logger.warning(
                    "Open Topo Data batch %d-%d failed: %s — will use synthetic for these nodes.",
                    batch_start,
                    batch_start + len(batch) - 1,
                    exc,
                )
            # Respect the free-tier rate limit (1 req/s)
            if batch_start + _OPEN_TOPO_BATCH < total:
                time.sleep(1.1)

        logger.info(
            "Open Topo Data: %d/%d nodes resolved with real SRTM elevation.", len(results), total
        )
        return results

    def _inject_3d_elevation(self, graph: nx.MultiDiGraph) -> tuple[nx.MultiDiGraph, dict[str, int]]:
        logger.info("Injecting 3D elevation (SRTM-first) into the road network...")
        persisted_cache = self._load_persisted_elevation_cache()
        cache_source = self._load_elevation_cache_source()  # "open_topo_data" | "unknown"
        local_dem_lookup = self._load_local_dem_lookup()
        source_counts = {"cache": 0, "local_dem": 0, "open_topo_data": 0, "synthetic": 0}
        node_source: dict[str, str] = {}

        # First pass — classify each node without hitting the API
        # Cache hits are attributed to whatever real source originally filled the cache
        effective_cache_source = cache_source if cache_source != "unknown" else "cache"
        need_api: list[tuple[str, float, float]] = []
        for node_id, data in graph.nodes(data=True):
            safe_node = str(node_id)
            lat = float(data.get("y", 0.0) or 0.0)
            lon = float(data.get("x", 0.0) or 0.0)
            if safe_node in persisted_cache:
                node_source[safe_node] = effective_cache_source
                source_counts[effective_cache_source] = source_counts.get(effective_cache_source, 0) + 1
            elif safe_node in local_dem_lookup:
                persisted_cache[safe_node] = float(local_dem_lookup[safe_node])
                node_source[safe_node] = "local_dem"
                source_counts["local_dem"] += 1
            else:
                need_api.append((safe_node, lat, lon))

        # Second pass — fetch real SRTM30m elevation for cache-miss nodes
        any_api_fetched = False
        if need_api:
            api_elevations = self._fetch_open_topo_data_elevation(need_api)
            for safe_node, lat, lon in need_api:
                if safe_node in api_elevations:
                    persisted_cache[safe_node] = api_elevations[safe_node]
                    node_source[safe_node] = "open_topo_data"
                    source_counts["open_topo_data"] += 1
                    any_api_fetched = True
                else:
                    persisted_cache[safe_node] = float(self._synthetic_dem(lat, lon))
                    node_source[safe_node] = "synthetic"
                    source_counts["synthetic"] += 1

        # Third pass — write final values into graph nodes
        for node_id, data in graph.nodes(data=True):
            safe_node = str(node_id)
            data["elevation"] = float(persisted_cache[safe_node])
            data["elevation_source"] = node_source[safe_node]

        # Persist cache; update source meta if new real data was fetched this run
        new_source = "open_topo_data" if any_api_fetched else cache_source
        self._save_persisted_elevation_cache(persisted_cache, source=new_source)
        graph.graph["elevation_mode"] = "srtm_first"
        graph.graph["elevation_sources"] = source_counts
        graph.graph["distance_semantics"] = "metric_distance"
        return graph, source_counts

    def _materialize_cache_hit(self, cache_entry) -> nx.MultiDiGraph:
        files = {"raw_topology.graphml": self.output_path}
        cached_xml = cache_entry.artifact_path("overpass_raw_dump.osm")
        if cached_xml.exists():
            files["overpass_raw_dump.osm"] = self.raw_xml_path
        self.cache_manager.materialize_into_run(cache_entry, files=files)
        self.cache_hit = True
        return ox.load_graphml(self.output_path)

    def _fetch_overpass_xml_directly(self) -> None:
        """Download the macro-region road network as a raw OSM XML dump."""

        north, south = self.bbox["north"], self.bbox["south"]
        east, west = self.bbox["east"], self.bbox["west"]
        query = build_direct_overpass_query(
            south=south,
            west=west,
            north=north,
            east=east,
            timeout_seconds=config.OSMnx.TIMEOUT_SECONDS,
            memory_bytes=config.OSMnx.MEMORY_BYTES,
        )
        endpoint_candidates = self._candidate_overpass_endpoints()
        timeout_seconds = config.OSMnx.TIMEOUT_SECONDS
        retry_count = max(1, config.OSMnx.HTTP_RETRY_COUNT)
        backoff_seconds = max(0.0, config.OSMnx.HTTP_BACKOFF_SECONDS)

        self.raw_xml_path.parent.mkdir(parents=True, exist_ok=True)
        temp_output = self.raw_xml_path.with_suffix(".download")
        headers = {"User-Agent": config.OSMnx.HTTP_USER_AGENT}
        logger.info(
            "Sending native Overpass BBox query -> endpoints=%s | bbox=(%s,%s,%s,%s) | timeout=%ss | maxsize=%s",
            endpoint_candidates,
            south,
            west,
            north,
            east,
            timeout_seconds,
            config.OSMnx.MEMORY_BYTES,
        )

        last_error: Exception | None = None
        for endpoint_index, overpass_url in enumerate(endpoint_candidates, start=1):
            for attempt in range(1, retry_count + 1):
                try:
                    logger.info(
                        "Direct Overpass fetch endpoint %s/%s attempt %s/%s -> %s",
                        endpoint_index,
                        len(endpoint_candidates),
                        attempt,
                        retry_count,
                        overpass_url,
                    )
                    response = requests.post(
                        overpass_url,
                        data={"data": query},
                        headers=headers,
                        timeout=(60, timeout_seconds),
                        stream=True,
                    )
                    try:
                        if response.status_code != 200:
                            body_preview = response.text[:500]
                            raise requests.HTTPError(
                                f"Overpass returned {response.status_code}: {body_preview}",
                                response=response,
                            )

                        bytes_written = 0
                        with open(temp_output, "wb") as file_obj:
                            for chunk in response.iter_content(chunk_size=config.OSMnx.HTTP_CHUNK_BYTES):
                                if not chunk:
                                    continue
                                file_obj.write(chunk)
                                bytes_written += len(chunk)
                    finally:
                        response.close()

                    temp_output.replace(self.raw_xml_path)
                    self.last_overpass_endpoint = overpass_url
                    self.last_extraction_backend = "direct_overpass_bbox"
                    self._save_last_successful_overpass_endpoint(overpass_url)
                    logger.info(
                        "Direct Overpass XML persisted at %s (%.2f MB).",
                        self.raw_xml_path,
                        bytes_written / 1024 / 1024,
                    )
                    return
                except (requests.RequestException, OSError) as exc:
                    last_error = exc
                    if temp_output.exists():
                        temp_output.unlink(missing_ok=True)
                    logger.warning(
                        "Direct Overpass fetch endpoint %s/%s attempt %s/%s failed: %s",
                        endpoint_index,
                        len(endpoint_candidates),
                        attempt,
                        retry_count,
                        exc,
                    )
                    if attempt < retry_count:
                        time.sleep(backoff_seconds * attempt)

        raise ConnectionError(
            "Direct Overpass extraction failed after all retries. "
            "Inspect the logged endpoint/status payload and consider refreshing the cache."
        ) from last_error

    def _fetch_graph_via_osmnx_bbox_fallback(self) -> nx.MultiDiGraph:
        """Fallback extraction for anchored runs when direct XML extraction fails."""

        north, south = self.bbox["north"], self.bbox["south"]
        east, west = self.bbox["east"], self.bbox["west"]
        previous_overpass_url = getattr(ox.settings, "overpass_url", None)
        previous_timeout = getattr(ox.settings, "requests_timeout", None)
        previous_log_console = getattr(ox.settings, "log_console", False)
        previous_use_cache = getattr(ox.settings, "use_cache", True)

        last_error: Exception | None = None
        try:
            for endpoint in self._candidate_overpass_endpoints():
                try:
                    logger.warning(
                        "Falling back to OSMnx bbox extraction for anchored run via endpoint=%s",
                        endpoint,
                    )
                    if hasattr(ox.settings, "overpass_url"):
                        ox.settings.overpass_url = self._normalize_overpass_base_url(endpoint)
                    if hasattr(ox.settings, "requests_timeout"):
                        ox.settings.requests_timeout = min(int(config.OSMnx.TIMEOUT_SECONDS), 240)
                    if hasattr(ox.settings, "log_console"):
                        ox.settings.log_console = False
                    if hasattr(ox.settings, "use_cache"):
                        ox.settings.use_cache = config.OSMnx.USE_CACHE

                    graph = ox.graph_from_bbox(
                        bbox=(north, south, east, west),
                        network_type=self.run_context.network_type or "drive",
                        simplify=True,
                        retain_all=True,
                        truncate_by_edge=True,
                    )
                    self.last_overpass_endpoint = endpoint
                    self.last_extraction_backend = "osmnx_bbox_fallback"
                    self._save_last_successful_overpass_endpoint(endpoint)
                    return graph
                except Exception as exc:
                    last_error = exc
                    logger.warning("OSMnx bbox fallback failed via %s: %s", endpoint, exc)
        finally:
            if hasattr(ox.settings, "overpass_url"):
                ox.settings.overpass_url = previous_overpass_url
            if hasattr(ox.settings, "requests_timeout"):
                ox.settings.requests_timeout = previous_timeout
            if hasattr(ox.settings, "log_console"):
                ox.settings.log_console = previous_log_console
            if hasattr(ox.settings, "use_cache"):
                ox.settings.use_cache = previous_use_cache
        raise ConnectionError("Anchored OSMnx bbox fallback failed for all Overpass endpoints.") from last_error

    def _load_graph_from_local_xml(self) -> nx.MultiDiGraph:
        """Construct the NetworkX graph from the persisted XML dump."""

        previous_log_console = getattr(ox.settings, "log_console", False)
        try:
            if hasattr(ox.settings, "log_console"):
                ox.settings.log_console = False
            graph = ox.graph_from_xml(
                self.raw_xml_path,
                bidirectional=False,
                simplify=True,
                retain_all=True,
            )
        finally:
            if hasattr(ox.settings, "log_console"):
                ox.settings.log_console = previous_log_console
        return graph

    def _annotate_graph(self, graph: nx.MultiDiGraph) -> nx.MultiDiGraph:
        graph.graph["region_name"] = self.region_name
        graph.graph["target_city"] = self.run_context.anchor_label or self.run_context.city_name
        graph.graph["city_slug"] = self.run_context.city_slug
        graph.graph["run_id"] = self.run_context.run_id
        graph.graph["run_ref"] = self.run_context.run_ref
        graph.graph["storage_mode"] = self.run_context.storage_mode
        graph.graph["base_crs"] = self.run_context.base_crs
        graph.graph["extraction_backend"] = self.last_extraction_backend
        graph.graph["overpass_endpoint"] = self.last_overpass_endpoint
        # Roadmap 1.1 (Step 10) — attach H3 cell IDs at the configured
        # resolutions (default 6, 7, 9). Pure additive: nodes gain
        # `h3_r<N>` attributes and the graph picks up an
        # `h3_resolutions` block describing the attach pass. When h3
        # isn't importable the pass records `h3_available=False` and
        # leaves the graph untouched — the legacy flow is preserved.
        try:
            from src.spatial_metric.h3_indexer import attach_h3_indices

            attach_result = attach_h3_indices(graph)
            logger.info(
                "H3 attach: %d/%d nodes indexed at resolutions=%s (h3_available=%s)",
                attach_result.nodes_indexed, attach_result.nodes_seen,
                list(attach_result.resolutions), attach_result.h3_available,
            )
        except Exception as exc:  # noqa: BLE001 — additive layer must never break extraction
            logger.warning("H3 attach pass failed (non-fatal): %s", exc)
        return graph

    def _persist_cache_artifacts(
        self,
        cache_entry,
        cache_inputs: dict[str, Any],
        graph: nx.MultiDiGraph,
    ) -> None:
        cache_entry.directory.mkdir(parents=True, exist_ok=True)
        cache_graph_path = cache_entry.artifact_path("raw_topology.graphml")
        ox.save_graphml(graph, filepath=cache_graph_path)
        artifacts: dict[str, Path] = {"raw_topology.graphml": cache_graph_path}
        if self.raw_xml_path.exists():
            cache_xml_path = cache_entry.artifact_path("overpass_raw_dump.osm")
            shutil.copy2(self.raw_xml_path, cache_xml_path)
            artifacts["overpass_raw_dump.osm"] = cache_xml_path
        self.cache_manager.write_manifest(
            cache_entry,
            cache_inputs=cache_inputs,
            artifacts=artifacts,
            extra={
                "graph_fingerprint": fingerprint_file(cache_graph_path),
                "xml_fingerprint": fingerprint_file(artifacts["overpass_raw_dump.osm"])
                if "overpass_raw_dump.osm" in artifacts
                else None,
                "extraction_backend": "direct_overpass_bbox",
            },
        )

    def execute(self) -> nx.MultiDiGraph:
        """Execute direct Overpass extraction plus LSCC cleaning."""

        north, south = self.bbox["north"], self.bbox["south"]
        east, west = self.bbox["east"], self.bbox["west"]
        self.run_context.create_dirs()
        cache_inputs = self._cache_inputs()
        cache_entry = self.cache_manager.entry("raw_topology", cache_inputs)
        self.cache_key = cache_entry.cache_key

        if self.run_context.anchor_site:
            logger.info("Initiating direct spatial extraction for Anchored Site: %s", self.region_name)
        else:
            logger.info("Initiating direct spatial extraction for Macro-Region: %s", self.region_name)
        logger.info("Bounding Box bounds -> N: %s, S: %s, E: %s, W: %s", north, south, east, west)

        try:
            # Roadmap 1.2 (Step 12) — TTL-based freshness check over the
            # raw OSM XML dump. The hash-keyed cache_manager still owns
            # the "is this the right tile for this bbox" decision; this
            # additional gate forces a refresh when the existing tile is
            # older than `REOS_ROAD_NETWORK_REFRESH_DAYS` (default 7).
            from src.spatial_metric.osrm_adapter import (
                RoadNetworkTileCache,
                TileFreshness,
            )

            tile_cache = RoadNetworkTileCache(tile_path=self.raw_xml_path)
            freshness = tile_cache.check()
            if freshness.status == TileFreshness.STALE:
                logger.info(
                    "Road-tile freshness: STALE — %s (%s)",
                    freshness.reason, freshness.path,
                )

            if self.cache_manager.is_hit(cache_entry, ["raw_topology.graphml"]) and freshness.status != TileFreshness.STALE:
                logger.info("Raw topology cache hit. Reusing cached direct-extraction artifact.")
                return self._materialize_cache_hit(cache_entry)

            G_raw: nx.MultiDiGraph
            if (
                self.raw_xml_path.exists()
                and not self.cache_manager.should_refresh()
                and freshness.status != TileFreshness.STALE
            ):
                logger.info(
                    "Using persisted local XML dump: %s (age %.2fd, ttl %dd)",
                    self.raw_xml_path,
                    freshness.age_days or 0.0,
                    freshness.ttl_days,
                )
                logger.info("Constructing NetworkX graph from local XML dump...")
                G_raw = self._load_graph_from_local_xml()
            else:
                try:
                    self._fetch_overpass_xml_directly()
                    # Tag the new tile with a refresh timestamp so the
                    # next run's freshness check has a reliable signal
                    # (mtime can be unreliable across filesystem
                    # operations).
                    tile_cache.mark_refreshed()
                    logger.info("Constructing NetworkX graph from local XML dump...")
                    G_raw = self._load_graph_from_local_xml()
                except ConnectionError as exc:
                    if self.run_context.anchor_site is None:
                        raise
                    logger.warning(
                        "Direct Overpass extraction failed for anchored run. Switching to OSMnx bbox fallback. Error: %s",
                        exc,
                    )
                    G_raw = self._fetch_graph_via_osmnx_bbox_fallback()
            logger.info("Raw graph constructed: %s nodes, %s edges.", len(G_raw.nodes), len(G_raw.edges))

            logger.info("Computing Largest Strongly Connected Component (LSCC) across borders...")
            scc = max(nx.strongly_connected_components(G_raw), key=len)
            G_clean = self._annotate_graph(G_raw.subgraph(scc).copy())
            G_clean, elevation_source_counts = self._inject_3d_elevation(G_clean)
            logger.info(
                "Topology cleaned. Preserved %s operationally viable nodes in the macro-region. Elevation sources=%s",
                len(G_clean.nodes),
                elevation_source_counts,
            )

            logger.info("Serializing clean primal graph to %s...", self.output_path)
            self.output_path.parent.mkdir(parents=True, exist_ok=True)
            ox.save_graphml(G_clean, filepath=self.output_path)
            self._persist_cache_artifacts(cache_entry, cache_inputs, G_clean)
            logger.info("Sub-Phase 1.1A (Direct Overpass Extraction) completed successfully.")
            return G_clean
        except Exception as exc:
            logger.error("Critical failure during topological extraction: %s", str(exc))
            raise
