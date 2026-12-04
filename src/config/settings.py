"""
Global configuration, runtime context and scenario storage contracts.
Author: Lead AI Solutions Architect (Platform LandIntel)
Description:
Global coordinate-anchored runtime configuration. Introduces geopolitical
friction, spatial composition targets, and dynamic Bounding Boxes to transition
from fixed regional analysis to trans-national logistical infrastructure design.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime
from math import cos, floor, radians
from pathlib import Path
import os
import re
import unicodedata
import json
from typing import Any, Literal, Optional, Dict

StorageMode = Literal["versioned", "overwrite"]

def utc_now_iso() -> str:
    """Return an ISO-8601 UTC timestamp with second precision."""
    return datetime.now(UTC).replace(microsecond=0).isoformat().replace("+00:00", "Z")

def resolve_metric_crs(lon: float, lat: float) -> str:
    """Return the deterministic UTM EPSG code for the given WGS84 point."""
    zone = int(floor((lon + 180.0) / 6.0) + 1)
    zone = max(1, min(zone, 60))
    epsg_prefix = 326 if lat >= 0 else 327
    return f"EPSG:{epsg_prefix}{zone:02d}"


def bbox_center(bbox: Dict[str, float]) -> tuple[float, float]:
    """Return the WGS84 center point for a bbox."""
    center_lon = (float(bbox["east"]) + float(bbox["west"])) / 2.0
    center_lat = (float(bbox["north"]) + float(bbox["south"])) / 2.0
    return center_lat, center_lon


def resolve_metric_crs_for_bbox(bbox: Dict[str, float]) -> str:
    """Return the deterministic UTM EPSG code for a WGS84 bbox."""
    center_lat, center_lon = bbox_center(bbox)
    return resolve_metric_crs(center_lon, center_lat)


def build_anchor_bbox(
    anchor_site: tuple[float, float],
    *,
    radius_km: float,
) -> Dict[str, float]:
    """Build an approximate square WGS84 bbox around an anchor site."""
    lat, lon = float(anchor_site[0]), float(anchor_site[1])
    radius_m = float(radius_km) * 1000.0
    meters_per_degree_lat = 111_320.0
    cos_lat = max(0.01, abs(cos(radians(lat))))
    meters_per_degree_lon = meters_per_degree_lat * cos_lat
    lat_delta = radius_m / meters_per_degree_lat
    lon_delta = radius_m / meters_per_degree_lon
    return {
        "north": lat + lat_delta,
        "south": lat - lat_delta,
        "east": lon + lon_delta,
        "west": lon - lon_delta,
    }


def resolve_target_bbox(
    anchor_site: tuple[float, float] | None = None,
    *,
    default_bbox: Dict[str, float],
    anchor_radius_km: float,
) -> Dict[str, float]:
    """Resolve the effective bbox for a run."""
    if anchor_site is None:
        return {key: float(value) for key, value in default_bbox.items()}
    return build_anchor_bbox(anchor_site, radius_km=anchor_radius_km)


def _env_target_bbox() -> Dict[str, float]:
    raw = os.getenv("REOS_TARGET_BBOX_JSON", os.getenv("TARGET_BBOX_JSON", "")).strip()
    if raw:
        try:
            parsed = json.loads(raw)
            return {key: float(parsed[key]) for key in ("north", "south", "east", "west")}
        except Exception as exc:
            raise ValueError("REOS_TARGET_BBOX_JSON must contain numeric north/south/east/west fields.") from exc

    default_anchor = (
        float(os.getenv("REOS_DEFAULT_ANCHOR_LAT", "0.0")),
        float(os.getenv("REOS_DEFAULT_ANCHOR_LON", "0.0")),
    )
    return build_anchor_bbox(default_anchor, radius_km=float(os.getenv("REOS_DEFAULT_TARGET_RADIUS_KM", "50.0")))


def slugify_city_name(city_name: str) -> str:
    """Normalize a region label into a stable filesystem-safe slug."""
    normalized = unicodedata.normalize("NFKD", city_name).encode("ascii", "ignore").decode("ascii")
    normalized = normalized.lower().strip()
    normalized = re.sub(r"[^a-z0-9]+", "_", normalized)
    normalized = re.sub(r"_+", "_", normalized).strip("_")
    return normalized or "scenario"

class Config:
    PROJECT_NAME: str = "Platform LandIntel OS"
    LOG_LEVEL: str = "INFO"
    VERIFY_SSL: bool = os.getenv("REOS_VERIFY_SSL", "1").strip() not in {"0", "false", "False"}
    ENABLE_RAG: bool = os.getenv("REOS_ENABLE_RAG", "1").strip() not in {"0", "false", "False"}
    LANGCHAIN_TRACING: bool = os.getenv("LANGCHAIN_TRACING_V2", "false").strip().lower() == "true"

    class Paths:
        BASE_DIR: Path = Path(__file__).resolve().parent.parent.parent
        CONFIG_DIR: Path = BASE_DIR / "config"
        CACHE_DIR: Path = BASE_DIR / "cache"
        OPS_DIR: Path = BASE_DIR / "ops"
        
        # --- CLIENT INPUT DATA LAKE ---
        DATA_CLIENT_INPUTS: Path = BASE_DIR / "data" / "00_client_inputs"
        # Land asset-input data lake. Holds runtime-generated regional
        # dossiers; segment name is land-neutral.
        CLIENT_ASSET_INPUTS: Path = DATA_CLIENT_INPUTS / "assets"
        CLIENT_INFRA: Path = DATA_CLIENT_INPUTS / "infrastructure_catalysts"
        CLIENT_VALUATION: Path = DATA_CLIENT_INPUTS / "land_valuation"
        CLIENT_SPATIAL_METHODS: Path = DATA_CLIENT_INPUTS / "spatial_methods"
        
        # --- Standard Pipeline Data Tensors ---
        DATA_RAW: Path = BASE_DIR / "data" / "01_raw"
        DATA_INTERIM: Path = BASE_DIR / "data" / "02_interim"
        DATA_PROCESSED: Path = BASE_DIR / "data" / "03_processed"
        SCENARIOS_DIR: Path = BASE_DIR / "data" / "scenarios"
        LOGS_DIR: Path = BASE_DIR / "logs"

    class Spatial:
        REGION_NAME: str = os.getenv("REOS_REGION_NAME", "Global Coordinate Anchor").strip() or "Global Coordinate Anchor"

        # Non-anchored compatibility bbox. Anchored runs derive their bbox from
        # the operator coordinate and radius via build_anchor_bbox().
        TARGET_BBOX: Dict[str, float] = _env_target_bbox()
        ANCHORED_TARGET_RADIUS_KM: float = 50.0
        
        BASE_CRS: str = "EPSG:4326"
        
        @property
        def METRIC_CRS(self) -> str:
            """Dynamically calculates the exact UTM Zone for the center of the Bounding Box."""
            return resolve_metric_crs_for_bbox(self.TARGET_BBOX)

    class Topology:
        # Roadmap 1.3 (Step 11) — elevation-aware route cost coefficients.
        # The metric graph's `energy_weight` (the actual MSSP edge weight)
        # is `length_3d * energy_multiplier(grade)`. The multiplier:
        #   • uphill   (grade > 0): 1 + ALPHA_UP   * |grade|
        #   • downhill (grade ≤ 0): 1 + ALPHA_DOWN * |grade|
        # then clamped to [ENERGY_MULTIPLIER_MIN, ENERGY_MULTIPLIER_MAX].
        #
        # Defaults reproduce the pre-Step-11 hard-coded behaviour exactly
        # (15.0 / 2.0 / [0.25, 5.0]) so existing runs and tests remain
        # bit-identical when these env vars are unset.
        ELEVATION_PENALTY_ALPHA_UP: float = float(
            os.getenv("REOS_ELEVATION_PENALTY_ALPHA_UP", "15.0") or "15.0"
        )
        ELEVATION_PENALTY_ALPHA_DOWN: float = float(
            os.getenv("REOS_ELEVATION_PENALTY_ALPHA_DOWN", "2.0") or "2.0"
        )
        ENERGY_MULTIPLIER_MIN: float = float(
            os.getenv("REOS_ENERGY_MULTIPLIER_MIN", "0.25") or "0.25"
        )
        ENERGY_MULTIPLIER_MAX: float = float(
            os.getenv("REOS_ENERGY_MULTIPLIER_MAX", "5.0") or "5.0"
        )

    class Hyperparameters:
        # TD-004 — Geopolitical Friction. Originally hardcoded for the SG/MY
        # border. Now env-driven so non-Region A deployments don't get a
        # surprise penalty applied to their shortest paths.
        #
        # `REOS_BORDER_LATITUDE`     — degrees; unset means friction is OFF.
        # `REOS_BORDER_FRICTION_MULTIPLIER` — multiplier applied to edge
        #                              length when the edge crosses
        #                              `BORDER_LATITUDE` (only used when
        #                              the latitude is set).
        BORDER_LATITUDE: float | None = (
            float(os.environ["REOS_BORDER_LATITUDE"])
            if os.getenv("REOS_BORDER_LATITUDE", "").strip()
            else None
        )
        BORDER_FRICTION_MULTIPLIER: float = float(
            os.getenv("REOS_BORDER_FRICTION_MULTIPLIER", "5.0") or "5.0"
        )
        
        # Target composition ratio used to shape the optimal asset-mix objective.
        TARGET_C_N_RATIO: float = 25.0
        
        # Gravity TDA: Weight multiplier to pull logistical voids towards Gas Grids/Ports
        PORT_GRAVITY_WEIGHT: float = 10.0

    class Acceleration:
        MODE: str = os.getenv("REOS_ACCELERATION_MODE", "auto").strip().lower()
        ENABLE_AMP: bool = os.getenv("REOS_ENABLE_AMP", "1").strip() not in {"0", "false", "False"}
        ENABLE_TORCH_COMPILE: bool = (
            os.getenv("REOS_ENABLE_TORCH_COMPILE", "1").strip() not in {"0", "false", "False"}
        )
        ALLOW_TF32: bool = os.getenv("REOS_ALLOW_TF32", "1").strip() not in {"0", "false", "False"}
        GPU_MEMORY_RESERVE_RATIO: float = float(os.getenv("REOS_GPU_MEMORY_RESERVE_RATIO", "0.18"))
        GPU_MEMORY_RESERVE_MB: int = int(os.getenv("REOS_GPU_MEMORY_RESERVE_MB", "768"))
        GPU_CHUNK_TARGET_MB: int = int(os.getenv("REOS_GPU_CHUNK_TARGET_MB", "256"))

    class Runtime:
        CACHE_POLICY: str = os.getenv("REOS_CACHE_POLICY", "reuse").strip().lower()
        TOPOLOGY_MODE: str = os.getenv("REOS_TOPOLOGY_MODE", "landmark_witness").strip().lower()
        DISTANCE_BACKEND: str = os.getenv("REOS_DISTANCE_BACKEND", "mssp_sparse").strip().lower()
        THREAD_PROFILE: str = os.getenv("REOS_THREAD_PROFILE", "auto").strip().lower()
        PREFLIGHT_POLICY: str = os.getenv("REOS_PREFLIGHT_POLICY", "warn").strip().lower()
        APSP_BLOCK_TARGET_MB: int = int(os.getenv("REOS_APSP_BLOCK_TARGET_MB", "256"))
        APSP_MEMORY_RESERVE_GB: float = float(os.getenv("REOS_APSP_MEMORY_RESERVE_GB", "4.0"))
        MIN_PAGEFILE_GB: float = float(os.getenv("REOS_MIN_PAGEFILE_GB", "32.0"))
        MIN_FREE_RAM_GB: float = float(os.getenv("REOS_MIN_FREE_RAM_GB", "8.0"))
        MIN_FREE_VRAM_GB: float = float(os.getenv("REOS_MIN_FREE_VRAM_GB", "2.0"))
        MIN_SCRATCH_FREE_GB: float = float(os.getenv("REOS_MIN_SCRATCH_FREE_GB", "20.0"))
        LANDMARK_FRACTION: float = float(os.getenv("REOS_LANDMARK_FRACTION", "0.08"))
        LANDMARK_MIN: int = int(os.getenv("REOS_LANDMARK_MIN", "128"))
        LANDMARK_MAX: int = int(os.getenv("REOS_LANDMARK_MAX", "1024"))
        TOPOLOGY_LEGACY_MAX_NODES: int = int(os.getenv("REOS_TOPOLOGY_LEGACY_MAX_NODES", "512"))
        SNAPSHOT_MODE: str = os.getenv("REOS_SNAPSHOT_MODE", "finalize").strip().lower()
        ENABLE_MONTE_CARLO: bool = os.getenv("REOS_ENABLE_MONTE_CARLO", "0").strip() not in {"0", "false", "False"}
        MONTE_CARLO_SIMULATIONS: int = int(os.getenv("REOS_MONTE_CARLO_SIMULATIONS", "500"))
        ALNS_RAR_SAMPLES: int = int(
            os.getenv(
                "REOS_ALNS_RAR_SAMPLES",
                os.getenv("REOS_MONTE_CARLO_SIMULATIONS", "1000"),
            )
        )
        ALNS_RAR_ALPHA: float = float(os.getenv("REOS_ALNS_RAR_ALPHA", "1.2"))

    class OSMnx:
        TIMEOUT_SECONDS: int = int(os.getenv("REOS_OSMNX_TIMEOUT_SECONDS", "1800"))
        MEMORY_BYTES: int = int(os.getenv("REOS_OSMNX_MEMORY_BYTES", "2000000000"))
        MAX_QUERY_AREA_SQ_M: int = int(os.getenv("REOS_OSMNX_MAX_QUERY_AREA_SQ_M", str(50 * 1000 * 50 * 1000)))
        LOG_CONSOLE: bool = os.getenv("REOS_OSMNX_LOG_CONSOLE", "1").strip() not in {"0", "false", "False"}
        USE_CACHE: bool = os.getenv("REOS_OSMNX_USE_CACHE", "1").strip() not in {"0", "false", "False"}
        RATE_LIMIT: bool = os.getenv("REOS_OSMNX_RATE_LIMIT", "1").strip() not in {"0", "false", "False"}
        DIRECT_ENDPOINT: str = os.getenv(
            "REOS_OVERPASS_DIRECT_ENDPOINT",
            "https://lz4.overpass-api.de/api/interpreter",
        ).strip()
        HTTP_RETRY_COUNT: int = int(os.getenv("REOS_OVERPASS_HTTP_RETRY_COUNT", "3"))
        HTTP_BACKOFF_SECONDS: float = float(os.getenv("REOS_OVERPASS_HTTP_BACKOFF_SECONDS", "5.0"))
        HTTP_CHUNK_BYTES: int = int(os.getenv("REOS_OVERPASS_HTTP_CHUNK_BYTES", str(4 * 1024 * 1024)))
        HTTP_USER_AGENT: str = os.getenv(
            "REOS_OVERPASS_HTTP_USER_AGENT",
            "Platform-Spatial-Intelligence-OS/1.0",
        ).strip()

        @staticmethod
        def DIRECT_ENDPOINT_CANDIDATES() -> list[str]:
            raw_candidates = os.getenv("REOS_OVERPASS_FALLBACK_ENDPOINTS", "").strip()
            env_candidates = [value.strip() for value in raw_candidates.split(",") if value.strip()]
            defaults = [
                config.OSMnx.DIRECT_ENDPOINT,
                "https://overpass-api.de/api/interpreter",
                "https://overpass.private.coffee/api/interpreter",
                "https://overpass.kumi.systems/api/interpreter",
            ]
            ordered: list[str] = []
            for value in [config.OSMnx.DIRECT_ENDPOINT, *env_candidates, *defaults]:
                if value and value not in ordered:
                    ordered.append(value)
            return ordered

config = Config()

# --- RUNTIME CONTEXT & SCENARIO MANAGEMENT ---

@dataclass
class RunContext:
    scenario_id: str
    storage_mode: StorageMode = "overwrite"
    region_name: str = Config.Spatial.REGION_NAME
    
    @property
    def is_legacy(self) -> bool:
        return self.scenario_id == "legacy"

    @property
    def city_slug(self) -> str:
        return slugify_city_name(self.region_name)

    @property
    def scenario_dir(self) -> Path:
        if self.is_legacy:
            return Config.Paths.DATA_PROCESSED
        return Config.Paths.SCENARIOS_DIR / self.city_slug / self.scenario_id

    @property
    def city_manifest_path(self) -> Path:
        return Config.Paths.SCENARIOS_DIR / self.city_slug / "manifest.json"

# File Operations
def read_json_file(path: Path, default: Any = None) -> Any:
    if not path.exists():
        return default if default is not None else {}
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)

def write_json_file(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=4)

def initialize_run_state(run_context: RunContext) -> None:
    if run_context.is_legacy:
        return
    manifest = read_json_file(run_context.city_manifest_path, default={})
    active_runs = manifest.get("active_runs", [])
    if run_context.scenario_id not in active_runs:
        active_runs.append(run_context.scenario_id)
    manifest["active_runs"] = active_runs
    manifest["active_run_ref"] = run_context.scenario_id
    write_json_file(run_context.city_manifest_path, manifest)

def update_run_state(run_context: RunContext, status: str) -> None:
    if run_context.is_legacy:
        return
    manifest = read_json_file(run_context.city_manifest_path, default={})
    run_ref = run_context.scenario_id
    active_runs = manifest.get("active_runs", [])
    available_runs = manifest.get("available_runs", [])
    now = utc_now_iso()

    # Update available_runs list
    run_manifest = read_json_file(run_context.scenario_dir / "manifest.json", default={})
    available_runs = [item for item in available_runs if item.get("run_ref") != run_ref]
    available_runs.append(
        {
            "run_ref": run_ref,
            "status": status,
            "updated_at": run_manifest.get("updated_at", now),
            "paths": run_manifest.get("paths", {}),
        }
    )
    available_runs.sort(key=lambda item: (item.get("updated_at") or "", item["run_ref"]))
    manifest["available_runs"] = available_runs

    if status in {"queued", "running"}:
        if run_ref not in active_runs:
            active_runs.append(run_ref)
        manifest["active_run_ref"] = run_ref
    else:
        active_runs = [value for value in active_runs if value != run_ref]
        if manifest.get("active_run_ref") == run_ref:
            manifest["active_run_ref"] = active_runs[-1] if active_runs else manifest.get(
                "latest_successful_run_ref"
            )

    if status == "completed":
        manifest["latest_successful_run_ref"] = run_ref
        manifest["active_run_ref"] = active_runs[-1] if active_runs else run_ref

    manifest["active_runs"] = active_runs
    write_json_file(run_context.city_manifest_path, manifest)

def validate_overwrite_request(run_context: RunContext) -> None:
    if run_context.is_legacy or run_context.storage_mode != "overwrite":
        return

    city_manifest = read_json_file(run_context.city_manifest_path, default={})
    active_runs = [
        str(value) for value in city_manifest.get("active_runs", []) if str(value) != run_context.scenario_id
    ]
    if active_runs:
        raise RuntimeError(f"Cannot overwrite while other runs are active: {active_runs}")
