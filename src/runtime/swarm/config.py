"""Platform LandIntel Asset-Class Swarm — configuration surface.

This is the *single* place the swarm reads its environment. Per the backend
rule ("do not scatter new ``os.getenv`` calls in hot paths"), every other
swarm module receives a :class:`SwarmConfig` instance instead of touching the
environment directly. Tests construct :class:`SwarmConfig` objects by hand to
pick up monkeypatched values; production calls :meth:`SwarmConfig.from_env`.

Feature flags (all OFF / shadow by default — this is an experimental subsystem
and must never spend money or change behaviour unless an operator opts in):

    REOS_SWARM_ENABLED            master switch          (default "0")
    REOS_SWARM_MODE               shadow | live          (default "shadow")
    REOS_SWARM_ASSET_CLASSES      CSV of asset classes   (default "industrial_land")
    REOS_SWARM_COUNTRY            ISO-2 country          (default "MY")
    REOS_SWARM_LANGUAGES          CSV of language codes  (default "en,ms,zh")
    REOS_SWARM_DAILY_BUDGET_UNITS cost-unit ceiling/day  (default "0")
    REOS_SWARM_DAILY_USD_CEILING  daily USD kill-switch   (default "0")
    REOS_SWARM_RUN_BUDGET_USD     per-run USD cap (M10)   (default "0")
    REOS_SWARM_CYCLE_BUDGET_USD   per-cycle USD cap (M10) (default "0")
    REOS_SWARM_MAX_QUERIES        query cap per cycle     (default "24")
    REOS_SWARM_PER_DESK_QUOTA     candidates/desk (live)  (default "50")
    REOS_SWARM_INTERVAL_SECONDS   daemon loop interval    (default "1800")
    REOS_SWARM_INGEST_LESSONS     read lessons per cycle  (default "1")
    REOS_SWARM_REGION_SOURCE      fixed | global          (default "fixed")
    REOS_SWARM_REGION_RESOLUTION  H3 resolution (global)  (default "2")
    REOS_SWARM_REGION_RADIUS_KM   region radius (global)  (default "100")
    REOS_SWARM_REGION_BATCH       regions/cycle (global)  (default "4")
    REOS_SWARM_LAND_FILTER        bbox | google           (default "bbox")
    REOS_SWARM_CONTINENT_ORDER    CSV visit order         (default asia,europe,…)
    REOS_SWARM_TYPE_DETECTION     per-region type detect  (default "0")
    REOS_SWARM_TYPE_DETECTION_LLM LLM type tier (paid)    (default "0")
    REOS_SWARM_TYPES_PER_REGION   max types/region        (default "4")
    REOS_SWARM_AUTO_CREATE_EXPERTS create experts for new types (default "0")
    REOS_SWARM_MAX_NEW_EXPERTS    cap new experts/cycle   (default "3")
    REOS_SWARM_CITY_SLUG          run city slug (live)    (default canonical)
    REOS_SWARM_SCENARIO_ID        run scenario id (live)  (default canonical)
    REOS_SWARM_DEFAULT_REGION     default region label   (default "global")
    REOS_SWARM_DEFAULT_LAT        default anchor lat     (default "1.4927")
    REOS_SWARM_DEFAULT_LON        default anchor lon     (default "103.7414")
    REOS_SWARM_DEFAULT_RADIUS_KM  default sweep radius   (default "50")

The budget ceiling is denominated in the same cost units the
``CostAwareRouter`` uses (google_places=2, brightdata=3-5, brave=1, free=0).
A ceiling of 0 (the shadow default) means *no paid spend is ever authorised*.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path

from src.agentic_layer.specialists._factory import KNOWN_SPECIALIST_CATEGORIES
from src.config.logger import get_logger
from src.config.settings import config

logger = get_logger("Swarm.Config")


class SwarmMode(str, Enum):
    """Operating posture for the swarm.

    SHADOW — discover/plan only, *zero* paid spend, no jobs submitted. The
             loop runs end-to-end so operators can watch what it *would* do.
    LIVE   — authorised to enqueue discovery jobs and consume budget, still
             gated by the :class:`~src.runtime.swarm.budget.BudgetGovernor`.
    """

    SHADOW = "shadow"
    LIVE = "live"

    @classmethod
    def coerce(cls, value: str | None) -> SwarmMode:
        token = (value or "").strip().lower()
        if token == cls.LIVE.value:
            return cls.LIVE
        return cls.SHADOW


def _env_bool(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _env_float(name: str, default: float) -> float:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    try:
        return float(raw)
    except ValueError:
        logger.warning("Invalid float for %s=%r — using default %s", name, raw, default)
        return default


def _env_int(name: str, default: int) -> int:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    try:
        return int(raw)
    except ValueError:
        logger.warning("Invalid int for %s=%r — using default %s", name, raw, default)
        return default


def _env_csv(name: str, default: tuple[str, ...]) -> tuple[str, ...]:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    items = tuple(token.strip() for token in raw.split(",") if token.strip())
    return items or default


def _validate_asset_classes(asset_classes: tuple[str, ...]) -> tuple[str, ...]:
    """Drop any asset class without a registered specialist (loud warning).

    The swarm only owns asset classes that have a specialist behind them; an
    unknown asset class would have no valuation estimator and no keyword pack.
    """
    valid: list[str] = []
    for asset_class in asset_classes:
        key = asset_class.strip().lower()
        if key in KNOWN_SPECIALIST_CATEGORIES:
            valid.append(key)
        else:
            logger.warning(
                "Swarm asset class %r has no registered specialist — skipping. Known asset classes: %s",
                asset_class,
                ", ".join(KNOWN_SPECIALIST_CATEGORIES),
            )
    return tuple(valid) or ("industrial_land",)


@dataclass(frozen=True)
class SwarmConfig:
    """Immutable swarm configuration. Build via :meth:`from_env` in prod."""

    enabled: bool = False
    mode: SwarmMode = SwarmMode.SHADOW
    asset_classes: tuple[str, ...] = ("industrial_land",)
    country_iso2: str = "MY"
    languages: tuple[str, ...] = ("en", "ms", "zh")
    daily_budget_units: float = 0.0
    # M2 — daily real-money kill-switch (USD). 0 → inert (the shadow default);
    # the swarm pauses for the UTC day once cumulative LLM+provider spend hits it.
    daily_budget_usd: float = 0.0
    # M10 Tier-1 — per-run and per-cycle USD caps. 0 → inert (no limit).
    # The per-run cap gates the entire run; the per-cycle cap resets between cycles
    # within a run. Both read from the shared ledger so the cockpit can surface them.
    run_budget_usd: float = 0.0
    cycle_budget_usd: float = 0.0
    # USD per CostAwareRouter cost-unit — converts metered provider units (mostly
    # Google Places) into $ for the kill-switch ledger. ~$0.034/Places call ÷ 2
    # units ≈ $0.017; default rounded to 0.02 (conservative). Tune per pricing.
    usd_per_cost_unit: float = 0.02
    max_queries_per_cycle: int = 24
    per_desk_quota: int = 50
    interval_seconds: float = 1800.0
    # Wall-clock stop for the daemon: stop cleanly after this many hours (state
    # persisted). 0 = run until stopped. This is the "stop by time" guardrail —
    # pair it with no/high USD ceiling for a full-power, time-bounded run.
    max_runtime_hours: float = 0.0
    # Autonomy: stop the daemon once the discovery walk is exhausted (no new
    # cells/candidates). Off by default (runs until time/Stop). When on, the
    # daemon stops after `max_empty_cycles` consecutive cycles that found nothing.
    stop_when_exhausted: bool = False
    max_empty_cycles: int = 2
    # M3 — parallel fan-out. 1/1 (default) preserves the sequential sweep exactly;
    # >1 runs regions (Swarm Master) and/or desks (Region Planner) concurrently,
    # bounded by these caps. IO-bound desks run in a thread pool under asyncio.
    region_concurrency: int = 1
    desk_concurrency: int = 1
    # M4 — annotate each desk run with the Discover→Enrich∥Resolve→Estimate
    # sub-agent DAG (model assignment per stage). Additive/observability only;
    # the real discovery path is unchanged. Off by default.
    subagent_dag: bool = False
    # LandIntel 5-step Discovery pipeline. When on (REOS_SWARM_LAND_PIPELINE=1)
    # and in LIVE mode, a desk's discovery runs the LandDiscoveryOrchestrator for
    # its (asset_class × cell) — genuine land-hunting (catalyst → void → market →
    # geo-audit → KG graft) — instead of the generic macro_discovery pipeline job.
    # Off by default: shadow runs + the default macro_discovery path are unchanged.
    land_pipeline: bool = True
    # Google geo-enrichment (M6 APIs) — after each live cycle, enrich up to
    # `geo_enrich_max` geocoded KG entities (Elevation/AirQuality/Solar/Address)
    # and persist the geo-context. Budget-gated; only runs in live with keys/flags.
    geo_enrich: bool = False
    geo_enrich_max: int = 25
    ingest_lessons: bool = True
    # A1 — global region sampling (Flow 1). `region_source="global"` replaces the
    # single default anchor with H3 regions walked continent-by-continent.
    region_source: str = "fixed"  # "fixed" | "global"
    region_resolution: int = 2
    region_radius_km: float = 100.0
    region_batch: int = 4
    # A4 — land/country precision: "bbox" (offline coarse) | "google" (reverse geocode).
    land_filter: str = "bbox"
    # A2 — per-region asset-class-type detection (which experts run where).
    type_detection: bool = False
    type_detection_llm: bool = False
    types_per_region: int = 4
    # A3 — the platform creates its own expert for detected types that have none.
    auto_create_experts: bool = False
    max_new_experts_per_cycle: int = 3
    # When type-detection is on: run the UNION of the configured asset classes AND
    # the per-region detected ones (instead of detected-only). This gives "all
    # configured specialists in every region" PLUS novel-asset-class detection
    # feeding the A3 auto-create queue — the exhaustive + self-extending mode at once.
    asset_class_union: bool = False
    continent_order: tuple[str, ...] = (
        "asia",
        "europe",
        "africa",
        "north_america",
        "south_america",
        "oceania",
    )
    # Optional ISO-2 country allowlist that restricts the global region walk to a
    # sub-region (e.g. Southeast Asia) WITHOUT walking the whole continent. A cell
    # is only sampled if its reverse-geocoded country is in this set; everything
    # else is dropped as if it were ocean. Empty = no restriction (whole
    # continent). Requires `land_filter="google"` (the country comes from the
    # reverse geocoder); `from_env` raises if the allowlist is set with the
    # offline bbox filter (it would otherwise silently no-op and walk the whole
    # continent). Hand-constructed configs that pair the two still hit the
    # conductor's defensive warn-and-no-op path.
    country_allowlist: frozenset[str] = frozenset()
    city_slug: str | None = None
    scenario_id: str | None = None
    default_region: str = "global"
    default_latitude: float = 1.4927
    default_longitude: float = 103.7414
    default_radius_km: float = 50.0
    runtime_dir: Path = field(
        default_factory=lambda: config.Paths.BASE_DIR / "data" / "runtime" / "swarm"
    )

    @property
    def telemetry_path(self) -> Path:
        return self.runtime_dir / "swarm.jsonl"

    @property
    def budget_dir(self) -> Path:
        return self.runtime_dir / "budget"

    @classmethod
    def from_env(cls) -> SwarmConfig:
        _ac_default = ("industrial_land",)
        _ac_csv = _env_csv("REOS_SWARM_ASSET_CLASSES", _ac_default)
        asset_classes = _validate_asset_classes(_ac_csv)
        land_filter = (os.getenv("REOS_SWARM_LAND_FILTER") or "bbox").strip().lower()
        country_allowlist = frozenset(
            c.strip().upper() for c in _env_csv("REOS_SWARM_COUNTRY_ALLOWLIST", ()) if c.strip()
        )
        # Country allowlist needs per-cell country resolution. Google reverse-geocode
        # is the fastest/premium option. Nominatim (free OSM) is also accepted for
        # zero-cost runs — it's rate-limited to 1 req/sec but works without a key.
        valid_filters = {"google", "nominatim"}
        if country_allowlist and land_filter not in valid_filters:
            raise ValueError(
                "REOS_SWARM_COUNTRY_ALLOWLIST is set "
                f"({','.join(sorted(country_allowlist))}) but REOS_SWARM_LAND_FILTER="
                f"{land_filter!r}. The country allowlist needs per-cell country "
                f"resolution. Set REOS_SWARM_LAND_FILTER=google (paid, fast) or "
                f"REOS_SWARM_LAND_FILTER=nominatim (free, 1 req/sec)."
            )
        return cls(
            enabled=_env_bool("REOS_SWARM_ENABLED", False),
            mode=SwarmMode.coerce(os.getenv("REOS_SWARM_MODE")),
            asset_classes=asset_classes,
            country_iso2=(os.getenv("REOS_SWARM_COUNTRY") or "MY").strip().upper(),
            languages=_env_csv("REOS_SWARM_LANGUAGES", ("en", "ms", "zh")),
            daily_budget_units=_env_float("REOS_SWARM_DAILY_BUDGET_UNITS", 0.0),
            daily_budget_usd=_env_float("REOS_SWARM_DAILY_USD_CEILING", 0.0),
            run_budget_usd=_env_float("REOS_SWARM_RUN_BUDGET_USD", 0.0),
            cycle_budget_usd=_env_float("REOS_SWARM_CYCLE_BUDGET_USD", 0.0),
            usd_per_cost_unit=_env_float("REOS_SWARM_USD_PER_COST_UNIT", 0.02),
            max_queries_per_cycle=_env_int("REOS_SWARM_MAX_QUERIES", 24),
            per_desk_quota=_env_int("REOS_SWARM_PER_DESK_QUOTA", 50),
            interval_seconds=_env_float("REOS_SWARM_INTERVAL_SECONDS", 1800.0),
            max_runtime_hours=_env_float("REOS_SWARM_MAX_RUNTIME_HOURS", 0.0),
            stop_when_exhausted=_env_bool("REOS_SWARM_STOP_WHEN_EXHAUSTED", False),
            max_empty_cycles=max(1, _env_int("REOS_SWARM_MAX_EMPTY_CYCLES", 2)),
            region_concurrency=max(1, _env_int("REOS_SWARM_REGION_CONCURRENCY", 1)),
            desk_concurrency=max(1, _env_int("REOS_SWARM_DESK_CONCURRENCY", 1)),
            subagent_dag=_env_bool("REOS_SWARM_SUBAGENT_DAG", False),
            land_pipeline=_env_bool("REOS_SWARM_LAND_PIPELINE", True),
            geo_enrich=_env_bool("REOS_SWARM_GEO_ENRICH", False),
            geo_enrich_max=_env_int("REOS_SWARM_GEO_ENRICH_MAX", 25),
            ingest_lessons=_env_bool("REOS_SWARM_INGEST_LESSONS", True),
            region_source=(os.getenv("REOS_SWARM_REGION_SOURCE") or "fixed").strip().lower(),
            region_resolution=_env_int("REOS_SWARM_REGION_RESOLUTION", 2),
            region_radius_km=_env_float("REOS_SWARM_REGION_RADIUS_KM", 100.0),
            region_batch=_env_int("REOS_SWARM_REGION_BATCH", 4),
            land_filter=land_filter,
            continent_order=_env_csv(
                "REOS_SWARM_CONTINENT_ORDER",
                ("asia", "europe", "africa", "north_america", "south_america", "oceania"),
            ),
            country_allowlist=country_allowlist,
            type_detection=_env_bool("REOS_SWARM_TYPE_DETECTION", False),
            type_detection_llm=_env_bool("REOS_SWARM_TYPE_DETECTION_LLM", False),
            types_per_region=_env_int("REOS_SWARM_TYPES_PER_REGION", 4),
            auto_create_experts=_env_bool("REOS_SWARM_AUTO_CREATE_EXPERTS", False),
            max_new_experts_per_cycle=_env_int("REOS_SWARM_MAX_NEW_EXPERTS", 3),
            asset_class_union=_env_bool("REOS_SWARM_ASSET_CLASS_UNION", False),
            city_slug=(os.getenv("REOS_SWARM_CITY_SLUG") or "").strip() or None,
            scenario_id=(os.getenv("REOS_SWARM_SCENARIO_ID") or "").strip() or None,
            default_region=(os.getenv("REOS_SWARM_DEFAULT_REGION") or "global").strip(),
            default_latitude=_env_float("REOS_SWARM_DEFAULT_LAT", 1.4927),
            default_longitude=_env_float("REOS_SWARM_DEFAULT_LON", 103.7414),
            default_radius_km=_env_float("REOS_SWARM_DEFAULT_RADIUS_KM", 50.0),
        )
