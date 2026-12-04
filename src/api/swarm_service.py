"""Cockpit-driven launch surface for the Autonomous Land Swarm (Phase C).

Until now a swarm run could only be started from the CLI
(``scripts/run_live_12h.sh``). This service lets the cockpit start, stop, and
poll a country-scoped, model-chosen run with one click, reusing the exact
process plumbing the script uses:

  * ``service._spawn_process(detached=True)`` + ``service._shared_env()`` —
    the same detached-subprocess + key/UTF-8 envelope the pipeline uses.
  * ``runtime.swarm.profiles.load_profile`` — the curated ``se_asia_full``
    full-power bundle as the base env.
  * ``REOS_SWARM_COUNTRY_ALLOWLIST`` + ``REOS_SWARM_LAND_FILTER=google`` — the
    confirmed country-focus path (the allowlist needs the Google resolver).
  * ``REOS_LANDINTEL_LLM_PROVIDER`` — the Phase-B discovery-LLM switch.

The composed env is what the spawned daemon + worker read via
``SwarmConfig.from_env()`` / the provider factory, so the operator's UI choices
fully determine the run. PID files mirror the scripts
(``logs/swarm.pid`` + ``logs/worker.pids``) so ``stop`` and the CLI agree.
"""

from __future__ import annotations

import os
import signal
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from src.api.service import (
    PROJECT_ROOT,
    _shared_env,
    _spawn_process,
)
from src.config.logger import get_logger
from src.runtime.swarm.profiles import load_profile

logger = get_logger("api.swarm_service")

LOG_DIR = PROJECT_ROOT / "logs"
SWARM_PID_FILE = LOG_DIR / "swarm.pid"
WORKER_PIDS_FILE = LOG_DIR / "worker.pids"
REGIONS_DIR = PROJECT_ROOT / "data" / "runtime" / "swarm" / "regions"

DEFAULT_PROFILE = "se_asia_full"
_VALID_PROVIDERS = {"claude", "deepseek"}
_VALID_MODES = {"shadow", "live"}


# ── process helpers ─────────────────────────────────────────────────────────
def _pid_alive(pid: int) -> bool:
    """True if ``pid`` is a live process (signal 0 probes without killing)."""
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True  # exists but owned by another user
    except OSError:
        return False
    return True


def _read_pid(path: Path) -> int | None:
    try:
        return int(path.read_text(encoding="utf-8").strip())
    except (FileNotFoundError, ValueError):
        return None


def _read_pids(path: Path) -> list[int]:
    try:
        return [int(line.strip()) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    except (FileNotFoundError, ValueError):
        return []


def _daemon_pid() -> int | None:
    pid = _read_pid(SWARM_PID_FILE)
    return pid if (pid is not None and _pid_alive(pid)) else None


def _worker_pids_alive() -> list[int]:
    return [pid for pid in _read_pids(WORKER_PIDS_FILE) if _pid_alive(pid)]


def is_running() -> bool:
    return _daemon_pid() is not None or bool(_worker_pids_alive())


# ── env composition ─────────────────────────────────────────────────────────
def _compose_env(
    *, countries: list[str], provider: str, geo_provider: str,
    web_search_providers: list[str], mode: str, hours: float,
    stop_when_exhausted: bool = False,
    region_resolution: int = 2, usd_ceiling: float = 0.0,  # 0 = no daily budget (uncapped) by default
) -> dict[str, str]:
    """Base = inherited keys/env (``_shared_env``); then the full-power profile
    wins over inherited swarm knobs; then the per-run UI choices win over the
    profile. The spawned daemon + worker read this via ``SwarmConfig.from_env``.
    """
    env: dict[str, str] = dict(_shared_env())
    env.update(load_profile(DEFAULT_PROFILE))  # profile > inherited swarm knobs
    # Join ordered provider list as comma-separated string for env var
    web_search_csv = ",".join(web_search_providers) if web_search_providers else "serper,brave,deepseek_ddg"
    overrides: dict[str, str] = {
        "REOS_SWARM_ENABLED": "1",
        "REOS_SWARM_MODE": mode,
        "REOS_SWARM_REGION_SOURCE": "global",
        # Country focus — per-cell country detection. Google reverse-geocode (paid,
        # fast) when geo_provider=google; Nominatim (free, 1 req/sec) when geo_provider=free.
        "REOS_SWARM_COUNTRY_ALLOWLIST": ",".join(countries),
        "REOS_SWARM_LAND_FILTER": "nominatim" if geo_provider == "free" else "google",
        # Model choice (Phase B). Google Places / Brave are unaffected.
        "REOS_LANDINTEL_LLM_PROVIDER": provider,
        "REOS_LANDINTEL_GEO_PROVIDER": geo_provider,
        "REOS_LANDINTEL_WEB_SEARCH": web_search_csv,
        "REOS_SWARM_MAX_RUNTIME_HOURS": str(hours),
        # Autonomy: stop cleanly once the discovery walk is exhausted.
        "REOS_SWARM_STOP_WHEN_EXHAUSTED": "1" if stop_when_exhausted else "0",
        # Discovery depth (H3 resolution) + per-run money fuse — operator-chosen.
        "REOS_SWARM_REGION_RESOLUTION": str(int(region_resolution)),
        "REOS_SWARM_DAILY_USD_CEILING": str(float(usd_ceiling)),
        # Critical: LandIntel discovery pipeline MUST be ON for live runs.
        "REOS_SWARM_LAND_PIPELINE": "1",
        # Auto-approve candidates so they flow into the KG without manual review.
        "REOS_APPROVAL_MODE": "auto_approve_all",
        # Per-desk candidate quota — how many parcels to discover per cell.
        "REOS_SWARM_PER_DESK_QUOTA": "50",
    }
    # Use Neo4j as KG store when credentials are present, otherwise JSON.
    import os as _os2
    if (_os2.getenv("NEO4J_URI", "").strip() and _os2.getenv("NEO4J_PASSWORD", "").strip()):
        overrides["REOS_KG_STORE"] = "neo4j"
    else:
        overrides["REOS_KG_STORE"] = "json"
    # Set the walk's continent order to the continents the chosen countries span,
    # so the daemon doesn't inherit the SE-Asia profile's `asia`-only order (which
    # would yield zero cells for, e.g., Australia). The conductor refines this
    # from the actually-generated cells, but setting it here keeps the daemon's
    # config honest and fixes the global-walk fallback for unknown codes.
    from src.runtime.swarm.country_geo import continents_for_codes

    continents = continents_for_codes(countries)
    if continents:
        overrides["REOS_SWARM_CONTINENT_ORDER"] = ",".join(continents)
    env.update(overrides)  # UI choices win over everything
    # DEFENSIVE: cockpit-controlled keys MUST survive any profile-set values.
    # Even though env.update(overrides) should win, the diagnostic showed profile
    # values persisting in spawned processes. This second-pass overwrite ensures
    # every cockpit-controlled key is explicitly set to the operator's choice
    # regardless of what the profile or _shared_env set earlier.
    cockpit_keys: dict[str, str] = {
        "REOS_SWARM_LAND_FILTER": "nominatim" if geo_provider == "free" else "google",
        "REOS_LANDINTEL_LLM_PROVIDER": provider,
        # ── LLM family: DeepSeek, reasoning where it matters ──────────────
        # Route the unified provider layer (tribunal + any build_provider call in
        # the spawned pipeline) to the family the cockpit picked. The heavy
        # REASONING tiers (scout/valuation/tribunal) use deepseek-v4-pro via
        # REOS_LANDINTEL_DEEPSEEK_REASONER_MODEL; the cheap, HIGH-CONCURRENCY
        # chat tiers (catalyst-scout triage / qualify / graphrag / polyglot) use
        # the fast deepseek-v4-flash. Forcing -pro on the chat tiers made the
        # catalyst-scout calls (12+ concurrent under region×desk fan-out) exceed
        # the 30s hard timeout → TimeoutError → the discovery breaker tripped on
        # provider[llm] failures and aborted every cell BEFORE market_sweep (0
        # candidates). Flash on the cheap tier keeps those calls fast + reliable.
        # Missing DEEPSEEK_API_KEY degrades to Claude.
        "REOS_AI_PROVIDER": provider,
        "REOS_TRIBUNAL_PROVIDER_LAYER": "1",
        "REOS_SWARM_PROVIDER_LAYER": "1",
        "REOS_LANDINTEL_DEEPSEEK_REASONER_MODEL": "deepseek-v4-pro",
        "REOS_LANDINTEL_DEEPSEEK_CHAT_MODEL": "deepseek-v4-flash",
        # Widen the per-call LLM timeout so a slow reasoning call under
        # concurrency retries rather than tripping the breaker (defense-in-depth).
        "REOS_LAND_STAGE_CALL_TIMEOUT_SECONDS": "60",
        "REOS_LANDINTEL_GEO_PROVIDER": geo_provider,
        "REOS_LANDINTEL_WEB_SEARCH": web_search_csv,
        "REOS_SWARM_MODE": mode,
        "REOS_SWARM_MAX_RUNTIME_HOURS": str(hours),
        "REOS_SWARM_STOP_WHEN_EXHAUSTED": "1" if stop_when_exhausted else "0",
        "REOS_SWARM_REGION_RESOLUTION": str(int(region_resolution)),
        "REOS_SWARM_DAILY_USD_CEILING": str(float(usd_ceiling)),
        "REOS_SWARM_COUNTRY_ALLOWLIST": ",".join(countries),
        # ── Production optimisations ──────────────────────────────────────
        "REOS_SWARM_INTERVAL_SECONDS": "300",       # 5 min cycles (was 1800s)
        "REOS_SWARM_REGION_BATCH": "4",             # 4 regions/cycle (was 2)
        "REOS_SWARM_REGION_CONCURRENCY": "4",       # parallel regions
        "REOS_SWARM_DESK_CONCURRENCY": "3",         # parallel desks/region
        "REOS_SWARM_PER_DESK_QUOTA": "50",          # candidates/desk (discovery finds ~20-34/cell organically, so 100 was pure headroom)
        "REOS_SWARM_ASSET_CLASS_UNION": "1",        # all 6 asset classes everywhere
        "REOS_SWARM_SUBAGENT_DAG": "1",             # per-stage model DAG
        # ── Spend-efficiency (no coverage loss) ───────────────────────────
        # Skip a cell (asset_class × H3-res7 × day) already discovered today so a
        # restart / repeat cycle never re-pays Google/web for the same cell.
        "REOS_DISCOVERY_CELL_IDEMPOTENCY": "1",
        # Skip provably no-op DAG stages (e.g. TDA on sparse anchors) — no output change.
        "REOS_DISCOVERY_ADAPTIVE_ROUTING": "1",
        # Drop candidates already in the KG BEFORE the paid Google geocode +
        # vision-audit stages, so overlapping cells / prior runs don't re-pay to
        # enrich parcels entity-resolution would just merge away. Biggest saver.
        "REOS_DISCOVERY_PREENRICH_DEDUP": "1",
        # Strict location: persist ONLY parcels geocoded to a specific address
        # with a verifiable URL — never a country/region-centroid fallback. The
        # map shows only real, located, clickable land (fewer, but accurate).
        "REOS_DISCOVERY_STRICT_LOCATION": "1",
        # Cadastre enrich+verify: resolve each candidate to its authoritative
        # government parcel (boundary/area/official land-use/reference) and snap to
        # the parcel centroid — authority + accuracy over listing data. Country-
        # agnostic (config/cadastre_registry.yaml); unconfigured countries no-op.
        "REOS_CADASTRE_ENABLED": "1",
        # Modular-home framing: score every parcel's fitness for a modular-home
        # project (residential zoning + buildable plot + buildability) and weight
        # ranking + reasoning by it — the guiding business principle.
        "REOS_MODULAR_FOCUS": "1",
        # Investment-thesis reasoning: attach a coherent 'why here for modular
        # homes' thesis to each parcel, explaining the deterministic valuation +
        # cadastre + suitability + signals (LLM; money read-only). Uses the same
        # DeepSeek discovery LLM already in the run.
        "REOS_DISCOVERY_THESIS": "1",
        # Cluster investment theses: group nearby modular-suitable parcels across
        # the KG into assemblies + a combined 'why here' thesis + ADJACENT_TO
        # triplets — the parcels argued as one modular-home opportunity.
        "REOS_CLUSTER_THESIS": "1",
    }
    env.update(cockpit_keys)
    logger.info(
        "Composed swarm env: land_filter=%s llm=%s geo=%s web=%s mode=%s countries=%s",
        cockpit_keys["REOS_SWARM_LAND_FILTER"],
        cockpit_keys["REOS_LANDINTEL_LLM_PROVIDER"],
        cockpit_keys["REOS_LANDINTEL_GEO_PROVIDER"],
        cockpit_keys["REOS_LANDINTEL_WEB_SEARCH"],
        cockpit_keys["REOS_SWARM_MODE"],
        cockpit_keys["REOS_SWARM_COUNTRY_ALLOWLIST"],
    )
    return env


def _reset_visited_regions() -> int:
    """Clear the durable region visited-set so the chosen countries are walked
    fresh. Returns the number of state files removed (0 if none)."""
    removed = 0
    if not REGIONS_DIR.is_dir():
        return 0
    for path in REGIONS_DIR.glob("regions_visited_res*.json"):
        try:
            path.unlink()
            removed += 1
        except OSError as exc:  # noqa: PERF203 — best-effort
            logger.warning("Could not reset region state %s: %s", path, exc)
    return removed


# ── public API ──────────────────────────────────────────────────────────────
def start_swarm_run(
    *,
    countries: list[str],
    provider: str = "deepseek",  # DeepSeek V4 Pro is the default LLM family (highest reasoning)
    geo_provider: str = "free",  # zero-cost by default; "google" for full power
    web_search_providers: list[str] | None = None,
    mode: str = "live",
    workers: int = 1,
    hours: float = 12.0,
    stop_when_exhausted: bool = False,
    reset_regions: bool = False,
    region_resolution: int = 2,
    usd_ceiling: float = 0.0,  # 0 = no daily budget (uncapped) by default
) -> dict[str, Any]:
    """Launch a country-scoped, model-chosen swarm run (daemon + worker(s)),
    detached so it outlives the API process. Raises ``ValueError`` on bad input
    or when a run is already active (the route maps it to 409/400).

    ``reset_regions`` defaults to ``False`` so the durable H3 visited-set carries
    across runs — the "24/7 global walk" actually progresses continent-by-continent
    instead of re-walking the same cells every launch. Pass ``True`` only to
    deliberately restart the walk from scratch. (Previously defaulted ``True``,
    which silently wiped progress on every launch and contradicted the /stop
    route's "a later run resumes the walk cleanly" contract.)"""
    countries = [c.strip().upper() for c in countries if c and c.strip()]
    if not countries:
        raise ValueError("Select at least one country to focus the run.")
    provider = provider.strip().lower()
    if provider not in _VALID_PROVIDERS:
        raise ValueError(f"provider must be one of {sorted(_VALID_PROVIDERS)}; got {provider!r}.")
    mode = mode.strip().lower()
    if mode not in _VALID_MODES:
        raise ValueError(f"mode must be one of {sorted(_VALID_MODES)}; got {mode!r}.")
    workers = max(1, int(workers))
    if is_running():
        raise ValueError("A swarm run is already active — stop it before starting a new one.")

    providers = web_search_providers or ["serper", "brave", "deepseek_ddg"]
    env = _compose_env(countries=countries, provider=provider, geo_provider=geo_provider, web_search_providers=providers, mode=mode, hours=hours, stop_when_exhausted=stop_when_exhausted, region_resolution=region_resolution, usd_ceiling=usd_ceiling)
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    ts = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    # The session id (== ts) is the ledger key recorded by record_session_start
    # below. Thread it into the daemon's env so run_daemon can write per-cycle
    # heartbeats under the same id → a crashed daemon goes stale (crashClosed)
    # instead of showing "running" forever, and a live long run stays fresh.
    env["REOS_SWARM_SESSION_ID"] = ts
    regions_reset = _reset_visited_regions() if reset_regions else 0

    # 1) Academy worker(s) — execute the per-region pipelines + KG write-back.
    #    The local JSON bus has no atomic claim, so >1 worker needs Redis; we cap
    #    at 1 here (the worker spawns the per-job detached pipelines anyway).
    if workers > 1 and env.get("REOS_ACADEMY_BUS", "local") != "redis":
        logger.warning("workers=%d but bus!=redis — forcing 1 (no atomic claim).", workers)
        workers = 1
    worker_pids: list[int] = []
    WORKER_PIDS_FILE.write_text("", encoding="utf-8")
    for i in range(1, workers + 1):
        proc = _spawn_process(
            ["-m", "src.runtime.academy.worker", "--queue", "default"],
            env=env,
            log_path=LOG_DIR / f"worker{i}_{ts}.log",
            detached=True,
        )
        worker_pids.append(proc.pid)
    WORKER_PIDS_FILE.write_text("\n".join(str(p) for p in worker_pids) + "\n", encoding="utf-8")

    # 2) Swarm daemon — the autonomous loop (env carries every UI choice).
    daemon_argv = ["-m", "src.runtime.swarm", "--daemon", "--mode", mode, "--max-hours", str(hours)]
    if stop_when_exhausted:
        daemon_argv.append("--stop-when-exhausted")
    daemon = _spawn_process(
        daemon_argv,
        env=env,
        log_path=LOG_DIR / f"swarm_{ts}.log",
        detached=True,
    )
    SWARM_PID_FILE.write_text(str(daemon.pid), encoding="utf-8")

    started_at = datetime.now(UTC).isoformat()
    # Bracket the run in the session ledger (Monitor · History). Best-effort —
    # a ledger hiccup must never fail the launch.
    try:
        from src.runtime.swarm.sessions import record_session_start

        record_session_start(
            ts,
            countries=countries,
            provider=provider,
            mode=mode,
            hours=hours,
            daemon_pid=daemon.pid,
            regions_reset=regions_reset,
            started_at=started_at,
        )
    except Exception as exc:  # noqa: BLE001
        logger.warning("Could not record swarm session start: %s", exc)
    logger.info(
        "Swarm run started — daemon=%d workers=%s countries=%s provider=%s mode=%s hours=%s",
        daemon.pid, worker_pids, countries, provider, mode, hours,
    )
    return {
        "started": True,
        "daemonPid": daemon.pid,
        "workerPids": worker_pids,
        "countries": countries,
        "provider": provider,
        "mode": mode,
        "maxHours": hours,
        "regionsReset": regions_reset,
        "startedAt": started_at,
    }


def stop_swarm_run() -> dict[str, Any]:
    """Stop the daemon + worker(s) by PID (SIGTERM) and clear the PID files.
    The budget ledger + KG persist, so a later run resumes cleanly."""
    stopped: list[int] = []
    daemon_pid = _read_pid(SWARM_PID_FILE)
    worker_pids = _read_pids(WORKER_PIDS_FILE)
    for pid in [p for p in [daemon_pid, *worker_pids] if p is not None]:
        try:
            os.kill(pid, signal.SIGTERM)
            stopped.append(pid)
        except ProcessLookupError:
            continue
        except OSError as exc:  # noqa: PERF203
            logger.warning("Could not stop PID %d: %s", pid, exc)
    SWARM_PID_FILE.unlink(missing_ok=True)
    WORKER_PIDS_FILE.unlink(missing_ok=True)
    stopped_at = datetime.now(UTC).isoformat()
    # Close the open session in the ledger (Monitor · History). Best-effort.
    try:
        from src.runtime.swarm.sessions import latest_open_session_id, record_session_stop

        sid = latest_open_session_id()
        if sid is not None:
            record_session_stop(sid, signalled_pids=stopped, stopped_at=stopped_at)
    except Exception as exc:  # noqa: BLE001
        logger.warning("Could not record swarm session stop: %s", exc)
    logger.info("Swarm run stopped — signalled PIDs %s", stopped)
    return {"stopped": True, "signalledPids": stopped, "stoppedAt": stopped_at}


def swarm_run_status() -> dict[str, Any]:
    """Whether a run is active (daemon + worker liveness) plus the latest cycle
    posture from the swarm telemetry sidecar. Always safe to call."""
    daemon_pid = _daemon_pid()
    worker_pids = _worker_pids_alive()
    posture: dict[str, Any] = {}
    try:
        from src.runtime.swarm.insights import swarm_insights

        insights = swarm_insights(limit=1)
        posture = insights.get("posture", {}) if isinstance(insights, dict) else {}
    except Exception as exc:  # noqa: BLE001 — status must never raise
        logger.debug("Swarm posture probe skipped: %s", exc)
    return {
        "running": daemon_pid is not None or bool(worker_pids),
        "daemonPid": daemon_pid,
        "workerPids": worker_pids,
        "posture": posture,
    }
