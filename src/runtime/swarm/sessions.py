"""Platform LandIntel — run-session ledger with heartbeat + auto-close (Spec 3, Tier-1).

A "session" is one operator-launched run (start→stop). The swarm's native
telemetry (``swarm.jsonl``) is a stream of per-cycle reports with no notion of a
discrete run, and the budget ledger is a per-day aggregate — so neither alone
answers "show me the runs I've done and how they went". This module adds a tiny
append-only ledger that brackets each run, then derives a per-session outcome at
read time by joining the cycle stream + budget ledgers within the run's window.

**Heartbeat (Spec 3):** the conductor loop calls ``record_session_heartbeat()``
at each cycle. An open session whose last heartbeat is older than
``REOS_SWARM_SESSION_TTL_MIN`` (default 60) is auto-closed with
``crashClosed=true`` by the reader, so a crashed daemon never leaves the
cockpit showing "running" forever.

Append-only by design (three event types — ``start``/``stop``/``heartbeat`` —
folded by ``sessionId``), so concurrent reads never see a half-written record.
Pure, defensive reads: a missing file yields an empty list; a corrupt line is
skipped.

Outcomes are honest about what is actually derivable:
  * ``usdSpent``      — cumulative-USD delta (snapshot at start vs stop/now);
                        exact for a single run (only one run is active at a time).
  * ``candidatesDiscovered`` — KG ``entity_count()`` delta (snapshot at start vs
                        stop/now); ``None`` when the KG count was unavailable.
  * ``cycles`` / ``desksRun`` / ``regionsCovered`` — summed from the cycle stream
                        within ``[startedAt, stoppedAt or now]``.
"""

from __future__ import annotations

import json
import logging
import os
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

SESSIONS_FILENAME = "sessions.jsonl"

# Default TTL for auto-closing a silent session (minutes). A crashed daemon
# stops writing heartbeats; after TTL_MIN idle the reader marks it crashClosed.
_DEFAULT_SESSION_TTL_MIN = 60


# ── path / snapshot helpers ──────────────────────────────────────────────────
def _runtime_dir(config: Any | None = None) -> Path:
    """The swarm runtime dir (``data/runtime/swarm``). Resolved from
    ``SwarmConfig`` so the API + daemon agree; falls back defensively."""
    if config is not None:
        return Path(config.runtime_dir)
    try:
        from src.runtime.swarm.config import SwarmConfig

        return SwarmConfig.from_env().runtime_dir
    except Exception:  # noqa: BLE001 — never let path resolution break start/stop
        from src.config.settings import config as _cfg

        return _cfg.Paths.BASE_DIR / "data" / "runtime" / "swarm"


def _sessions_path(config: Any | None = None) -> Path:
    return _runtime_dir(config) / SESSIONS_FILENAME


def _cumulative_usd(config: Any | None = None) -> float:
    """Sum ``spent_usd`` across every daily budget ledger — a monotonic
    cumulative total, so a session's spend is the stop−start delta even across
    a midnight boundary. Defensive: returns 0.0 on any read failure."""
    budget_dir = _runtime_dir(config) / "budget"
    total = 0.0
    if not budget_dir.is_dir():
        return 0.0
    for path in budget_dir.glob("budget_*.json"):
        try:
            ledger = json.loads(path.read_text(encoding="utf-8"))
            total += max(0.0, float(ledger.get("spent_usd", 0.0) or 0.0))
        except Exception:  # noqa: BLE001, PERF203 — skip a corrupt/locked ledger
            continue
    return round(total, 4)


def _kg_entity_count() -> int | None:
    """Best-effort KG entity count for the candidate-delta snapshot. ``None``
    when the store is unavailable (so the outcome renders "—" rather than a
    misleading zero)."""
    try:
        from src.agentic_layer.services.kg_store import get_default_kg_store

        return int(get_default_kg_store().entity_count())
    except Exception as exc:  # noqa: BLE001
        logger.debug("KG entity-count snapshot skipped: %s", exc)
        return None


def _append(record: dict[str, Any], *, config: Any | None = None) -> None:
    path = _sessions_path(config)
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record) + "\n")
    except OSError as exc:
        logger.warning("Could not append swarm session record (%s): %s", record.get("event"), exc)


# ── writers (called by the launch service) ───────────────────────────────────
def record_session_start(
    session_id: str,
    *,
    countries: list[str],
    provider: str,
    mode: str,
    hours: float,
    daemon_pid: int,
    regions_reset: int,
    started_at: str | None = None,
    config: Any | None = None,
) -> None:
    """Bracket the start of a run. Snapshots the cumulative-USD + KG-entity
    baselines so the stop event can compute clean deltas."""
    _append(
        {
            "event": "start",
            "sessionId": session_id,
            "startedAt": started_at or datetime.now(UTC).isoformat(),
            "countries": list(countries),
            "provider": provider,
            "mode": mode,
            "maxHours": hours,
            "daemonPid": daemon_pid,
            "regionsReset": regions_reset,
            "usdAtStart": _cumulative_usd(config),
            "kgEntitiesAtStart": _kg_entity_count(),
        },
        config=config,
    )


def record_session_stop(
    session_id: str,
    *,
    signalled_pids: list[int],
    stopped_at: str | None = None,
    config: Any | None = None,
) -> None:
    """Bracket the end of a run with the closing USD + KG snapshots."""
    _append(
        {
            "event": "stop",
            "sessionId": session_id,
            "stoppedAt": stopped_at or datetime.now(UTC).isoformat(),
            "signalledPids": list(signalled_pids),
            "usdAtStop": _cumulative_usd(config),
            "kgEntitiesAtStop": _kg_entity_count(),
        },
        config=config,
    )


def record_session_heartbeat(
    session_id: str,
    *,
    cycle_count: int = 0,
    config: Any | None = None,
) -> None:
    """Write a lightweight heartbeat (Spec 3, Tier-1 item 3).

    Called by the conductor loop at each cycle. The reader auto-closes an open
    session whose last heartbeat is older than ``REOS_SWARM_SESSION_TTL_MIN``
    (default 60 min). A crashed daemon stops writing heartbeats → the cockpit
    shows ``crashClosed`` within at most TTL_MIN minutes, not forever."""
    _append(
        {
            "event": "heartbeat",
            "sessionId": session_id,
            "at": datetime.now(UTC).isoformat(),
            "cycleCount": cycle_count,
        },
        config=config,
    )


# ── reader (Monitor · History) ───────────────────────────────────────────────
def _session_ttl_min() -> int:
    """Env-controlled heartbeat TTL in minutes (default 60)."""
    try:
        return max(5, int(os.environ.get("REOS_SWARM_SESSION_TTL_MIN", str(_DEFAULT_SESSION_TTL_MIN))))
    except (TypeError, ValueError):
        return _DEFAULT_SESSION_TTL_MIN


def _parse_iso(value: Any) -> datetime | None:
    if not isinstance(value, str) or not value:
        return None
    try:
        dt = datetime.fromisoformat(value)
        return dt if dt.tzinfo else dt.replace(tzinfo=UTC)
    except ValueError:
        return None


def _read_events(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    out: list[dict[str, Any]] = []
    try:
        with path.open("r", encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if not line:
                    continue
                try:
                    out.append(json.loads(line))
                except json.JSONDecodeError:
                    continue
    except OSError:
        return []
    return out


def latest_open_session_id(config: Any | None = None) -> str | None:
    """The most-recently-started session that has no ``stop`` event yet — i.e.
    the run a ``stop`` should close. ``None`` when every session is already
    closed (or none exist)."""
    events = _read_events(_sessions_path(config))
    starts: dict[str, dict[str, Any]] = {}
    stopped: set[str] = set()
    order: list[str] = []
    for ev in events:
        sid = str(ev.get("sessionId") or "")
        if not sid:
            continue
        if ev.get("event") == "start":
            starts[sid] = ev
            if sid not in order:
                order.append(sid)
        elif ev.get("event") == "stop":
            stopped.add(sid)
    now = datetime.now(UTC)
    open_sids = [s for s in order if s not in stopped]
    if not open_sids:
        return None
    return max(open_sids, key=lambda s: _parse_iso(starts[s].get("startedAt")) or now)


def swarm_sessions(
    *, limit: int = 50, daemon_alive: bool = False, config: Any | None = None
) -> dict[str, Any]:
    """Past + active run sessions (newest first) with derived outcomes.

    Folds the append-only ``start``/``stop``/``heartbeat`` events by
    ``sessionId`` and joins the in-window cycle stream + budget snapshots.
    ``daemon_alive`` (passed by the route from the PID check) is applied only to
    the newest still-open session; sessions whose last heartbeat is older than
    ``REOS_SWARM_SESSION_TTL_MIN`` are auto-closed with ``crashClosed=true``.
    """
    cfg = config
    if cfg is None:
        try:
            from src.runtime.swarm.config import SwarmConfig

            cfg = SwarmConfig.from_env()
        except Exception:  # noqa: BLE001
            cfg = None

    events = _read_events(_sessions_path(cfg))
    starts: dict[str, dict[str, Any]] = {}
    stops: dict[str, dict[str, Any]] = {}
    heartbeats: dict[str, datetime] = {}  # sid → last heartbeat ts
    order: list[str] = []
    for ev in events:
        sid = str(ev.get("sessionId") or "")
        if not sid:
            continue
        if ev.get("event") == "start":
            starts[sid] = ev
            if sid not in order:
                order.append(sid)
        elif ev.get("event") == "stop":
            stops[sid] = ev
        elif ev.get("event") == "heartbeat":
            ts = _parse_iso(ev.get("at"))
            if ts is not None and (sid not in heartbeats or ts > heartbeats[sid]):
                heartbeats[sid] = ts

    # Cycle stream (read once, filter per session by its time window).
    cycles: list[dict[str, Any]] = []
    if cfg is not None:
        from src.runtime.swarm.insights import read_recent_cycles

        cycles = read_recent_cycles(cfg.telemetry_path, limit=100000)

    now = datetime.now(UTC)
    current_usd = _cumulative_usd(cfg)
    ttl = timedelta(minutes=_session_ttl_min())
    # Newest-first by start time.
    ordered_sids = sorted(
        order,
        key=lambda s: _parse_iso(starts[s].get("startedAt")) or now,
        reverse=True,
    )
    newest_open = next((s for s in ordered_sids if s not in stops), None)

    sessions: list[dict[str, Any]] = []
    for sid in ordered_sids[: max(0, int(limit))]:
        start = starts[sid]
        stop = stops.get(sid)
        started = _parse_iso(start.get("startedAt"))
        stopped = _parse_iso(stop.get("stoppedAt")) if stop else None
        window_end = stopped or now

        # Heartbeat-based auto-close: an open session whose last heartbeat is
        # older than TTL_MIN is marked crashClosed (the daemon stopped writing
        # heartbeats → it died). If no heartbeat has ever been written but the
        # session has started and is open, check against startedAt instead.
        crash_closed = False
        if stop is not None:
            status = "stopped"
        elif sid == newest_open and daemon_alive:
            status = "running"
        else:
            # Check heartbeat staleness for sessions not explicitly stopped.
            last_hb = heartbeats.get(sid)
            if last_hb is not None:
                if (now - last_hb) > ttl:
                    crash_closed = True
                    status = "ended"
                else:
                    status = "ended"  # no daemon, but heartbeats are fresh
            elif started is not None and (now - started) > ttl:
                crash_closed = True
                status = "ended"
            else:
                status = "ended"

        duration = (
            int((window_end - started).total_seconds()) if started is not None else None
        )

        # In-window cycle aggregation.
        n_cycles = desks_run = regions_covered = geo_enriched = 0
        for cyc in cycles:
            cyc_started = _parse_iso(cyc.get("startedAt"))
            if cyc_started is None or started is None:
                continue
            if cyc_started < started or cyc_started > window_end:
                continue
            n_cycles += 1
            desks_run += int(cyc.get("desksRun") or 0)
            regions_covered += int(cyc.get("cellsTotal") or 0)
            geo_enriched += int(cyc.get("geoEnriched") or 0)

        usd_at_start = float(start.get("usdAtStart") or 0.0)
        usd_at_stop = float(stop.get("usdAtStop")) if stop and stop.get("usdAtStop") is not None else current_usd
        usd_spent = round(max(0.0, usd_at_stop - usd_at_start), 4)

        kg_start = start.get("kgEntitiesAtStart")
        kg_stop = stop.get("kgEntitiesAtStop") if stop else _kg_entity_count()
        candidates_discovered: int | None = None
        if isinstance(kg_start, int) and isinstance(kg_stop, int):
            candidates_discovered = max(0, kg_stop - kg_start)

        sessions.append(
            {
                "sessionId": sid,
                "status": status,
                "crashClosed": crash_closed,
                "startedAt": start.get("startedAt"),
                "stoppedAt": stop.get("stoppedAt") if stop else None,
                "lastHeartbeatAt": heartbeats[sid].isoformat() if sid in heartbeats else None,
                "durationSeconds": duration,
                "countries": list(start.get("countries") or []),
                "provider": start.get("provider"),
                "mode": start.get("mode"),
                "maxHours": start.get("maxHours"),
                "daemonPid": start.get("daemonPid"),
                "regionsReset": start.get("regionsReset"),
                "cycles": n_cycles,
                "desksRun": desks_run,
                "regionsCovered": regions_covered,
                "geoEnriched": geo_enriched,
                "usdSpent": usd_spent,
                "candidatesDiscovered": candidates_discovered,
            }
        )

    return {"sessions": sessions, "count": len(sessions)}


__all__ = [
    "record_session_start",
    "record_session_stop",
    "record_session_heartbeat",
    "latest_open_session_id",
    "swarm_sessions",
]
