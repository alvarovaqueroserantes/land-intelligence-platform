"""Cell-level idempotency ledger for the LandIntel discovery DAG (Tier-1.4).

The autonomous swarm walks ``(asset_class × H3 region cell)`` territory on a
cadence. Without a guard, a crash-and-restart — or two overlapping cycles —
re-runs cells that already completed *today*, burning budget on duplicate work.

This ledger stamps a deterministic ``run_ref`` per ``(asset_class, h3_cell,
utc_day)`` and records a tiny marker when that cell finishes. A subsequent run of
the same cell on the same UTC day reads the marker and skips, returning the
recorded result summary instead of re-discovering.

Storage is a small per-day JSON file (``cells_done_<YYYY-MM-DD>.json``) under the
swarm runtime dir, written atomically and read defensively (a missing/corrupt
file means "nothing done", never an error). Concurrency-safe: the read-modify-
write is serialised under a process lock + atomic ``os.replace`` so two parallel
regions can't both mark / both miss the same cell.

Determinism: the cell key is a stable hash of the normalised
``(country, asset_class, h3_cell|lat,lon, day)`` tuple, so the same cell on the
same day always maps to the same ``run_ref`` — independent of wall-clock time.
"""
from __future__ import annotations

import hashlib
import json
import os
import threading
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from src.config.logger import get_logger

logger = get_logger("Swarm.CellLedger")

_LOCK = threading.RLock()


def _utc_day() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%d")


def _default_state_dir() -> Path:
    try:
        from src.config.settings import config

        return config.Paths.BASE_DIR / "data" / "runtime" / "swarm" / "cells"
    except Exception:  # noqa: BLE001 — never let path resolution break a run
        return Path("data/runtime/swarm/cells")


def cell_key(
    *,
    country_iso2: str,
    asset_class: str,
    h3_cell: str | None = None,
    latitude: float | None = None,
    longitude: float | None = None,
    day: str | None = None,
) -> str:
    """Stable cell identity for one (country, asset_class, location, day).

    Prefers the H3 cell when present (the swarm's natural territory unit); falls
    back to rounded lat/lon so a cell without an H3 index is still deterministic.
    """
    loc = (h3_cell or "").strip()
    if not loc and latitude is not None and longitude is not None:
        try:
            loc = f"{float(latitude):.4f},{float(longitude):.4f}"
        except (TypeError, ValueError):
            loc = ""
    parts = "::".join(
        [
            (country_iso2 or "").strip().upper(),
            (asset_class or "").strip().lower(),
            loc,
            (day or _utc_day()),
        ]
    )
    return hashlib.sha256(parts.encode("utf-8")).hexdigest()[:24]


def deterministic_run_ref(
    *,
    country_iso2: str,
    asset_class: str,
    h3_cell: str | None = None,
    latitude: float | None = None,
    longitude: float | None = None,
    day: str | None = None,
) -> str:
    """A deterministic ``run_ref`` for a cell+day (``cell-<day>-<key12>``).

    Two runs of the same cell on the same UTC day produce the *same* run_ref, so
    downstream markers (voids, sessions, KG) collapse onto one logical run."""
    d = day or _utc_day()
    key = cell_key(
        country_iso2=country_iso2,
        asset_class=asset_class,
        h3_cell=h3_cell,
        latitude=latitude,
        longitude=longitude,
        day=d,
    )
    return f"cell-{d}-{key[:12]}"


def _ledger_path(state_dir: Path | None, day: str | None = None) -> Path:
    base = Path(state_dir) if state_dir is not None else _default_state_dir()
    return base / f"cells_done_{day or _utc_day()}.json"


def _read_ledger(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except Exception as exc:  # noqa: BLE001 — corrupt ledger ⇒ treat as empty
        logger.debug("Cell ledger unreadable (%s) — treating as empty.", exc)
        return {}


# Default lifetime of an in-progress claim. A worker that crashes mid-run leaves
# a stale ``claimed`` marker; after this TTL another worker may reclaim the cell,
# so a crash can never wedge a cell for the rest of the UTC day.
_CLAIM_TTL_SECONDS = 1800


def _parse_iso(value: Any) -> datetime | None:
    if not isinstance(value, str) or not value:
        return None
    try:
        return datetime.fromisoformat(value)
    except ValueError:
        return None


def get_completed(key: str, *, state_dir: Path | None = None) -> dict[str, Any] | None:
    """Return the recorded marker for ``key`` if the cell *finished* today, else None.

    An in-progress ``claimed`` marker is deliberately treated as "not completed"
    (returns None) — it records that a peer is mid-run, not a usable result.
    """
    with _LOCK:
        ledger = _read_ledger(_ledger_path(state_dir))
        entry = ledger.get(key)
        if not isinstance(entry, dict):
            return None
        if entry.get("status") == "claimed":
            return None
        return entry


def try_claim(
    key: str, *, state_dir: Path | None = None, ttl_seconds: float = _CLAIM_TTL_SECONDS
) -> bool:
    """Atomically claim a cell for execution. Returns True iff the caller won.

    Closes the check-then-act (TOCTOU) gap between :func:`get_completed` and
    :func:`mark_completed`: two concurrent runs of the *same* cell can no longer
    both observe "not done" and both execute. The whole read-decide-write is one
    critical section under ``_LOCK`` + atomic ``os.replace``.

    Returns ``False`` when the cell is already ``completed`` today, or is actively
    ``claimed`` by another worker within ``ttl_seconds`` (a stale claim past the
    TTL — e.g. a crashed worker — is reclaimable). Fail-soft: on any storage
    error the claim is *granted* (True) so a ledger fault degrades to at-least-once
    execution rather than silently blocking discovery.
    """
    now = datetime.now(UTC)
    path = _ledger_path(state_dir)
    with _LOCK:
        ledger = _read_ledger(path)
        entry = ledger.get(key)
        if isinstance(entry, dict):
            status = entry.get("status")
            if status != "claimed":
                # completed today (new markers set status="completed"; legacy
                # markers have no status but a marked_at) → don't re-run.
                return False
            claimed_at = _parse_iso(entry.get("claimed_at"))
            if claimed_at is not None and (now - claimed_at).total_seconds() < ttl_seconds:
                return False  # a peer is actively running this cell
            # else: stale claim → fall through and reclaim it
        ledger[key] = {"status": "claimed", "claimed_at": now.isoformat()}
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_suffix(".json.tmp")
            tmp.write_text(json.dumps(ledger, indent=2), encoding="utf-8")
            os.replace(tmp, path)
        except OSError as exc:
            logger.warning("Could not persist cell claim for %s: %s", key, exc)
        return True


def mark_completed(
    key: str,
    marker: dict[str, Any],
    *,
    state_dir: Path | None = None,
) -> None:
    """Record that the cell ``key`` finished today. Atomic + fail-soft.

    A write failure is logged, never raised — failing to stamp the marker must
    not abort a completed discovery run (worst case: a duplicate run later)."""
    path = _ledger_path(state_dir)
    with _LOCK:
        ledger = _read_ledger(path)
        ledger[key] = {
            **marker,
            "status": "completed",
            "marked_at": datetime.now(UTC).isoformat(),
        }
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_suffix(".json.tmp")
            tmp.write_text(json.dumps(ledger, indent=2), encoding="utf-8")
            os.replace(tmp, path)
        except OSError as exc:
            logger.warning("Could not persist cell-done ledger for %s: %s", key, exc)


def reset(*, state_dir: Path | None = None, day: str | None = None) -> None:
    """Test helper: delete today's (or ``day``'s) ledger file."""
    path = _ledger_path(state_dir, day=day)
    try:
        path.unlink(missing_ok=True)
    except OSError:
        pass


__all__ = [
    "cell_key",
    "deterministic_run_ref",
    "get_completed",
    "mark_completed",
    "reset",
    "try_claim",
]
