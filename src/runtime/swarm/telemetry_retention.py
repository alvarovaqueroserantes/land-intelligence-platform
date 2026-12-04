"""Spec 3, Tier-1 — telemetry retention + daily rollup (item 4).

The conductor appends one ``SwarmCycleReport`` to ``swarm.jsonl`` per cycle.
Without retention, this grows unbounded — fine for a short run, unworkable for
24/7 operation. This module adds:

  * **Rotate** — when ``swarm.jsonl`` exceeds ``MaxLines`` (default 10,000),
    the file is archived to ``swarm_<ISO>.jsonl.gz`` and a fresh file starts.
  * **Daily rollup** — ``rollup_daily(day_iso)`` aggregates per-country /
    per-asset-class totals from the raw cycle stream into a small summary file
    at ``data/runtime/swarm/rollups/daily_<ISO>.json`` so insights aggregations
    are O(1) on the rollup rather than O(N) across the whole stream.

Both are **idempotent** and **fail-soft**: nothing here raises, and every
operation leaves the raw stream intact.
"""
from __future__ import annotations

import gzip
import json
import logging
import os
import shutil
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

_DEFAULT_MAX_LINES = 10_000
_ROLLUPS_DIRNAME = "rollups"


def _max_lines() -> int:
    try:
        return max(100, int(os.environ.get("REOS_TELEMETRY_MAX_LINES", str(_DEFAULT_MAX_LINES))))
    except (TypeError, ValueError):
        return _DEFAULT_MAX_LINES


def maybe_rotate(telemetry_path: Path) -> Path | None:
    """If ``telemetry_path`` exceeds ``REOS_TELEMETRY_MAX_LINES`` lines, archive
    it as ``swarm_<ISO>.jsonl.gz`` and truncate. Returns the archive path, or
    ``None`` if no rotation happened. Idempotent."""
    if not telemetry_path.is_file():
        return None
    try:
        lines = telemetry_path.read_text(encoding="utf-8").splitlines()
    except OSError:
        return None
    if len(lines) <= _max_lines():
        return None

    ts = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    archive = telemetry_path.parent / f"swarm_{ts}.jsonl.gz"
    try:
        with gzip.open(archive, "wt", encoding="utf-8") as out:
            for line in lines:
                out.write(line + "\n")
        # Write a fresh empty file (the conductor will append to it next cycle).
        telemetry_path.write_text("", encoding="utf-8")
        logger.info("Telemetry rotated: %s (%d lines archived → %s)", telemetry_path.name, len(lines), archive.name)
        # Optionally clean very old archives (>90 days).
        _clean_old_archives(telemetry_path.parent, keep_days=90)
        return archive
    except OSError as exc:
        logger.warning("Telemetry rotation failed: %s", exc)
        return None


def _clean_old_archives(parent: Path, keep_days: int = 90) -> None:
    cutoff = datetime.now(UTC) - timedelta(days=keep_days)
    for gz_path in parent.glob("swarm_*Z.jsonl.gz"):
        try:
            mtime = datetime.fromtimestamp(gz_path.stat().st_mtime, tz=UTC)
            if mtime < cutoff:
                gz_path.unlink(missing_ok=True)
                logger.debug("Removed old telemetry archive: %s", gz_path.name)
        except OSError:
            continue


def rollup_daily(telemetry_path: Path, *, day_iso: str | None = None) -> dict[str, Any] | None:
    """Aggregate the raw cycle stream into a per-(country, asset_class) daily
    summary file. Returns the rollup dict, or ``None`` when there's no data.

    Writes to ``data/runtime/swarm/rollups/daily_<ISO>.json``. Idempotent —
    re-running for the same day overwrites with the latest aggregation.
    """
    iso = day_iso or datetime.now(UTC).strftime("%Y-%m-%d")
    if not telemetry_path.is_file():
        return None

    cycles: list[dict[str, Any]] = []
    try:
        for line in telemetry_path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                cycles.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    except OSError:
        return None

    if not cycles:
        return None

    # Aggregate: country → asset_class → { desks, candidates, llm_calls, usd_spent }
    agg: dict[str, dict[str, dict[str, float]]] = {}
    window_start: str | None = None
    window_end: str | None = None

    for cyc in cycles:
        cyc_day = (cyc.get("startedAt") or "")[:10]
        if cyc_day != iso:
            continue
        if window_start is None or (cyc.get("startedAt") or "") < window_start:
            window_start = cyc.get("startedAt")
        if window_end is None or (cyc.get("startedAt") or "") > window_end:
            window_end = cyc.get("startedAt") or window_end

        country = str(cyc.get("countryIso2") or cyc.get("country") or "__")
        for report in cyc.get("reports", []) or []:
            ac = str(report.get("assetClass") or report.get("asset_class") or "__")
            key = agg.setdefault(country, {}).setdefault(ac, {
                "desksRun": 0, "candidatesTotal": 0, "llmCalls": 0, "usdSpent": 0.0, "cycles": 0,
            })
            key["desksRun"] += int(report.get("desksRun") or 0)
            key["candidatesTotal"] += int(report.get("candidatesTotal") or 0)
            key["llmCalls"] += int(report.get("llmCalls") or 0)
            key["usdSpent"] += float(report.get("usdSpent") or 0.0)
            key["cycles"] += 1

    if not agg:
        return None

    rollup = {
        "day": iso,
        "windowStart": window_start,
        "windowEnd": window_end,
        "cycleCount": len(cycles),
        "totals": {
            "llmCalls": sum(v.get("llmCalls", 0) for c in agg.values() for v in c.values()),
            "usdSpent": round(sum(v.get("usdSpent", 0.0) for c in agg.values() for v in c.values()), 4),
        },
        "byCountryAssetClass": agg,
    }

    # Persist.
    rollups_dir = telemetry_path.parent / _ROLLUPS_DIRNAME
    try:
        rollups_dir.mkdir(parents=True, exist_ok=True)
        (rollups_dir / f"daily_{iso}.json").write_text(json.dumps(rollup, indent=2), encoding="utf-8")
    except OSError as exc:
        logger.warning("Daily rollup write failed for %s: %s", iso, exc)

    return rollup


def latest_rollup(telemetry_path: Path) -> dict[str, Any] | None:
    """Return the most recent daily rollup, or None."""
    rollups_dir = telemetry_path.parent / _ROLLUPS_DIRNAME
    if not rollups_dir.is_dir():
        return None
    best: tuple[str, Path] | None = None
    for f in rollups_dir.glob("daily_*.json"):
        fname = f.name
        if fname > (best[0] if best else ""):
            best = (fname, f)
    if best is None:
        return None
    try:
        return json.loads(best[1].read_text(encoding="utf-8"))
    except Exception:
        return None


__all__ = ["maybe_rotate", "rollup_daily", "latest_rollup"]
