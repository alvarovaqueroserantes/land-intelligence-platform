"""Autonomous Land Swarm — telemetry reader (P4).

Reads the ``swarm.jsonl`` sidecar the conductor appends one ``SwarmCycleReport``
to per cycle, and returns the most-recent cycles (newest first) for the cockpit
"Swarm Insights" panel + the FastAPI ``/api/v1/swarm/insights`` endpoint.

Pure read, defensive: a missing file yields an empty list; a corrupt line is
skipped rather than crashing the surface.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from src.runtime.swarm.config import SwarmConfig


def read_recent_cycles(path: Path, *, limit: int = 50) -> list[dict[str, Any]]:
    """Return up to ``limit`` most-recent cycle reports (newest first)."""
    if not path.exists():
        return []
    rows: list[dict[str, Any]] = []
    try:
        with path.open("r", encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if not line:
                    continue
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError:
                    continue
    except OSError:
        return []
    rows.reverse()  # newest first
    return rows[: max(0, int(limit))]


def swarm_insights(*, limit: int = 50, config: SwarmConfig | None = None) -> dict[str, Any]:
    """Assemble the Swarm Insights payload for the API/cockpit.

    Surfaces config posture (enabled/mode/asset classes) alongside recent cycles
    so the panel can render "the swarm is OFF / shadow / running" without a
    second call.

    Posture is read from the *latest cycle* (what's actually running), not the
    API process's env. The cockpit API server is normally started without the
    swarm env (no mode/asset classes), so reading cfg alone made a live daemon
    render as "shadow / OFF". We fall back to cfg only when no cycle exists yet.
    """
    cfg = config or SwarmConfig.from_env()
    cycles = read_recent_cycles(cfg.telemetry_path, limit=limit)
    latest = cycles[0] if cycles else None

    last = latest or {}
    eff_enabled = bool(last.get("enabled", cfg.enabled))
    eff_mode = str(last.get("mode") or cfg.mode.value)
    cycle_asset_classes = list(
        dict.fromkeys(
            str(r.get("assetClass"))
            for r in (last.get("reports") or [])
            if r.get("assetClass")
        )
    )
    eff_asset_classes = cycle_asset_classes or list(cfg.asset_classes)
    return {
        "enabled": eff_enabled,
        "mode": eff_mode,
        "assetClasses": eff_asset_classes,
        "countryIso2": cfg.country_iso2,
        "dailyBudgetUnits": cfg.daily_budget_units,
        "intervalSeconds": cfg.interval_seconds,
        "cycleCount": len(cycles),
        "latest": latest,
        "cycles": cycles,
    }


__all__ = ["read_recent_cycles", "swarm_insights"]
