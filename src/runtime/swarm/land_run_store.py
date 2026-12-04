"""Platform LandIntel — Land Discovery Run Store.

Persists and serves the full ``LandDiscoveryOrchestrator.to_result()`` output
so the cockpit API can surface portfolio, arbitrage, clusters, macro-regime,
and all 24-stage agent outputs across the UI.

Storage layout::

    data/runtime/swarm/land_runs/
        {run_ref}.json          ← full to_result() dict
        _index.jsonl            ← one-line-per-run index (newest-first on read)
        latest_{country}_{asset_class}.json  ← fast lookup for cockpit polling

All writes are fail-soft: a storage error MUST NOT abort a live swarm cycle.
All reads return empty/safe defaults when no data exists yet.
"""
from __future__ import annotations

import json
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from src.config.logger import get_logger

logger = get_logger("LandRunStore")

# ── Storage root ──────────────────────────────────────────────────────────────
import os

_STORE_DIR = Path(os.getenv("REOS_LAND_RUNS_DIR", "data/runtime/swarm/land_runs"))
_INDEX_PATH = _STORE_DIR / "_index.jsonl"


def _ensure_dir() -> Path:
    _STORE_DIR.mkdir(parents=True, exist_ok=True)
    return _STORE_DIR


# ── Write ─────────────────────────────────────────────────────────────────────

def write_land_run(run_ref: str, result: dict[str, Any]) -> None:
    """Persist a full land discovery run result.

    Writes the result JSON, updates the rolling index, and writes a
    ``latest_<country>_<asset_class>.json`` pointer for fast cockpit polling.
    All writes are fail-soft.
    """
    if not run_ref or not result:
        return
    try:
        store = _ensure_dir()
        # Full result
        run_path = store / f"{run_ref}.json"
        run_path.write_text(json.dumps(result, default=str), encoding="utf-8")

        # Rolling index entry (camelCase for the BFF surface)
        counts = result.get("counts", {})
        index_entry: dict[str, Any] = {
            "runRef": run_ref,
            "countryIso2": result.get("country_iso2", ""),
            "regionLabel": result.get("region_label", ""),
            "assetClass": result.get("asset_class", ""),
            "candidates": counts.get("candidates", 0),
            "activeCandidates": counts.get("active_candidates", 0),
            "clusters": counts.get("clusters", 0),
            "portfolioSites": counts.get("portfolio_sites", 0),
            "macroRegimeDemand": (result.get("macro_regime") or {}).get("demand_regime", "neutral"),
            "topArbitrageSpreadEur": _top_spread(result),
            "fastTrackEligibleCount": _fast_track_count(result),
            "stagesPassed": len([v for v in (result.get("stage_status") or {}).values() if v == "ok"]),
            "aborted": result.get("aborted", False),
            "timestamp": datetime.now(UTC).isoformat(),
        }
        with _INDEX_PATH.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(index_entry) + "\n")

        # Latest pointer per (country, asset_class)
        country = str(result.get("country_iso2") or "XX").upper()[:2]
        asset_cls = str(result.get("asset_class") or "unknown").replace(" ", "_")
        latest_path = store / f"latest_{country}_{asset_cls}.json"
        latest_path.write_text(json.dumps(index_entry, default=str), encoding="utf-8")

        logger.info(
            "LandRunStore: persisted run %s — %d candidates, %d portfolio sites, %d clusters.",
            run_ref, counts.get("candidates", 0),
            counts.get("portfolio_sites", 0), counts.get("clusters", 0),
        )
    except Exception as exc:  # noqa: BLE001 — never abort a run
        logger.warning("LandRunStore.write_land_run failed (run_ref=%s): %s", run_ref, exc)


# ── Read ──────────────────────────────────────────────────────────────────────

def read_land_run(run_ref: str) -> dict[str, Any] | None:
    """Return the full result dict for ``run_ref``, or None if not found."""
    try:
        path = _STORE_DIR / f"{run_ref}.json"
        if path.exists():
            return json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:
        logger.debug("LandRunStore.read_land_run(%s): %s", run_ref, exc)
    return None


def list_land_runs(*, limit: int = 50, country_iso2: str | None = None,
                   asset_class: str | None = None) -> list[dict[str, Any]]:
    """Return up to ``limit`` index entries, newest first, optionally filtered."""
    if not _INDEX_PATH.exists():
        return []
    rows: list[dict[str, Any]] = []
    try:
        with _INDEX_PATH.open("r", encoding="utf-8") as fh:
            for line in fh:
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
    if country_iso2:
        rows = [r for r in rows if r.get("countryIso2", "").upper() == country_iso2.upper()]
    if asset_class:
        rows = [r for r in rows if r.get("assetClass", "") == asset_class]
    return rows[: max(1, int(limit))]


def latest_land_run(country_iso2: str | None = None,
                    asset_class: str | None = None) -> dict[str, Any] | None:
    """Return the latest index entry (optionally scoped), or None."""
    runs = list_land_runs(limit=1, country_iso2=country_iso2, asset_class=asset_class)
    return runs[0] if runs else None


def land_runs_summary(*, limit: int = 20) -> dict[str, Any]:
    """Aggregate summary for the cockpit Report tab."""
    runs = list_land_runs(limit=limit)
    total_candidates = sum(r.get("candidates", 0) for r in runs)
    total_portfolio = sum(r.get("portfolioSites", 0) for r in runs)
    total_clusters = sum(r.get("clusters", 0) for r in runs)
    countries = list(dict.fromkeys(r.get("countryIso2", "") for r in runs if r.get("countryIso2")))
    best_spread = max((r.get("topArbitrageSpreadEur", 0) for r in runs), default=0)
    return {
        "totalRuns": len(runs),
        "totalCandidates": total_candidates,
        "totalPortfolioSites": total_portfolio,
        "totalClusters": total_clusters,
        "countriesCovered": countries,
        "bestArbitrageSpreadEur": best_spread,
        "recentRuns": runs[:10],
    }


# ── Helpers ───────────────────────────────────────────────────────────────────

def _top_spread(result: dict[str, Any]) -> float:
    """Return the highest arbitrage spread across all candidates."""
    try:
        candidates = result.get("land_candidates") or []
        spreads = [float(c.get("arbitrage_spread_eur") or 0) for c in candidates if c.get("arbitrage_spread_eur")]
        return round(max(spreads), 0) if spreads else 0.0
    except Exception:
        return 0.0


def _fast_track_count(result: dict[str, Any]) -> int:
    """Count candidates with fast_track_eligible=True."""
    try:
        candidates = result.get("land_candidates") or []
        return sum(1 for c in candidates if (c.get("fast_track_profile") or {}).get("fast_track_eligible"))
    except Exception:
        return 0


__all__ = [
    "write_land_run",
    "read_land_run",
    "list_land_runs",
    "latest_land_run",
    "land_runs_summary",
]
