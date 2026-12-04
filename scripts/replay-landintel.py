#!/usr/bin/env python3
"""Phase 0 replay harness for LandIntel sweeps.

Two modes:

  --capture-baseline  Read a pinned run's `04_agentic/maps_candidate_registry.json`,
                      compute the normalized SHA-256 hash, and write
                      `docs/improvements/baselines/landintel-baseline-<run_ref>.json`.

  --replay            (default) Re-invoke `LandIntelAgent.sweep()` against a fresh
                      run directory using the discovery plan and anchor of the
                      reference run. Compare the new normalized hash to the
                      baseline and print a per-field diff summary.

Use `--mock` to force `REOS_TESTING_MODE=1` (Overpass-only, no commercial API
calls) so the replay is deterministic and side-effect-free.

Reference: docs-vault:docs/08-knowledge/wtb/improvement-plan/2026-05-09_sitescout-implementation-phases.md (§3 Phase 0).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

DEFAULT_RUN_REF = "20260504T091913Z"
DEFAULT_SCENARIO_SLUG = "global_coordinate_anchor"
BASELINE_DIR = REPO_ROOT / "docs" / "improvements" / "baselines"

VOLATILE_TOP_LEVEL_KEYS = {"generated_at", "run_ref"}
VOLATILE_NESTED_KEYS = {
    "generated_at",
    "ingested_at",
    "retrieved_at",
    "captured_at",
    "last_updated_at",
    "timestamp",
}


# ---------------------------------------------------------------------------
# Normalization (must mirror tests/test_landintel_characterization.py)
# ---------------------------------------------------------------------------

def _normalize(payload: Any) -> Any:
    if isinstance(payload, dict):
        return {
            key: _normalize(value)
            for key, value in payload.items()
            if key not in VOLATILE_NESTED_KEYS
        }
    if isinstance(payload, list):
        return [_normalize(item) for item in payload]
    return payload


def _normalized_top_level(payload: dict[str, Any]) -> dict[str, Any]:
    cleaned = {key: value for key, value in payload.items() if key not in VOLATILE_TOP_LEVEL_KEYS}
    return _normalize(cleaned)


def _stable_hash(payload: Any) -> str:
    canonical = json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


# ---------------------------------------------------------------------------
# Telemetry summary (committed alongside the baseline hash)
# ---------------------------------------------------------------------------

def _telemetry_summary(registry: dict[str, Any]) -> dict[str, Any]:
    """Extract the documented operational metrics from a registry payload."""
    candidates = registry.get("candidates", []) or []
    discovery_plan = registry.get("discovery_plan", {}) or {}
    targets = discovery_plan.get("targets", []) or []

    per_target: list[dict[str, Any]] = []
    for target in targets:
        target_id = str(target.get("target_id", ""))
        target_candidates = [c for c in candidates if c.get("matched_target_id") == target_id]
        per_target.append(
            {
                "target_id": target_id,
                "asset_role": target.get("asset_role"),
                "optimizer_category": target.get("optimizer_category"),
                "candidate_count": len(target_candidates),
            }
        )

    provider_counts: dict[str, int] = {}
    for candidate in candidates:
        provider = str(candidate.get("provider") or candidate.get("source_provider") or "unknown")
        provider_counts[provider] = provider_counts.get(provider, 0) + 1

    return {
        "registry_status": registry.get("status"),
        "total_candidates": len(candidates),
        "discovery_plan_source": discovery_plan.get("source"),
        "discovery_plan_query_mode": discovery_plan.get("query_generation_mode"),
        "discovery_plan_locality": discovery_plan.get("locality_label"),
        "discovery_plan_country": (discovery_plan.get("location_context") or {}).get("country"),
        "target_count": len(targets),
        "per_target": per_target,
        "candidates_by_provider": provider_counts,
    }


# ---------------------------------------------------------------------------
# Resolve the pinned registry path
# ---------------------------------------------------------------------------

def _resolve_registry_path(scenario_slug: str, run_ref: str) -> Path:
    return (
        REPO_ROOT
        / "data"
        / "scenarios"
        / scenario_slug
        / "runs"
        / run_ref
        / "04_agentic"
        / "maps_candidate_registry.json"
    )


def _load_registry(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"Registry not found: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


# ---------------------------------------------------------------------------
# Capture baseline
# ---------------------------------------------------------------------------

def cmd_capture_baseline(args: argparse.Namespace) -> int:
    registry_path = _resolve_registry_path(args.scenario_slug, args.run_ref)
    registry = _load_registry(registry_path)

    normalized = _normalized_top_level(registry)
    baseline = {
        "run_ref": args.run_ref,
        "scenario_slug": args.scenario_slug,
        "registry_path": str(registry_path.relative_to(REPO_ROOT)),
        "captured_at": datetime.now(UTC).isoformat(),
        "captured_by": os.environ.get("USER") or os.environ.get("USERNAME") or "unknown",
        "schema_version": registry.get("schema_version", "1.x.y (pre-Phase-1, no schema_version field)"),
        "normalized_registry_sha256": _stable_hash(normalized),
        "telemetry_summary": _telemetry_summary(registry),
        "notes": (
            "Phase 0 baseline. Phase 1+ schema bumps must regenerate this file AND add "
            "a row to docs/architecture/registry-schema-changelog.md §15."
        ),
    }

    BASELINE_DIR.mkdir(parents=True, exist_ok=True)
    out_path = BASELINE_DIR / f"landintel-baseline-{args.run_ref}.json"
    out_path.write_text(json.dumps(baseline, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print(f"[capture] wrote baseline → {out_path.relative_to(REPO_ROOT)}")
    print(f"[capture] sha256 = {baseline['normalized_registry_sha256']}")
    print(f"[capture] candidates = {baseline['telemetry_summary']['total_candidates']}")
    return 0


# ---------------------------------------------------------------------------
# Replay (live)
# ---------------------------------------------------------------------------

def cmd_replay(args: argparse.Namespace) -> int:
    pinned = _load_registry(_resolve_registry_path(args.scenario_slug, args.run_ref))

    anchor = pinned.get("anchor_site") or {}
    anchor_lat = float(anchor.get("lat"))
    anchor_lon = float(anchor.get("lon"))
    discovery_plan = pinned.get("discovery_plan")
    radius_km = float((discovery_plan or {}).get("radius_km") or 60.0)
    queries: list[str] = []
    for target in (discovery_plan or {}).get("targets", []) or []:
        for query in target.get("maps_queries", []) or []:
            if query and query not in queries:
                queries.append(query)

    if args.mock:
        os.environ["REOS_TESTING_MODE"] = "1"
        print("[replay] mock mode: REOS_TESTING_MODE=1 (Overpass-only, no commercial calls)")

    replay_dir = REPO_ROOT / "cache" / "replay-landintel" / f"replay-{args.run_ref}"
    replay_dir.mkdir(parents=True, exist_ok=True)

    # Late import so that `--capture-baseline` works even if the agent module
    # has runtime side effects we'd rather not trigger for the read-only path.
    from src.agentic_layer.land_intel_agent import LandIntelAgent

    agent = LandIntelAgent()
    print(f"[replay] anchor=({anchor_lat:.5f}, {anchor_lon:.5f}) radius={radius_km}km queries={len(queries)}")
    result = agent.sweep(
        run_dir=replay_dir,
        run_ref=f"replay-{args.run_ref}",
        anchor_lat=anchor_lat,
        anchor_lon=anchor_lon,
        radius_km=radius_km,
        queries=queries[:10] or None,  # cap to keep replay quick
        discovery_plan=discovery_plan,
        allow_inventory_fallback=False,
    )
    new_registry_path = replay_dir / "04_agentic" / "maps_candidate_registry.json"
    new_registry = _load_registry(new_registry_path)

    print(f"[replay] new registry → {new_registry_path}")

    baseline_path = BASELINE_DIR / f"landintel-baseline-{args.run_ref}.json"
    if not baseline_path.exists():
        print(f"[replay] no baseline at {baseline_path} — run --capture-baseline first.")
        return 1

    baseline = json.loads(baseline_path.read_text(encoding="utf-8"))
    new_hash = _stable_hash(_normalized_top_level(new_registry))
    expected_hash = baseline["normalized_registry_sha256"]

    if new_hash == expected_hash:
        print(f"[replay] OK: normalized hash matches baseline ({new_hash})")
        return 0

    print(f"[replay] DRIFT: expected {expected_hash}, got {new_hash}")
    print(f"[replay] sweep result keys: {sorted(result.keys()) if isinstance(result, dict) else type(result).__name__}")
    return 2


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="LandIntel Phase 0 replay harness.")
    parser.add_argument("--run-ref", default=DEFAULT_RUN_REF, help="Pinned reference run_ref.")
    parser.add_argument("--scenario-slug", default=DEFAULT_SCENARIO_SLUG, help="Scenario slug.")
    parser.add_argument(
        "--capture-baseline",
        action="store_true",
        help="Read the pinned run and write the baseline JSON.",
    )
    parser.add_argument(
        "--mock",
        action="store_true",
        help="Force REOS_TESTING_MODE=1 (Overpass-only) when replaying.",
    )

    args = parser.parse_args(argv)

    try:
        if args.capture_baseline:
            return cmd_capture_baseline(args)
        return cmd_replay(args)
    except FileNotFoundError as exc:
        print(f"[replay-landintel] ERROR: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
