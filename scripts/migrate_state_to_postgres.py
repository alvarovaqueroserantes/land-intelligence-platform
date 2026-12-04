#!/usr/bin/env python3
"""Consolidate scattered on-disk state into Postgres (Phase 1A, I-007).

The KG / capacity / memory / posterior / vector state currently lives in JSON
and SQLite files scattered under cache/ and data/. This tool gathers them into
the single Postgres instance so it becomes the source of truth.

Usage:
    python scripts/migrate_state_to_postgres.py            # dry-run (default)
    python scripts/migrate_state_to_postgres.py --apply    # write to Postgres

`--dry-run` works fully offline (discovers + counts). `--apply` requires a
reachable Postgres (REOS_POSTGRES_DSN / DATABASE_URL) and is idempotent — the
PostgresKGStore upserts are keyed on deterministic entity/edge ids, so re-runs
are safe. Each source is migrated independently; a failure in one is logged and
does not abort the others.
"""
from __future__ import annotations

import argparse
import glob
import json
import logging
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
logger = logging.getLogger("migrate_state")


# ── discovery (offline-safe) ──────────────────────────────────────────────────
def discover() -> dict[str, object]:
    kg_json = sorted(glob.glob(str(REPO_ROOT / "cache" / "kg_store" / "*.json")))
    sqlite_dbs = sorted(
        str(p) for p in REPO_ROOT.glob("cache/**/*.sqlite*")
    ) + sorted(str(p) for p in REPO_ROOT.glob("data/**/*.sqlite*"))
    run_dirs = sorted(glob.glob(str(REPO_ROOT / "data" / "scenarios" / "*" / "runs" / "*")))

    kg_counts = {}
    for path in kg_json:
        try:
            blob = json.loads(Path(path).read_text(encoding="utf-8"))
            kg_counts[path] = {
                "entities": len(blob.get("entities", {}) or {}),
                "edges": len(blob.get("edges", {}) or {}),
            }
        except Exception as exc:  # noqa: BLE001
            kg_counts[path] = {"error": str(exc)}

    return {
        "kg_json": kg_counts,
        "sqlite_dbs": sqlite_dbs,
        "run_dirs": len(run_dirs),
    }


# ── KG JSON → Postgres ────────────────────────────────────────────────────────
def migrate_kg(*, apply: bool) -> dict[str, int]:
    """Upsert every entity/edge from the JSON KG file(s) into PostgresKGStore."""
    stats = {"entities": 0, "edges": 0, "errors": 0}
    kg_files = sorted(glob.glob(str(REPO_ROOT / "cache" / "kg_store" / "*.json")))
    if not kg_files:
        logger.info("KG: no cache/kg_store/*.json found — nothing to migrate.")
        return stats

    if not apply:
        for path in kg_files:
            try:
                blob = json.loads(Path(path).read_text(encoding="utf-8"))
                stats["entities"] += len(blob.get("entities", {}) or {})
                stats["edges"] += len(blob.get("edges", {}) or {})
            except Exception:  # noqa: BLE001
                stats["errors"] += 1
        logger.info("KG (dry-run): would migrate %d entities / %d edges from %d file(s).",
                    stats["entities"], stats["edges"], len(kg_files))
        return stats

    # --apply path: requires a reachable Postgres.
    from src.runtime import db

    if not db.is_available():
        logger.error("KG: --apply needs a Postgres DSN (REOS_POSTGRES_DSN / DATABASE_URL).")
        return stats

    from src.agentic_layer.schemas.knowledge_graph import KGEdge, KGEntity
    from src.agentic_layer.services.kg_store_postgres import PostgresKGStore

    store = PostgresKGStore()
    if not store.is_ready():
        logger.error("KG: PostgresKGStore is not ready (schema/connection). Aborting KG migration.")
        return stats

    for path in kg_files:
        try:
            blob = json.loads(Path(path).read_text(encoding="utf-8"))
        except Exception as exc:  # noqa: BLE001
            logger.error("KG: cannot read %s: %s", path, exc)
            stats["errors"] += 1
            continue
        for raw in (blob.get("entities", {}) or {}).values():
            try:
                store.upsert_entity(KGEntity.model_validate(raw), run_ref="state_migration")
                stats["entities"] += 1
            except Exception as exc:  # noqa: BLE001
                logger.warning("KG: entity upsert failed: %s", exc)
                stats["errors"] += 1
        for raw in (blob.get("edges", {}) or {}).values():
            try:
                store.upsert_edge(KGEdge.model_validate(raw), run_ref="state_migration")
                stats["edges"] += 1
            except Exception as exc:  # noqa: BLE001
                logger.warning("KG: edge upsert failed: %s", exc)
                stats["errors"] += 1
    logger.info("KG: migrated %d entities / %d edges (%d errors).",
                stats["entities"], stats["edges"], stats["errors"])
    return stats


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Consolidate on-disk state into Postgres.")
    parser.add_argument("--apply", action="store_true", help="write to Postgres (default: dry-run)")
    args = parser.parse_args(argv)
    apply = bool(args.apply)

    logger.info("=== state discovery ===")
    for key, value in discover().items():
        logger.info("  %s: %s", key, value)

    logger.info("=== KG migration (%s) ===", "APPLY" if apply else "dry-run")
    migrate_kg(apply=apply)

    # SQLite stores (entity_capacity / memory / posteriors) + run artifacts are
    # discovered above; their Postgres adapters exist (memory_postgres, etc.).
    # Wire their --apply migration here once validated against a live Postgres.
    if apply:
        logger.info("Note: SQLite + run-artifact migration is staged for the next "
                    "increment (validate KG first against your Postgres).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
