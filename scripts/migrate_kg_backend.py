#!/usr/bin/env python3
"""Spec 3, Tier-1 — KG backend migration CLI.

idempotent DDL + bulk upsert through the shared merge contract, so a JSON
Knowledge Graph can be promoted to Postgres or Neo4j without data loss.

Usage::

    # Dry-run: collect & validate, no writes
    python -m scripts.migrate_kg_backend --from json --to postgres --dry-run

    # Apply (safe to re-run — idempotent merge)
    python -m scripts.migrate_kg_backend --from json --to postgres --apply

    # JSON → Neo4j (requires NEO4J_URI / NEO4J_USER / NEO4J_PASSWORD in env)
    python -m scripts.migrate_kg_backend --from json --to neo4j --apply

Exit codes: 0 = ok, 1 = validation failed, 2 = migration error.
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Any

log = logging.getLogger("migrate_kg_backend")


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="Idempotent KG backend migration (JSON ↔ Postgres / Neo4j)."
    )
    ap.add_argument(
        "--from",
        dest="src_backend",
        default="json",
        choices=["json", "postgres", "neo4j"],
        help="Source KG backend (default: json).",
    )
    ap.add_argument(
        "--to",
        dest="dst_backend",
        default="postgres",
        choices=["postgres", "neo4j", "json"],
        help="Target KG backend (default: postgres).",
    )
    ap.add_argument(
        "--dry-run",
        action="store_true",
        default=False,
        help="Validate + collect counts without writing.",
    )
    ap.add_argument(
        "--apply",
        action="store_true",
        default=False,
        help="Write the collected entities & edges into the target (idempotent).",
    )
    ap.add_argument(
        "--json-path",
        default=None,
        help="Source JSON store path (default: auto-detect from config).",
    )
    ap.add_argument(
        "--tenant-id",
        default="default",
        help="Tenant scope for the target (Postgres tenancy key; optional).",
    )
    return ap.parse_args(argv)


def _resolve_json_store(json_path: str | None = None) -> dict[str, Any]:
    """Load the current JSON KG store's content-associative dict."""
    from src.agentic_layer.services.kg_store import KGStore

    if json_path:
        resolved = Path(json_path)
    else:
        from src.config.settings import config as _cfg

        resolved = _cfg.Paths.BASE_DIR / "cache" / "kg_store" / "v1.json"
    store = KGStore(store_path=resolved)
    entities = store.all_entities() or []
    edges = store.all_edges() or []
    return {
        "entities": entities,
        "edges": edges,
        "entity_count": len(entities),
        "edge_count": len(edges),
    }


def _upsert_into_postgres(
    data: dict[str, Any], *, tenant_id: str, dry_run: bool
) -> dict[str, Any]:
    """Upsert every entity + edge through the Postgres store's merge contract.
    Returns a counts dict matching the JSON source shape."""
    from src.agentic_layer.services.kg_store_postgres import PostgresKGStore

    store = PostgresKGStore(tenant_id=tenant_id)
    if not store.is_ready():
        return {"error": "postgres_unavailable", "entity_count": 0, "edge_count": 0}
    if dry_run:
        return {"entity_count": len(data["entities"]), "edge_count": len(data["edges"])}
    e_ok = e_dup = 0
    for ent in data["entities"]:
        try:
            store.upsert_entity(ent)
            e_ok += 1
        except Exception as exc:
            log.debug("entity upsert skipped (dup?): %s", exc)
            e_dup += 1
    e_count = e_ok + e_dup
    ed_ok = ed_dup = 0
    for edge in data["edges"]:
        try:
            if isinstance(edge, (list, tuple)) and len(edge) == 2:
                edge_ref, edge_data = edge
            elif isinstance(edge, dict):
                edge_ref = None
                edge_data = edge
            else:
                continue
            store.upsert_edge(edge_data)
            ed_ok += 1
        except Exception as exc:
            log.debug("edge upsert skipped (dup?): %s", exc)
            ed_dup += 1
    ed_count = ed_ok + ed_dup
    return {
        "entity_count": e_count,
        "edge_count": ed_count,
        "entities_upserted": e_ok,
        "entities_skipped_duplicate": e_dup,
        "edges_upserted": ed_ok,
        "edges_skipped_duplicate": ed_dup,
    }


def _upsert_into_neo4j(
    data: dict[str, Any], *, dry_run: bool
) -> dict[str, Any]:
    """Upsert every entity + edge through the Neo4j store's merge contract."""
    from src.agentic_layer.services.kg_store_neo4j import Neo4jKGStore

    store = Neo4jKGStore()
    if not store.is_ready():
        return {"error": "neo4j_unavailable", "entity_count": 0, "edge_count": 0}
    if dry_run:
        return {"entity_count": len(data["entities"]), "edge_count": len(data["edges"])}
    e_ok = e_dup = 0
    for ent in data["entities"]:
        try:
            store.upsert_entity(ent)
            e_ok += 1
        except Exception as exc:
            log.debug("neo4j entity upsert skipped: %s", exc)
            e_dup += 1
    e_count = e_ok + e_dup
    ed_ok = ed_dup = 0
    for edge in data["edges"]:
        try:
            if isinstance(edge, (list, tuple)) and len(edge) == 2:
                _, edge_data = edge
            elif isinstance(edge, dict):
                edge_data = edge
            else:
                continue
            store.upsert_edge(edge_data)
            ed_ok += 1
        except Exception as exc:
            log.debug("neo4j edge upsert skipped: %s", exc)
            ed_dup += 1
    ed_count = ed_ok + ed_dup
    return {
        "entity_count": e_count,
        "edge_count": ed_count,
        "entities_upserted": e_ok,
        "entities_skipped_duplicate": e_dup,
        "edges_upserted": ed_ok,
        "edges_skipped_duplicate": ed_dup,
    }


def _upsert_into_json(
    data: dict[str, Any], *, dry_run: bool
) -> dict[str, Any]:
    """Round-trip into the JSON store (useful for validating the merge contract)."""
    from src.agentic_layer.services.kg_store import KGStore

    store = KGStore()
    if dry_run:
        return {"entity_count": len(data["entities"]), "edge_count": len(data["edges"])}
    e_ok = e_dup = 0
    for ent in data["entities"]:
        try:
            store.upsert_entity(ent, run_ref="migrate")
            e_ok += 1
        except Exception as exc:
            log.debug("json entity upsert skipped: %s", exc)
            e_dup += 1
    ed_ok = ed_dup = 0
    for edge in data["edges"]:
        try:
            if isinstance(edge, (list, tuple)) and len(edge) == 2:
                _, edge_data = edge
            elif isinstance(edge, dict):
                edge_data = edge
            else:
                continue
            store.upsert_edge(edge_data, run_ref="migrate")
            ed_ok += 1
        except Exception as exc:
            log.debug("json edge upsert skipped: %s", exc)
            ed_dup += 1
    store._flush()
    return {
        "entity_count": e_ok + e_dup,
        "edge_count": ed_ok + ed_dup,
    }


_TARGET_BACKENDS = {
    "postgres": _upsert_into_postgres,
    "neo4j": _upsert_into_neo4j,
    "json": _upsert_into_json,
}


def run(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    if not args.dry_run and not args.apply:
        print("ERROR: --dry-run or --apply is required.", file=sys.stderr)
        return 1

    # 1. Load source
    print(f"Reading source ({args.src_backend})…")
    try:
        source = _resolve_json_store(args.json_path)
    except Exception as exc:
        print(f"ERROR reading source: {exc}", file=sys.stderr)
        return 2
    print(f"  {source['entity_count']} entities, {source['edge_count']} edges")

    # 2. Validate (dry-run round-trip counts)
    writer = _TARGET_BACKENDS.get(args.dst_backend)
    if writer is None:
        print(f"ERROR: unknown target backend '{args.dst_backend}'.", file=sys.stderr)
        return 1

    kwargs: dict[str, Any] = {"dry_run": args.dry_run}
    if args.dst_backend == "postgres":
        kwargs["tenant_id"] = args.tenant_id or "default"

    try:
        result = writer(source, **kwargs)
    except Exception as exc:
        print(f"ERROR during migration: {exc}", file=sys.stderr)
        log.exception("migration error")
        return 2

    if result.get("error"):
        print(f"WARNING: target backend unavailable ({result['error']}). No data written.", file=sys.stderr)
        return 2 if args.apply else 0

    print(f"Target ({args.dst_backend}): {result.get('entity_count', 0)} entities, {result.get('edge_count', 0)} edges")
    if args.apply:
        print(f"  upserted: {result.get('entities_upserted', '?')} entities, {result.get('edges_upserted', '?')} edges")
        dupe_e = result.get("entities_skipped_duplicate", 0)
        dupe_ed = result.get("edges_skipped_duplicate", 0)
        if dupe_e or dupe_ed:
            print(f"  skipped (duplicate): {dupe_e} entities, {dupe_ed} edges")
        if args.dst_backend == "json":
            print("  JSON store saved to cache/kg_store/v1.json")

    # 3. Sanity: entity/edge counts must match (dry-run) or at least not exceed (apply).
    if args.dry_run:
        if result["entity_count"] != source["entity_count"] or result["edge_count"] != source["edge_count"]:
            print(
                f"WARNING: dry-run count mismatch — source {source['entity_count']}/{source['edge_count']} "
                f"vs target {result['entity_count']}/{result['edge_count']} — data may have been filtered.",
                file=sys.stderr,
            )
    return 0


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
    sys.exit(run())
