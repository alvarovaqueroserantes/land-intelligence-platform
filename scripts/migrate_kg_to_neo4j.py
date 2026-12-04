#!/usr/bin/env python3
"""Migrate the JSON-on-disk Knowledge Graph into Neo4j (B0).

Reads the existing JSON `KGStore` (the ~581 entities / cross-run edges the
platform has accumulated) and `MERGE`s every entity + edge into a Neo4j
database via `Neo4jKGStore`. Idempotent — re-running only adds rows whose
`entity_id` / `edge_id` don't yet exist, and refreshes mutable fields. Safe to
run repeatedly.

Dry-run is the default: it loads the source, counts what would be written, and
verifies the Neo4j target is reachable, **without writing anything**. Pass
`--apply` to perform the migration.

Usage::

    # Dry-run (no writes): show counts + confirm Neo4j connectivity.
    python scripts/migrate_kg_to_neo4j.py

    # Apply the migration (reads NEO4J_URI/USERNAME/PASSWORD from env).
    python scripts/migrate_kg_to_neo4j.py --apply

    # Explicit source file + run-ref label.
    python scripts/migrate_kg_to_neo4j.py --apply \\
        --source cache/kg_store/v1.json --run-ref kg-migration-2026-06

The Neo4j credentials come from the environment (`NEO4J_URI`,
`NEO4J_USERNAME`, `NEO4J_PASSWORD`, optional `NEO4J_DATABASE`) exactly like the
runtime adapter. Make target: `make kg-neo4j-import` (dry-run) /
`make kg-neo4j-import APPLY=1`.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.agentic_layer.schemas.knowledge_graph import KGEdge, KGEntity  # noqa: E402
from src.agentic_layer.services.kg_store import KGStore  # noqa: E402
from src.agentic_layer.services.kg_store_neo4j import Neo4jKGStore  # noqa: E402


def _collect_edges(source: KGStore) -> list[KGEdge]:
    """Gather every edge in the source store, deduped by `edge_id`.

    `KGStore` has no public `all_edges()`, but every edge touches two entities
    that are both in `all_entities()`, so iterating each entity's edges and
    deduping by `edge_id` yields the complete edge set."""
    seen: set[str] = set()
    edges: list[KGEdge] = []
    for entity in source.all_entities():
        for edge in source.get_edges_for_entity(entity.entity_id):
            if edge.edge_id not in seen:
                seen.add(edge.edge_id)
                edges.append(edge)
    return edges


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Migrate the JSON KG into Neo4j.")
    parser.add_argument(
        "--source",
        type=Path,
        default=None,
        help="Path to the source JSON KG file (default: the configured KGStore path).",
    )
    parser.add_argument(
        "--apply",
        action="store_true",
        help="Perform the migration. Without this flag the script is a dry-run.",
    )
    parser.add_argument(
        "--run-ref",
        default="kg-migration",
        help="run_ref label stamped on migrated rows (default: kg-migration).",
    )
    args = parser.parse_args(argv)

    # ── Source ────────────────────────────────────────────────────────
    source = KGStore(store_path=args.source) if args.source else KGStore()
    entities: list[KGEntity] = source.all_entities()
    edges: list[KGEdge] = _collect_edges(source)
    print(f"Source JSON KG: {len(entities)} entities, {len(edges)} edges")
    print(f"  store_index_hash: {source.store_index_hash()}")

    # ── Target ────────────────────────────────────────────────────────
    target = Neo4jKGStore()
    if not target.is_ready():
        print(
            "\nNeo4j target NOT ready — set NEO4J_URI / NEO4J_USERNAME / "
            "NEO4J_PASSWORD (AuraDB) and ensure the database is reachable.",
            file=sys.stderr,
        )
        # Dry-run without a target still succeeds (it reported source counts);
        # an --apply with no target is an error.
        return 1 if args.apply else 0

    print(
        f"Neo4j target ready (existing: {target.entity_count()} entities, "
        f"{target.edge_count()} edges)."
    )

    if not args.apply:
        print(
            f"\nDRY-RUN — would MERGE {len(entities)} entities + {len(edges)} edges "
            "into Neo4j. Re-run with --apply to write."
        )
        target.close()
        return 0

    # ── Apply ─────────────────────────────────────────────────────────
    print(f"\nApplying migration (run_ref={args.run_ref!r}) …")
    for i, entity in enumerate(entities, 1):
        target.upsert_entity(entity, run_ref=args.run_ref)
        if i % 100 == 0:
            print(f"  … {i}/{len(entities)} entities")
    for i, edge in enumerate(edges, 1):
        target.upsert_edge(edge, run_ref=args.run_ref)
        if i % 100 == 0:
            print(f"  … {i}/{len(edges)} edges")

    print(f"\nDone. Neo4j now holds {target.entity_count()} entities, {target.edge_count()} edges.")
    print(f"  store_index_hash: {target.store_index_hash()}")
    target.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
