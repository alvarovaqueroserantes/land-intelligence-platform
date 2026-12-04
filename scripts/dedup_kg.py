#!/usr/bin/env python
"""De-duplicate the cross-run Knowledge Graph.

Some facilities appear under two ``entity_id``s because the country component of
the deterministic id was malformed in older data (e.g. ``"CountryA"[:2] == "MA"``
seed rows coexisting with the proper ``"MY"`` rows). Same facility, two nodes.

This collapses each duplicate group — **same normalized name + coordinates
within ~110 m** — to its single richest row (the one with the most populated
fields; a present ``land_relevance_score`` breaks ties) and DETACH-DELETEs the
rest. Conservative by construction: it only merges rows that share an exact name
*and* are co-located, so distinct facilities are never collapsed.

Dry-run by default; ``--apply`` writes.

Usage:
  python scripts/dedup_kg.py            # report duplicate groups, no writes
  python scripts/dedup_kg.py --apply    # delete the redundant rows
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from dotenv import load_dotenv  # noqa: E402

load_dotenv(ROOT / ".env", override=False)

from src.agentic_layer.services.kg_store import get_default_kg_store  # noqa: E402

_RICH_FIELDS = (
    "land_relevance_score", "confidence_score", "estimated_gdv",
    "valuation_citation", "assessment_summary", "website", "phone", "rating",
    "reviews_count", "elevation_m", "air_quality_aqi", "validated_address",
    "locality", "region", "formatted_address", "place_id", "industry_label",
)


def _populated(entity) -> int:
    n = 0
    for f in _RICH_FIELDS:
        v = getattr(entity, f, None)
        if v not in (None, "", [], {}):
            n += 1
    return n


def _score(entity) -> tuple[int, int]:
    """Higher is better: (has a relevance score, count of populated fields)."""
    has_rel = 1 if getattr(entity, "land_relevance_score", None) is not None else 0
    return (has_rel, _populated(entity))


def _key(entity):
    name = str(getattr(entity, "canonical_name", "") or "").strip().lower()
    lat = getattr(entity, "latitude", None)
    lon = getattr(entity, "longitude", None)
    if not name or lat is None or lon is None:
        return None  # un-groupable (kept as-is)
    return (name, round(float(lat), 3), round(float(lon), 3))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="De-duplicate the cross-run KG.")
    ap.add_argument("--apply", action="store_true", help="Delete redundant rows (default: dry-run).")
    args = ap.parse_args(argv)

    store = get_default_kg_store()
    ents = list(store.all_entities())
    print(f"KG store: {type(store).__name__} | total rows: {len(ents)}", flush=True)

    groups: dict[tuple, list] = {}
    for e in ents:
        k = _key(e)
        if k is not None:
            groups.setdefault(k, []).append(e)

    dup_groups = {k: g for k, g in groups.items() if len(g) > 1}
    to_delete: list = []
    for g in dup_groups.values():
        keep = max(g, key=_score)
        for e in g:
            if e.entity_id != keep.entity_id:
                to_delete.append((e, keep))

    print(f"duplicate facilities (same name + ~110m): {len(dup_groups)}", flush=True)
    print(f"redundant rows to delete: {len(to_delete)}\n", flush=True)
    for e, keep in to_delete[:8]:
        print(
            f"  DELETE id={e.entity_id[:8]} country={getattr(e,'country_iso2',None)} "
            f"fields={_populated(e)}  →  KEEP id={keep.entity_id[:8]} "
            f"country={getattr(keep,'country_iso2',None)} fields={_populated(keep)}  "
            f"('{str(getattr(e,'canonical_name',''))[:30]}')",
            flush=True,
        )
    if len(to_delete) > 8:
        print(f"  … and {len(to_delete) - 8} more", flush=True)

    if args.apply and to_delete:
        deleted = 0
        if hasattr(store, "_run"):  # Neo4j
            for e, _keep in to_delete:
                store._run("MATCH (e:Entity {entity_id:$id}) DETACH DELETE e", {"id": e.entity_id}, write=True)
                deleted += 1
        elif hasattr(store, "_entities"):  # JSON fallback
            for e, _keep in to_delete:
                store._entities.pop(e.entity_id, None)
                deleted += 1
            if hasattr(store, "_flush"):
                store._flush()
        print(f"\nDELETED {deleted} redundant rows.", flush=True)
    else:
        print(f"\n{'Nothing to delete.' if not to_delete else 'DRY-RUN — re-run with --apply to delete.'}", flush=True)

    if hasattr(store, "close"):
        try:
            store.close()
        except Exception:
            pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
