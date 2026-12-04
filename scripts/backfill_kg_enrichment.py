#!/usr/bin/env python
"""Backfill the cross-run KG with rich candidate fields + real localities.

The early swarm runs wrote thin KG entities (name/category/coords) with
locality="Unknown" and none of the discovery intelligence (capacity, scores,
reasoning, evidence, contact). This one-time backfill repairs the existing graph:

1. **Rich fields** — scan every run's ``approved_candidate_registry.json``, pick
   the latest record per entity (deterministic ``derive_entity_id``), and upsert
   the curated assessment fields via the same ``candidate_to_entity`` mapping the
   live write-back uses (which also reverse-geocodes a real locality/region).
2. **Geocode-only** — for KG entities with coordinates but no registry match and
   a missing/"Unknown" locality, reverse-geocode the coordinates directly.

Idempotent + cached (reverse-geocode results are disk-cached). Dry-run by
default; pass ``--apply`` to write. Reverse geocoding is force-enabled here (the
whole point) unless ``--no-geocode`` is given.

Usage:
  python scripts/backfill_kg_enrichment.py                 # dry-run, report only
  python scripts/backfill_kg_enrichment.py --apply         # write to the KG
  python scripts/backfill_kg_enrichment.py --apply --limit 50
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from dotenv import load_dotenv  # noqa: E402

load_dotenv(ROOT / ".env", override=False)

from src.agentic_layer.schemas.knowledge_graph import derive_entity_id  # noqa: E402
from src.agentic_layer.services import kg_candidate_writeback as wb  # noqa: E402

_UNKNOWN = {None, "", "unknown", "unknown location", "address not recorded"}


def _is_unknown(value: Any) -> bool:
    return str(value or "").strip().lower() in _UNKNOWN


def _build_registry_index(data_root: Path) -> dict[str, tuple[dict[str, Any], str]]:
    """entity_id -> (latest candidate dict, run_ref). Latest run dir wins."""
    index: dict[str, tuple[dict[str, Any], str]] = {}
    registries = sorted(data_root.glob("scenarios/**/04_agentic/approved_candidate_registry.json"))
    for path in registries:
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001
            continue
        run_ref = str(data.get("run_ref") or path.parent.parent.name)
        for cand in data.get("candidates") or []:
            if not isinstance(cand, dict):
                continue
            ident = cand.get("location_identity") if isinstance(cand.get("location_identity"), dict) else {}
            name = str(cand.get("company_name") or ident.get("company_name") or "").strip()
            country = str(
                cand.get("country_iso2") or ident.get("country_iso2") or cand.get("country") or "MY"
            ).strip()[:2].upper()
            if not name:
                continue
            eid = derive_entity_id(country_iso2=country, canonical_name=name)
            # sorted() ⇒ later (lexicographically larger, i.e. newer run-ref) wins.
            index[eid] = (cand, run_ref)
    return index


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--apply", action="store_true", help="Write to the KG (default: dry-run).")
    parser.add_argument("--limit", type=int, default=0, help="Cap entities processed (0 = all).")
    parser.add_argument("--no-geocode", action="store_true", help="Skip reverse geocoding.")
    args = parser.parse_args(argv)

    # Reverse geocoding makes paid API calls, so only enable it on a real --apply
    # (dry-run reports *eligible* entities without spending).
    geocode_on = args.apply and not args.no_geocode
    if geocode_on:
        os.environ["REOS_KG_REVERSE_GEOCODE"] = "1"

    from src.agentic_layer.services.kg_store import get_default_kg_store
    from src.config.settings import config

    store = get_default_kg_store()
    if not hasattr(store, "upsert_entity") or not hasattr(store, "all_entities"):
        print(f"KG store {type(store).__name__} lacks upsert/all_entities — nothing to do.")
        return 1

    data_root = config.Paths.BASE_DIR / "data"
    index = _build_registry_index(data_root)
    entities = store.all_entities()
    print(f"KG store: {type(store).__name__} | entities: {len(entities)} | "
          f"registry candidates indexed: {len(index)} | mode: {'APPLY' if args.apply else 'dry-run'}")

    counts = {"rich": 0, "geocode_only": 0, "skipped": 0, "errors": 0}
    processed = 0
    geocoder = wb._geocoder() if geocode_on else None

    for ent in entities:
        if args.limit and processed >= args.limit:
            break
        processed += 1
        try:
            match = index.get(ent.entity_id)
            geocode_eligible = (
                ent.latitude is not None and ent.longitude is not None and _is_unknown(ent.locality)
            )
            if match is not None:
                cand, run_ref = match
                enriched = wb.candidate_to_entity(cand, run_ref=run_ref)
                if enriched is None:
                    counts["skipped"] += 1
                    continue
                if args.apply:
                    store.upsert_entity(enriched, run_ref=f"backfill:{run_ref}")
                counts["rich"] += 1
            elif geocode_eligible and not args.no_geocode:
                # Dry-run: count the eligible entity without a paid API call.
                if geocoder is None:
                    counts["geocode_only"] += 1
                    continue
                rg = geocoder.resolve(ent.latitude, ent.longitude)
                if rg is None or not (rg.locality or rg.region):
                    counts["skipped"] += 1
                    continue
                patched = ent.model_copy(update={
                    "locality": rg.locality or ent.locality,
                    "region": rg.region or ent.region,
                    "formatted_address": rg.formatted_address or ent.formatted_address,
                    "place_id": rg.place_id or ent.place_id,
                })
                store.upsert_entity(patched, run_ref="backfill:geocode")
                counts["geocode_only"] += 1
            else:
                counts["skipped"] += 1
        except Exception as exc:  # noqa: BLE001
            counts["errors"] += 1
            print(f"  ! {ent.canonical_name!r}: {exc}")

    print(
        f"\n{'APPLIED' if args.apply else 'WOULD UPDATE'} — "
        f"rich(from registry)={counts['rich']}  geocode_only={counts['geocode_only']}  "
        f"skipped={counts['skipped']}  errors={counts['errors']}  (processed {processed})"
    )
    if not args.apply:
        print("Dry-run only. Re-run with --apply to write.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
