#!/usr/bin/env python
"""Complete + clean the cockpit-run KG candidates (operator Option B).

For every candidate from a cockpit run (``first_seen_run_ref`` starts with
``--run-prefix``) this:

  1. **country fix** — reverse-geocodes lat/lon → correct ``country_iso2`` (the
     write-back inherited the scenario default MY); also fills
     ``locality`` / ``region`` / ``formatted_address`` when missing.
  2. **Place Details** — for rows with a ``place_id`` but missing
     ``website`` / ``phone`` / ``rating`` / ``reviews_count``, fetches Google
     Place Details and fills them (only where Google actually has the data).
  3. **geo-enrich** — fills ``elevation_m`` / ``air_quality_aqi`` /
     ``solar_yearly_kwh`` / ``validated_address`` (Solar 404s in SE-Asia stay
     empty — no coverage, which is correct, not a bug).
  4. **prune** — DELETEs candidates whose ``land_relevance_score`` is below
     ``--prune-threshold`` (the non-asset noise: florists, retail, …).

Dry-run by default (reports what *would* change); pass ``--apply`` to write.
Idempotent: re-running only fills still-missing fields, and geocode results are
disk-cached. Progress is flushed so a background run can be monitored via tail.

Usage:
  python scripts/complete_and_clean_kg.py                      # dry-run
  python scripts/complete_and_clean_kg.py --apply              # complete + prune
  python scripts/complete_and_clean_kg.py --apply --no-prune   # complete only
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from dotenv import load_dotenv  # noqa: E402

load_dotenv(ROOT / ".env", override=False)

# Backfill is an explicit operator action — turn the Google enrichers ON for the
# duration (the live loop gates these; here we want them all firing).
for _flag in (
    "REOS_GOOGLE_PLACE_DETAILS_ENABLED",
    "REOS_GOOGLE_ELEVATION_ENABLED",
    "REOS_GOOGLE_AIR_QUALITY_ENABLED",
    "REOS_GOOGLE_SOLAR_ENABLED",
    "REOS_GOOGLE_ADDRESS_VALIDATION_ENABLED",
):
    os.environ[_flag] = "1"

from src.agentic_layer.maps_provider import GooglePlaceDetailsProvider  # noqa: E402
from src.agentic_layer.services.google_geo_enricher import GoogleGeoEnricher  # noqa: E402
from src.agentic_layer.services.google_geocode import GoogleReverseGeocoder  # noqa: E402
from src.agentic_layer.services.kg_store import get_default_kg_store  # noqa: E402

RUN_REF = "complete-clean"


def _empty(v) -> bool:
    return v is None or (isinstance(v, str) and not v.strip())


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Complete + clean cockpit-run KG candidates.")
    ap.add_argument("--apply", action="store_true", help="Write changes (default: dry-run).")
    ap.add_argument("--run-prefix", default="20260614T16", help="first_seen_run_ref prefix to target.")
    ap.add_argument("--prune-threshold", type=float, default=0.3, help="Delete rows with relevance below this.")
    ap.add_argument("--no-prune", action="store_true", help="Skip the quality prune step.")
    ap.add_argument("--limit", type=int, default=0, help="Process at most N candidates (0 = all).")
    args = ap.parse_args(argv)

    store = get_default_kg_store()
    geocoder = GoogleReverseGeocoder()
    enricher = GoogleGeoEnricher()
    details = GooglePlaceDetailsProvider()

    print(f"KG store: {type(store).__name__}", flush=True)
    print(f"geocoder available: {geocoder.available()} | geo-enrich available: {enricher.available()} "
          f"| place-details: {details.availability().status}", flush=True)
    print(f"mode: {'APPLY (writing)' if args.apply else 'DRY-RUN (no writes)'}\n", flush=True)

    ents = list(store.all_entities())
    targets = [e for e in ents if str(getattr(e, "first_seen_run_ref", "") or "").startswith(args.run_prefix)]
    if args.limit:
        targets = targets[: args.limit]
    print(f"targeting {len(targets)} candidates (run-prefix {args.run_prefix!r}) of {len(ents)} total\n", flush=True)

    stats = {
        "country_fixed": 0, "locality_filled": 0, "region_filled": 0,
        "contact_filled": 0, "geo_enriched": 0, "upserted": 0, "pruned": 0,
    }
    prune_ids: list[str] = []

    for i, e in enumerate(targets, 1):
        rel = getattr(e, "land_relevance_score", None)
        if not args.no_prune and rel is not None and float(rel) < args.prune_threshold:
            prune_ids.append(e.entity_id)
            continue  # will be deleted; don't waste enrichment calls on it

        update: dict = {}

        # 1) country + locality/region from coordinates
        if e.latitude is not None and e.longitude is not None and geocoder.available():
            rg = geocoder.resolve(float(e.latitude), float(e.longitude))
            if rg is not None:
                if rg.country_iso2 and rg.country_iso2 != e.country_iso2:
                    update["country_iso2"] = rg.country_iso2
                    stats["country_fixed"] += 1
                if rg.locality and _empty(e.locality):
                    update["locality"] = rg.locality
                    stats["locality_filled"] += 1
                if rg.region and _empty(e.region):
                    update["region"] = rg.region
                    stats["region_filled"] += 1
                if rg.formatted_address and _empty(e.formatted_address):
                    update["formatted_address"] = rg.formatted_address

        # 2) Place Details contact (only if something's missing + we have a place_id)
        if e.place_id and details.availability().status == "ready" and (
            _empty(e.website) or _empty(e.phone) or e.rating is None
        ):
            raw = details.get_place_details(e.place_id)
            if raw.get("status") == "ok":
                norm = details._normalize_details(raw.get("details", {}), max_reviews=0)
                filled = False
                if norm.get("website") and _empty(e.website):
                    update["website"] = norm["website"]
                    filled = True
                if norm.get("phone") and _empty(e.phone):
                    update["phone"] = norm["phone"]
                    filled = True
                if norm.get("rating") is not None and e.rating is None:
                    update["rating"] = norm["rating"]
                    filled = True
                if norm.get("reviews_count") is not None and e.reviews_count is None:
                    update["reviews_count"] = norm["reviews_count"]
                    filled = True
                if filled:
                    stats["contact_filled"] += 1

        # 3) geo-enrich (elevation / AQI / solar / validated_address)
        if enricher.available() and e.elevation_m is None:
            probe = e.model_copy(update=update) if update else e
            enriched = enricher.enrich_entity(probe)
            if enriched is not None:
                for f in ("elevation_m", "air_quality_aqi", "solar_yearly_kwh", "validated_address"):
                    val = getattr(enriched, f, None)
                    if val is not None and getattr(e, f, None) is None:
                        update[f] = val
                if any(k in update for k in ("elevation_m", "air_quality_aqi", "solar_yearly_kwh", "validated_address")):
                    stats["geo_enriched"] += 1

        if update:
            stats["upserted"] += 1
            if args.apply:
                store.upsert_entity(e.model_copy(update=update), run_ref=RUN_REF)

        if i % 25 == 0:
            print(f"  …{i}/{len(targets)} processed | upserts={stats['upserted']} "
                  f"country_fixed={stats['country_fixed']} contact={stats['contact_filled']} "
                  f"geo={stats['geo_enriched']} prune-queued={len(prune_ids)}", flush=True)

    # 4) prune the low-relevance noise
    if prune_ids and not args.no_prune:
        if args.apply:
            if hasattr(store, "_run"):  # Neo4j
                for eid in prune_ids:
                    store._run("MATCH (e:Entity {entity_id:$id}) DETACH DELETE e", {"id": eid}, write=True)
            elif hasattr(store, "_entities"):  # JSON fallback
                for eid in prune_ids:
                    store._entities.pop(eid, None)
                if hasattr(store, "_flush"):
                    store._flush()
        stats["pruned"] = len(prune_ids)

    print("\n=== SUMMARY ===", flush=True)
    print(f"  candidates targeted     : {len(targets)}", flush=True)
    print(f"  country_iso2 corrected  : {stats['country_fixed']}", flush=True)
    print(f"  locality filled         : {stats['locality_filled']}", flush=True)
    print(f"  region filled           : {stats['region_filled']}", flush=True)
    print(f"  contact (web/phone/rating) filled : {stats['contact_filled']}", flush=True)
    print(f"  geo-enriched (elev/AQI/solar/addr): {stats['geo_enriched']}", flush=True)
    print(f"  rows upserted           : {stats['upserted']}", flush=True)
    print(f"  pruned (relevance<{args.prune_threshold}) : {stats['pruned'] or len(prune_ids)}"
          f"{'' if args.apply else ' (would prune)'}", flush=True)
    print(f"\n{'APPLIED.' if args.apply else 'DRY-RUN — re-run with --apply to write.'}", flush=True)
    if hasattr(store, "close"):
        try:
            store.close()
        except Exception:
            pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
