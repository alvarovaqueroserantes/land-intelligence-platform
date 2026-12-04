#!/usr/bin/env python
"""Re-qualify the "thin" cross-run KG candidates WITHOUT re-running discovery.

A buggy earlier run wrote ~1,775 entities into the persistent Knowledge Graph
(Neo4j; ``get_default_kg_store()``) that are *thin* — ``land_relevance_score``
is ``None`` because the AI assessment was lost at write time. The expensive
Google Places **sweep** that found them is already done; what is missing is the
**qualification** stage: the AI capacity/relevance assessment
(``estimated_gdv`` / ``land_relevance_score`` / ``confidence_score`` /
``assessment_summary`` / ``valuation_citation``), contact metadata
(website/phone/rating), geo-enrichment (elevation/AQI/solar/validated_address),
and the correct ``country_iso2``.

This script reaches "Level C" completeness for each thin candidate: it
reconstructs the provider ``listing`` from the stored ``KGEntity`` fields,
fetches FRESH web evidence (Brave, full — no Top-N cap) plus Google Place
Details, runs the SAME qualification path a real discovery run uses
(``LandIntelAgent._qualify_all_candidates_concurrent`` → the per-asset-class
specialist refinement hook ``_apply_specialist_override`` + the constitutional
critique), and writes the full result back to the KG via
``candidate_to_entity`` → ``store.upsert_entity``. It re-uses **DeepSeek** for
the discovery LLM tiers (``REOS_LANDINTEL_LLM_PROVIDER=deepseek``).

What is intentionally SKIPPED (vs a full run): the Google Places sweep (we
already have the candidates), the spatial pipeline (topology / GNN / ALNS /
DCF), and the Tribunal. Only the qualification + enrichment stages run.

Idempotent: only targets rows still missing ``land_relevance_score``. Dry-run
by default; pass ``--apply`` to write. Per-candidate error isolation — one
failure skips that row, never aborts the run. Progress is flushed every 25 rows
so a background ``--apply`` can be tailed.

Usage::

  # validate fields on a tiny sample (makes a few real DeepSeek+Brave+Google calls)
  .venv/bin/python scripts/requalify_kg_candidates.py --limit 3

  # full background apply (operator action)
  .venv/bin/python scripts/requalify_kg_candidates.py --apply
"""
from __future__ import annotations

import argparse
import os
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from dotenv import load_dotenv  # noqa: E402

load_dotenv(ROOT / ".env", override=False)

# Re-qualification is an explicit operator action — turn ON the DeepSeek
# discovery LLM provider and all the Google enrichers for the duration (the
# live loop gates these; here we want them firing). Set BEFORE the agent is
# constructed so its lazily-built LLM clients pick up the provider, and so the
# enrichers' availability() gates open. ``setdefault`` is not used — these are
# the explicit contract of this script and must override a stale shell value.
_FORCED_ENV = {
    "REOS_LANDINTEL_LLM_PROVIDER": "deepseek",
    "REOS_GOOGLE_PLACE_DETAILS_ENABLED": "1",
    "REOS_GOOGLE_ELEVATION_ENABLED": "1",
    "REOS_GOOGLE_AIR_QUALITY_ENABLED": "1",
    "REOS_GOOGLE_SOLAR_ENABLED": "1",
    "REOS_GOOGLE_ADDRESS_VALIDATION_ENABLED": "1",
    "REOS_KG_REVERSE_GEOCODE": "1",
    # DeepSeek is slower than Claude; a batch of 10 structured assessments can
    # exceed the 45s default and time out → the individual-call fallback fires.
    # Give the OpenAI-compatible request room so batches complete in one shot.
    "REOS_OPENAI_TIMEOUT_SECONDS": "150",
}
for _k, _v in _FORCED_ENV.items():
    os.environ[_k] = _v

from src.agentic_layer.land_intel_agent import (  # noqa: E402
    LandIntelAgent,
    QualifiedDiscoveryCandidate,
)
from src.agentic_layer.schemas.knowledge_graph import KGEntity  # noqa: E402
from src.agentic_layer.services.google_geo_enricher import GoogleGeoEnricher  # noqa: E402
from src.agentic_layer.services.google_geocode import GoogleReverseGeocoder  # noqa: E402
from src.agentic_layer.services.kg_candidate_writeback import (  # noqa: E402
    candidate_to_entity,
)
from src.agentic_layer.services.kg_store import get_default_kg_store  # noqa: E402
from src.agentic_layer.services.step_telemetry import StepTelemetry  # noqa: E402

RUN_REF = "requalify-deepseek"

# The four assessment fields a real qualification run fills. The whole point of
# this script is to populate these for every thin candidate; the dry-run sample
# prints a before/after for exactly these.
_ASSESSMENT_FIELDS = (
    "land_relevance_score",
    "confidence_score",
    "estimated_gdv",
    "assessment_summary",
)


def _empty(value: Any) -> bool:
    return value is None or (isinstance(value, str) and not value.strip())


def _is_requalifiable(entity: KGEntity) -> bool:
    """A thin candidate is re-qualifiable when it still lacks the AI assessment
    but carries enough to reconstruct a provider listing (name + lat/lon +
    asset class)."""
    if entity.land_relevance_score is not None:
        return False  # idempotent: already qualified
    if _empty(entity.canonical_name):
        return False
    if entity.latitude is None or entity.longitude is None:
        return False
    if _empty(entity.asset_class) or entity.asset_class == "unknown":
        return False
    return True


def _entity_to_listing(entity: KGEntity) -> dict[str, Any]:
    """Reconstruct the provider ``listing`` dict the qualify path expects.

    Mirrors the field names ``_batch_qualify_candidates`` reads
    (``name`` / ``lat`` / ``lon`` / ``district`` / ``province`` / ``source_id``
    / ``address`` / ``industry_code`` / ``industry_label`` / ``rating`` /
    ``reviews``) plus the keys the assembly loop and
    ``build_location_identity_from_listing`` consume downstream. ``source_id``
    carries the Google ``place_id`` so the Place Details enrichment pass has a
    key to query (the discovery loop's note at land_intel_agent.py:4729)."""
    name = str(entity.canonical_name or "").strip()
    listing: dict[str, Any] = {
        "name": name,
        "company_name": name,
        "lat": entity.latitude,
        "lon": entity.longitude,
        "category": entity.asset_class,
        "asset_class": entity.asset_class,
        "district": entity.locality or "",
        "province": entity.region or "",
        "address": entity.formatted_address or entity.address_line or "",
        "source_id": entity.place_id or (entity.source_ids[0] if entity.source_ids else None),
        "candidate_id": entity.source_ids[0] if entity.source_ids else None,
        "place_id": entity.place_id,
        "industry_code": entity.industry_code,
        "industry_label": entity.industry_label,
        "country_iso2": entity.country_iso2,
        "map_link": entity.evidence_url or "",
        "matched_queries": [],
    }
    if entity.rating is not None:
        listing["rating"] = entity.rating
    if entity.reviews_count is not None:
        listing["reviews"] = entity.reviews_count
    return listing


def _qualified_to_registry_row(
    *,
    qualified: QualifiedDiscoveryCandidate,
    listing: dict[str, Any],
    entity: KGEntity,
    scoring_mode: str,
    resolved_country: str | None,
) -> dict[str, Any]:
    """Turn one ``QualifiedDiscoveryCandidate`` into a registry-row dict with the
    fields ``candidate_to_entity`` reads.

    This is the standalone analogue of the discovery assembly loop (Pass B,
    land_intel_agent.py:4546-4801): it copies the qualification verdict + GDV
    + contact fields into the same dict keys. We deliberately reconstruct only
    the keys ``candidate_to_entity`` consumes (company_name / lat / lon /
    country_iso2 / category / estimated_gdv / valuation_citation /
    website / phone / evidence_link / land_relevance_score / confidence_score /
    reasoning / rating / reviews_count + the nested ``location_identity``); the
    rest of the assembly loop's bookkeeping (priority_score, provenance_bundle,
    dedup) is pipeline-internal and not persisted onto the KG entity."""
    lat = float(listing["lat"]) if listing.get("lat") not in (None, "") else None
    lon = float(listing["lon"]) if listing.get("lon") not in (None, "") else None
    monthly = (
        float(qualified.estimated_gdv)
        if qualified.estimated_gdv is not None
        else None
    )
    return {
        "company_name": qualified.company_name,
        "lat": lat,
        "lon": lon,
        # Use the freshly reverse-geocoded ISO-2 so the MY-default bug is fixed.
        "country_iso2": resolved_country or entity.country_iso2,
        "category": qualified.category,
        "asset_class": entity.asset_class,
        "estimated_gdv": monthly,
        "valuation_tier": str(getattr(qualified, "valuation_tier", "no_info_extracted")),
        "valuation_citation": getattr(qualified, "valuation_citation", None),
        "land_relevance_score": float(qualified.land_relevance_score),
        "confidence_score": float(qualified.confidence_score),
        "reasoning": qualified.reasoning,
        "treatability": qualified.treatability,
        "handling_difficulty": qualified.handling_difficulty,
        "contact_priority": qualified.contact_priority,
        "scoring_mode": scoring_mode,
        # Contact / provider fields — filled by the Place Details pass below
        # (default None so an un-enriched row is detectable, matching the
        # assembly loop's defaults at land_intel_agent.py:4750-4757).
        "source_id": listing.get("source_id"),
        "evidence_link": str(listing.get("map_link") or "").strip() or None,
        "website": None,
        "phone": None,
        "rating": entity.rating,
        "reviews_count": entity.reviews_count,
        # Nested identity the entity mapper reads for locality/region/address.
        "location_identity": {
            "latitude": lat,
            "longitude": lon,
            "locality": entity.locality,
            "region": entity.region,
            "address_line": entity.address_line,
            "formatted_address": entity.formatted_address,
            "place_id": entity.place_id,
            "industry_code": entity.industry_code,
            "industry_label": entity.industry_label,
            "country_iso2": resolved_country or entity.country_iso2,
            "asset_class": entity.asset_class,
            "company_name": qualified.company_name,
        },
    }


def _resolve_country_map(
    entities: list[KGEntity], geocoder: GoogleReverseGeocoder
) -> dict[str, str | None]:
    """Reverse-geocode each entity once → ``{entity_id: country_iso2}`` (fixes the
    MY-default write bug; geocode results are disk-cached so this is cheap on
    re-runs)."""
    out: dict[str, str | None] = {}
    if not geocoder.available():
        return out
    for entity in entities:
        if entity.latitude is None or entity.longitude is None:
            continue
        try:
            rg = geocoder.resolve(float(entity.latitude), float(entity.longitude))
        except Exception:  # noqa: BLE001 — geocoding is best-effort
            rg = None
        if rg is not None and rg.country_iso2:
            out[entity.entity_id] = rg.country_iso2
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="Re-qualify thin KG candidates (DeepSeek + specialist) without re-discovery."
    )
    ap.add_argument("--apply", action="store_true", help="Write changes (default: dry-run).")
    ap.add_argument(
        "--limit", type=int, default=0, help="Process at most N candidates (0 = all)."
    )
    ap.add_argument(
        "--run-prefix",
        default=None,
        help="Only target rows whose first_seen_run_ref starts with this prefix.",
    )
    ap.add_argument(
        "--asset-class",
        default=None,
        help="Only target rows with this asset_class (e.g. residential_land).",
    )
    args = ap.parse_args(argv)

    store = get_default_kg_store()
    geocoder = GoogleReverseGeocoder()
    enricher = GoogleGeoEnricher()

    # LandIntelAgent wires candidate_qualifier, google_place_details_provider,
    # web-evidence, and specialists. The assembly methods we reuse
    # (_apply_specialist_override / _apply_google_place_details_enrichment) read
    # self._step_telemetry, which is normally created inside
    # build_maps_candidate_registry — initialise it here so those methods don't
    # AttributeError when called standalone.
    agent = LandIntelAgent()
    agent._step_telemetry = StepTelemetry()

    # The agent's `_ensure_qualify_llm` injects `builder=build_claude_chat_model`,
    # which (by design) wins over the REOS_LANDINTEL_LLM_PROVIDER switch — so the
    # qualify tier would stay Claude Haiku even with provider=deepseek. Force the
    # qualify (+ specialist-reasoning) LLMs onto DeepSeek here so the operator's
    # "use DeepSeek" choice actually governs the heavy per-candidate tier.
    from src.agentic_layer.services.landintel_llm_clients import landintel_llm_provider
    if landintel_llm_provider() == "deepseek":
        try:
            from src.agentic_layer.claude_provider import build_deepseek_model
            ds_chat = os.getenv("REOS_LANDINTEL_DEEPSEEK_CHAT_MODEL", "deepseek-chat")
            agent.qualify_llm = build_deepseek_model(model=ds_chat, temperature=0.1, role="qualify")
            agent.triage_llm = build_deepseek_model(model=ds_chat, temperature=0.0, role="triage")
            print(f"forced qualify/triage LLM → DeepSeek ({ds_chat})", flush=True)
        except Exception as exc:  # noqa: BLE001 — no key → leave the Claude fallback in place
            print(f"DeepSeek qualify override skipped ({exc}); using Claude fallback.", flush=True)

    print(f"KG store: {type(store).__name__}", flush=True)
    print(
        f"LLM provider: {os.environ['REOS_LANDINTEL_LLM_PROVIDER']} | "
        f"geocoder available: {geocoder.available()} | "
        f"geo-enrich available: {enricher.available()} | "
        f"place-details: {agent.google_place_details_provider.availability().status}",
        flush=True,
    )
    print(f"mode: {'APPLY (writing)' if args.apply else 'DRY-RUN (no writes)'}\n", flush=True)

    # ── select thin, re-qualifiable candidates ───────────────────────────────
    all_entities = list(store.all_entities())
    targets: list[KGEntity] = []
    for entity in all_entities:
        if not _is_requalifiable(entity):
            continue
        if args.run_prefix and not str(
            getattr(entity, "first_seen_run_ref", "") or ""
        ).startswith(args.run_prefix):
            continue
        if args.asset_class and (entity.asset_class or "").lower() != args.asset_class.lower():
            continue
        targets.append(entity)
    if args.limit:
        targets = targets[: args.limit]
    print(
        f"targeting {len(targets)} thin candidates "
        f"(land_relevance_score is None, +name/lat/lon/asset_class) of {len(all_entities)} total\n",
        flush=True,
    )
    if not targets:
        print("Nothing to do.", flush=True)
        if hasattr(store, "close"):
            try:
                store.close()
            except Exception:  # noqa: BLE001
                pass
        return 0

    country_map = _resolve_country_map(targets, geocoder)

    # ── group by (locality, country) so each group shares one regional profile
    # and one anchor_country (mirrors how one discovery run is anchored to one
    # region). ───────────────────────────────────────────────────────────────
    groups: dict[tuple[str, str], list[KGEntity]] = defaultdict(list)
    for entity in targets:
        locality = (entity.locality or entity.region or "").strip() or "Unknown"
        country = (country_map.get(entity.entity_id) or entity.country_iso2 or "").strip().upper()
        groups[(locality, country)].append(entity)

    stats = {
        "processed": 0,
        "qualified": 0,
        "contact_filled": 0,
        "geo_enriched": 0,
        "upserted": 0,
        "errors": 0,
    }
    sample_report: list[dict[str, Any]] = []

    for (locality, country), group in groups.items():
        # One regional market-intel profile for the whole group (cached on disk;
        # cost Lever 1). Not used to mutate the listing — fetched so re-runs of
        # sibling groups reuse it, exactly as the swarm does.
        try:
            agent._fetch_regional_industry_profile(
                locality_label=locality, country=country or "Unknown"
            )
        except Exception:  # noqa: BLE001 — profile is best-effort context
            pass

        listings = [_entity_to_listing(e) for e in group]

        # Fresh web evidence — FULL (Level C, no Top-N cap). Keyed by name.
        try:
            evidence_map = agent._fetch_all_candidates_web_evidence(
                listings,
                location_label=locality,
                testing_mode=False,
                anchor_country=country or None,
                top_n=None,
            )
        except Exception as exc:  # noqa: BLE001 — degrade to heuristic baseline
            print(f"  web-evidence batch failed for group ({locality},{country}): {exc}", flush=True)
            evidence_map = {}

        candidates_with_context: list[tuple[str, str, dict[str, Any], str]] = []
        for listing in listings:
            name_key = str(listing.get("name") or "").strip()
            web_evidence = evidence_map.get(
                name_key, "No web evidence found, using regional heuristic baseline"
            )
            candidates_with_context.append(
                ("maps_provider", agent.maps_provider.provider_name, listing, web_evidence)
            )

        # SAME qualify path a real run uses (batched, concurrent DeepSeek).
        try:
            qualification_results = agent._qualify_all_candidates_concurrent(
                candidates_with_context, max_workers=min(8, len(candidates_with_context))
            )
        except Exception as exc:  # noqa: BLE001 — a whole-group LLM outage skips the group
            stats["errors"] += len(group)
            print(f"  qualify batch failed for group ({locality},{country}): {exc}", flush=True)
            continue

        # Map qualified result back onto its source entity by name.
        by_name = {str(e.canonical_name or "").strip(): e for e in group}
        rows: list[dict[str, Any]] = []
        row_entities: list[KGEntity] = []
        for _source_type, _provider, listing, qualified, scoring_mode, _err in qualification_results:
            stats["processed"] += 1
            name_key = str(listing.get("name") or qualified.company_name or "").strip()
            entity = by_name.get(name_key)
            if entity is None:
                stats["errors"] += 1
                continue
            try:
                # The batched qualify path does NOT run the per-asset-class
                # specialist hook (only the per-candidate _qualify_candidate does,
                # at land_intel_agent.py:2508). Replicate it here so re-qualified
                # rows reach the same GDV tier a per-candidate discovery would.
                qualified = agent._apply_h2c_support_demotion(qualified)
                qualified = agent._apply_specialist_override(
                    result=qualified,
                    listing=listing,
                    web_evidence=evidence_map.get(name_key),
                )
            except Exception as exc:  # noqa: BLE001 — specialist refinement is best-effort
                print(f"  specialist refine skipped for {name_key!r}: {exc}", flush=True)

            try:
                row = _qualified_to_registry_row(
                    qualified=qualified,
                    listing=listing,
                    entity=entity,
                    scoring_mode=scoring_mode,
                    resolved_country=country_map.get(entity.entity_id),
                )
            except Exception as exc:  # noqa: BLE001 — per-row isolation
                stats["errors"] += 1
                print(f"  row build failed for {name_key!r}: {exc}", flush=True)
                continue
            stats["qualified"] += 1
            rows.append(row)
            row_entities.append(entity)

            if stats["processed"] % 25 == 0:
                print(
                    f"  …{stats['processed']} processed | qualified={stats['qualified']} "
                    f"contact={stats['contact_filled']} geo={stats['geo_enriched']} "
                    f"upserted={stats['upserted']} errors={stats['errors']}",
                    flush=True,
                )

        # Google Place Details enrichment on the whole group (fills
        # website/phone/rating/reviews_count in-place; identical to discovery's
        # post-trim pass at land_intel_agent.py:4993).
        try:
            agent._apply_google_place_details_enrichment(rows)
        except Exception as exc:  # noqa: BLE001 — enrichment never fatal
            print(f"  place-details enrichment failed for group ({locality},{country}): {exc}", flush=True)

        # ── per-row: map → KGEntity, geo-enrich, upsert ──────────────────────
        for row, entity in zip(rows, row_entities, strict=True):
            try:
                if row.get("website") or row.get("phone") or row.get("rating") is not None:
                    stats["contact_filled"] += 1

                updated = candidate_to_entity(row, run_ref=RUN_REF)
                if updated is None:
                    stats["errors"] += 1
                    continue

                # Carry forward fields candidate_to_entity does not set but the
                # entity already had (aliases / source_ids / first_seen).
                carry: dict[str, Any] = {
                    "first_seen_run_ref": entity.first_seen_run_ref or RUN_REF,
                    "aliases": entity.aliases,
                }
                if entity.source_ids and not updated.source_ids:
                    carry["source_ids"] = entity.source_ids
                updated = updated.model_copy(update=carry)

                # Geo-enrich (elevation / AQI / solar / validated_address).
                if enricher.available() and updated.elevation_m is None:
                    enriched = enricher.enrich_entity(updated)
                    if enriched is not None:
                        geo_update: dict[str, Any] = {}
                        for field in (
                            "elevation_m",
                            "air_quality_aqi",
                            "solar_yearly_kwh",
                            "validated_address",
                        ):
                            val = getattr(enriched, field, None)
                            if val is not None:
                                geo_update[field] = val
                        if geo_update:
                            updated = updated.model_copy(update=geo_update)
                            stats["geo_enriched"] += 1

                # Record the before/after for the dry-run sample.
                if len(sample_report) < max(3, args.limit or 0):
                    sample_report.append(
                        {
                            "name": entity.canonical_name,
                            "before": {f: getattr(entity, f, None) for f in _ASSESSMENT_FIELDS},
                            "after": {f: getattr(updated, f, None) for f in _ASSESSMENT_FIELDS},
                            "country_before": entity.country_iso2,
                            "country_after": updated.country_iso2,
                            "valuation_tier": row.get("valuation_tier"),
                            "website": updated.website,
                            "phone": updated.phone,
                            "elevation_m": updated.elevation_m,
                        }
                    )

                if args.apply:
                    store.upsert_entity(updated, run_ref=RUN_REF)
                stats["upserted"] += 1
            except Exception as exc:  # noqa: BLE001 — per-row isolation; never abort
                stats["errors"] += 1
                print(f"  upsert/enrich failed for {entity.canonical_name!r}: {exc}", flush=True)

    # ── summary ───────────────────────────────────────────────────────────────
    print("\n=== SUMMARY ===", flush=True)
    print(f"  candidates targeted        : {len(targets)}", flush=True)
    print(f"  qualified (AI assessment)  : {stats['qualified']}", flush=True)
    print(f"  contact (web/phone/rating) : {stats['contact_filled']}", flush=True)
    print(f"  geo-enriched (elev/AQI/...) : {stats['geo_enriched']}", flush=True)
    print(f"  rows upserted              : {stats['upserted']}"
          f"{'' if args.apply else ' (would upsert)'}", flush=True)
    print(f"  errors (rows skipped)      : {stats['errors']}", flush=True)

    if sample_report:
        print("\n=== SAMPLE before/after (assessment fields) ===", flush=True)
        for item in sample_report:
            print(f"\n  • {item['name']}", flush=True)
            for field in _ASSESSMENT_FIELDS:
                before = item["before"][field]
                after = item["after"][field]
                shown = after if not isinstance(after, str) else (after[:140] + "…" if len(after) > 140 else after)
                print(f"      {field:24s}: {before!r}  →  {shown!r}", flush=True)
            print(
                f"      {'country_iso2':24s}: {item['country_before']!r}  →  {item['country_after']!r}"
                f"  | valuation_tier={item['valuation_tier']}"
                f" | website={bool(item['website'])} phone={bool(item['phone'])}"
                f" elevation_m={item['elevation_m']}",
                flush=True,
            )

    print(
        f"\n{'APPLIED.' if args.apply else 'DRY-RUN — re-run with --apply to write to the KG.'}",
        flush=True,
    )
    if hasattr(store, "close"):
        try:
            store.close()
        except Exception:  # noqa: BLE001
            pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
