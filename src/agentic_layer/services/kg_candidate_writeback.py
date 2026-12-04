"""Promote a run's approved discovery candidates into the cross-run KG.

The Autonomous Land Swarm's whole point is that discoveries **accumulate**
across runs: each region the swarm sweeps should leave behind durable entities a
future run (and the operator's reports) can see. Discovery already writes a
per-run candidate registry on disk and capacity priors into the SQLite
``entity_capacity_kg`` — but nothing promoted those candidates into the
persistent cross-run knowledge graph (Neo4j / Postgres / JSON, per
``REOS_KG_STORE``). This module closes that gap.

After the Approval Gate, every approved candidate is upserted as a
:class:`KGEntity` using the same deterministic ``derive_entity_id`` UUID5 as the
inventory seed, so re-discovering the same physical facility **MERGEs** onto the
existing node instead of duplicating it — the KG grows by *distinct* facilities,
not by run count.

Opt-in via ``REOS_KG_CROSS_RUN_WRITEBACK`` (default **off** so manual /
Deliverable-4 runs are unchanged; the autonomous-swarm profiles turn it on).
Fire-and-forget: any failure is logged and swallowed so cross-run accumulation
can never break a run.
"""
from __future__ import annotations

import json
import logging
import os
from pathlib import Path
from typing import Any

from src.agentic_layer.schemas.knowledge_graph import (
    KGEntity,
    coerce_country_iso2,
    derive_entity_id,
)

logger = logging.getLogger(__name__)

_DISABLE = {"0", "false", "no", "off", ""}


def writeback_enabled() -> bool:
    """True when ``REOS_KG_CROSS_RUN_WRITEBACK`` opts in (default off)."""
    return os.getenv("REOS_KG_CROSS_RUN_WRITEBACK", "0").strip().lower() not in _DISABLE


def _as_float(value: Any) -> float | None:
    try:
        if value is None or value == "":
            return None
        return float(value)
    except (TypeError, ValueError):
        return None


def _clean(value: Any) -> str | None:
    text = str(value or "").strip()
    return text or None


# Discovery placeholders that should be treated as "no value" (so we know to
# reverse-geocode and so the cockpit never shows "Unknown" as if it were real).
_UNKNOWN_SENTINELS = {"unknown", "unknown location", "address not recorded", "n/a", "-", "—"}


def _meaningful(value: Any) -> str | None:
    """`_clean` that also rejects discovery placeholders ("Unknown", etc.)."""
    text = _clean(value)
    if text is None or text.strip().lower() in _UNKNOWN_SENTINELS:
        return None
    return text


def _as_int(value: Any) -> int | None:
    f = _as_float(value)
    return int(f) if f is not None else None


def _truncate(value: Any, limit: int = 280) -> str | None:
    text = _clean(value)
    if text is None:
        return None
    return text if len(text) <= limit else text[: limit - 1].rstrip() + "…"


def reverse_geocode_enabled() -> bool:
    """Opt-in (default off): fill locality/region/address via reverse geocoding."""
    return os.getenv("REOS_KG_REVERSE_GEOCODE", "0").strip().lower() not in _DISABLE


_GEOCODER: Any = None
_GEOCODER_LOADED = False


def _geocoder() -> Any | None:
    """Lazy, process-wide reverse geocoder (shares its disk cache across calls)."""
    global _GEOCODER, _GEOCODER_LOADED
    if not _GEOCODER_LOADED:
        _GEOCODER_LOADED = True
        try:
            from src.agentic_layer.services.google_geocode import GoogleReverseGeocoder

            geocoder = GoogleReverseGeocoder()
            _GEOCODER = geocoder if geocoder.available() else None
        except Exception as exc:  # noqa: BLE001 — geocoding is best-effort
            logger.debug("Reverse geocoder unavailable: %s", exc)
            _GEOCODER = None
    return _GEOCODER


def candidate_to_entity(candidate: dict[str, Any], *, run_ref: str) -> KGEntity | None:
    """Map one approved-registry candidate to a :class:`KGEntity`.

    Returns ``None`` for rows too sparse to be useful (no name, or no
    coordinates — the spatial-similarity resolver needs lat/lon to bind future
    candidates onto the node).
    """
    identity = candidate.get("location_identity")
    identity = identity if isinstance(identity, dict) else {}

    name = _clean(candidate.get("company_name") or identity.get("company_name"))
    if not name:
        return None

    lat = _as_float(candidate.get("lat"))
    if lat is None:
        lat = _as_float(identity.get("latitude"))
    lon = _as_float(candidate.get("lon"))
    if lon is None:
        lon = _as_float(identity.get("longitude"))
    if lat is None or lon is None:
        return None

    country = coerce_country_iso2(
        _clean(candidate.get("country_iso2"))
        or _clean(identity.get("country_iso2"))
        or _clean(candidate.get("country"))
    )
    category = (
        _clean(candidate.get("category"))
        or _clean(candidate.get("asset_class"))
        or _clean(identity.get("asset_class"))
        or "unknown"
    ).lower()

    monthly = _as_float(candidate.get("estimated_gdv"))
    volume_gdv = (monthly / 30.0) if monthly else None

    source_ids: list[str] = []
    candidate_id = _clean(candidate.get("candidate_id"))
    if candidate_id:
        source_ids.append(candidate_id)

    # Location: prefer what discovery captured; "Unknown"/"Address not recorded"
    # placeholders are dropped. When locality is still missing and reverse
    # geocoding is enabled, resolve real address components from the coordinates.
    locality = _meaningful(candidate.get("district")) or _meaningful(identity.get("locality"))
    region = _meaningful(candidate.get("province")) or _meaningful(identity.get("region"))
    address_line = _meaningful(identity.get("address_line"))
    formatted_address = _meaningful(identity.get("formatted_address"))
    place_id = _meaningful(identity.get("place_id"))
    if locality is None and reverse_geocode_enabled():
        geocoder = _geocoder()
        if geocoder is not None:
            try:
                rg = geocoder.resolve(lat, lon)
            except Exception as exc:  # noqa: BLE001 — geocoding is best-effort
                logger.debug("Reverse geocode failed for %r: %s", name, exc)
                rg = None
            if rg is not None:
                locality = locality or _meaningful(rg.locality)
                region = region or _meaningful(rg.region)
                formatted_address = formatted_address or _meaningful(rg.formatted_address)
                place_id = place_id or _meaningful(rg.place_id)

    return KGEntity(
        entity_id=derive_entity_id(country_iso2=country, canonical_name=name),
        canonical_name=name,
        entity_type="company",
        country_iso2=country,
        asset_class=category,
        first_seen_run_ref=run_ref,
        last_seen_run_ref=run_ref,
        industry_code=_clean(identity.get("industry_code")),
        industry_label=_clean(identity.get("industry_label")),
        latitude=lat,
        longitude=lon,
        address_line=address_line,
        locality=locality,
        region=region,
        formatted_address=formatted_address,
        place_id=place_id,
        volume_gdv_known=volume_gdv,
        source_ids=source_ids,
        # Curated cockpit/report assessment fields (latest discovery signal).
        estimated_gdv=monthly,
        valuation_citation=_clean(candidate.get("valuation_citation")),
        website=_meaningful(candidate.get("website")),
        phone=_meaningful(candidate.get("phone")),
        evidence_url=_meaningful(candidate.get("evidence_link") or candidate.get("evidence_url")),
        land_relevance_score=_as_float(candidate.get("land_relevance_score")),
        confidence_score=_as_float(candidate.get("confidence_score")),
        assessment_summary=_truncate(candidate.get("reasoning")),
        rating=_as_float(candidate.get("rating")),
        reviews_count=_as_int(candidate.get("reviews_count")),
    )


def promote_registry_to_kg(
    registry: str | Path | dict[str, Any],
    run_ref: str,
    *,
    kg_store: Any | None = None,
) -> dict[str, int]:
    """Upsert every approved candidate in ``registry`` into the cross-run KG.

    ``registry`` may be a path to an ``approved_candidate_registry.json`` (or the
    already-parsed dict). Returns counts ``{read, upserted, skipped, errors}``.
    Never raises — a KG outage degrades to a logged warning.
    """
    counts = {"read": 0, "upserted": 0, "skipped": 0, "errors": 0}
    if not writeback_enabled():
        return counts
    try:
        if isinstance(registry, (str, Path)):
            data = json.loads(Path(registry).read_text(encoding="utf-8"))
        else:
            data = registry
        candidates = data.get("candidates") if isinstance(data, dict) else data
        if not isinstance(candidates, list):
            return counts

        if kg_store is None:
            from src.agentic_layer.services.kg_store import get_default_kg_store

            kg_store = get_default_kg_store()
        if not hasattr(kg_store, "upsert_entity"):
            logger.debug("KG cross-run writeback: store %s has no upsert_entity.", type(kg_store).__name__)
            return counts

        for candidate in candidates:
            if not isinstance(candidate, dict):
                continue
            counts["read"] += 1
            try:
                entity = candidate_to_entity(candidate, run_ref=str(run_ref))
            except Exception as exc:  # noqa: BLE001 — defensive per-row
                counts["errors"] += 1
                logger.debug("KG writeback: row %r failed (%s).", candidate.get("company_name"), exc)
                continue
            if entity is None:
                counts["skipped"] += 1
                continue
            try:
                kg_store.upsert_entity(entity, run_ref=str(run_ref))
                counts["upserted"] += 1
            except Exception as exc:  # noqa: BLE001 — KG outage must not break the run
                counts["errors"] += 1
                logger.debug("KG writeback: upsert failed for %r (%s).", entity.canonical_name, exc)

        logger.info(
            "KG cross-run writeback | run=%s upserted=%d read=%d skipped=%d errors=%d",
            run_ref, counts["upserted"], counts["read"], counts["skipped"], counts["errors"],
        )
    except Exception as exc:  # noqa: BLE001 — top-level safety net
        logger.warning("KG cross-run writeback skipped: %s", exc)
    return counts


__all__ = ["promote_registry_to_kg", "candidate_to_entity", "writeback_enabled"]
