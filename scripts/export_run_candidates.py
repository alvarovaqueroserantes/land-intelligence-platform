#!/usr/bin/env python
"""Export one run's candidate registry to a flat CSV.

Reads ``04_agentic/approved_candidate_registry.json`` (preferred) or
``maps_candidate_registry.json`` (fallback) from the supplied run directory
and writes ``exports/candidates.csv`` with one row per candidate. Nested
fields (kg_links, provenance_bundle, sar_verification, …) are flattened
into dotted column names where each leaf is a scalar string / number.

Usage:
    python scripts/export_run_candidates.py <run_dir>

The output sits inside ``<run_dir>/exports/candidates.csv`` so it
travels with the run artefacts.
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path
from typing import Any


# Fields that are best surfaced as a stable subset of leaves rather than
# the full JSON object. Order matters — CSV columns follow it.
_NESTED_FLATTEN_SPECS: dict[str, list[str]] = {
    "location_identity": [
        "company_name", "legal_name", "industry_label",
        "country_code", "country_name", "region", "locality",
    ],
    "priority_components": [
        "land_relevance_score", "confidence_score", "geocode_confidence",
        "provenance_strength", "distance_penalty", "tier_bonus",
    ],
    "provenance_bundle": [
        "primary_source", "geocode_confidence", "provenance_strength",
        "evidence_count", "evidence_items",
    ],
    "sar_verification": [
        "sar_match", "image_id", "footprint_m2", "confidence",
        "captured_at",
    ],
    "verification": [
        "satellite_match", "detected_footprint_m2", "image_id",
        "captured_at", "confidence",
    ],
    "gdv_seasonality": [
        "monthly_index", "seasonal_amplitude", "peak_month",
        "trough_month",
    ],
}

# Fields we always include verbatim (already scalar or stringifiable).
_SCALAR_FIELDS_ORDER = [
    # Identity / contact
    "candidate_id", "approval_state", "company_name", "phone", "website",
    "main_image_url",
    # Classification
    "optimizer_category", "category", "qualified_category", "asset_role",
    "matched_target_id",
    # Geometry
    "lat", "lon", "distance_km", "district", "province", "location_label",
    # Discovery
    "provider", "source_type", "matched_queries", "is_duplicate",
    "duplicate_of", "dedup_cluster_id", "dedup_confidence",
    # Scoring
    "scoring_mode", "scoring_error", "confidence_score",
    "land_relevance_score", "priority_score", "promote_to_optimizer",
    "contact_priority", "handling_difficulty", "treatability",
    # GDV
    "estimated_gdv", "valuation_tier", "valuation_citation",
    # Quality / audit
    "qualification_warning", "critique_was_revised", "reasoning",
    "evidence_link",
    # Enrichment
    "enrichment_source", "enrichment_at", "is_claimed", "rating",
    "reviews_count", "hours_text",
    # Synthetic flag
    "synthetic_fallback",
]


def _stringify(value: Any) -> str:
    """Convert any value to a CSV-safe string."""
    if value is None:
        return ""
    if isinstance(value, (str, int, float, bool)):
        return str(value)
    try:
        return json.dumps(value, ensure_ascii=False, default=str)
    except Exception:  # noqa: BLE001
        return str(value)


def _flatten_nested(row: dict[str, Any], key: str, leaf_fields: list[str]) -> dict[str, str]:
    """Return ``{f'{key}.{leaf}': value}`` for each leaf in ``leaf_fields``."""
    sub = row.get(key) or {}
    if not isinstance(sub, dict):
        return {f"{key}.{leaf_fields[0]}": _stringify(sub)} if leaf_fields else {}
    out: dict[str, str] = {}
    for leaf in leaf_fields:
        out[f"{key}.{leaf}"] = _stringify(sub.get(leaf))
    return out


def _kg_links_summary(row: dict[str, Any]) -> dict[str, str]:
    links = row.get("kg_links") or []
    if not isinstance(links, list):
        return {"kg_links.count": "0", "kg_links.predicates": ""}
    predicates = sorted({str(l.get("predicate", "")) for l in links if isinstance(l, dict)})
    return {
        "kg_links.count": str(len(links)),
        "kg_links.predicates": ",".join(p for p in predicates if p),
    }


def build_rows(candidates: list[dict[str, Any]]) -> tuple[list[str], list[dict[str, str]]]:
    """Return (column_order, rows). Column order is stable across runs."""
    # Discover any extra top-level scalar keys not in the canonical list
    # so we don't silently drop new fields the agent adds later.
    extra_scalars: list[str] = []
    seen = set(_SCALAR_FIELDS_ORDER) | set(_NESTED_FLATTEN_SPECS) | {"kg_links"}
    for cand in candidates:
        for k in cand.keys():
            if k in seen:
                continue
            seen.add(k)
            extra_scalars.append(k)

    columns: list[str] = []
    columns.extend(_SCALAR_FIELDS_ORDER)
    columns.extend(sorted(extra_scalars))
    for nested_key, leaves in _NESTED_FLATTEN_SPECS.items():
        for leaf in leaves:
            columns.append(f"{nested_key}.{leaf}")
    columns.append("kg_links.count")
    columns.append("kg_links.predicates")

    rows: list[dict[str, str]] = []
    for cand in candidates:
        flat: dict[str, str] = {}
        for col in _SCALAR_FIELDS_ORDER + extra_scalars:
            flat[col] = _stringify(cand.get(col))
        for nested_key, leaves in _NESTED_FLATTEN_SPECS.items():
            flat.update(_flatten_nested(cand, nested_key, leaves))
        flat.update(_kg_links_summary(cand))
        rows.append(flat)

    return columns, rows


def main(argv: list[str]) -> int:
    if len(argv) < 2:
        print(__doc__)
        return 2
    run_dir = Path(argv[1]).resolve()
    if not run_dir.is_dir():
        print(f"run_dir not found: {run_dir}")
        return 1

    candidates_src = run_dir / "04_agentic" / "approved_candidate_registry.json"
    if not candidates_src.is_file():
        candidates_src = run_dir / "04_agentic" / "maps_candidate_registry.json"
    if not candidates_src.is_file():
        print(f"no candidate registry found under {run_dir}/04_agentic/")
        return 1

    payload = json.loads(candidates_src.read_text(encoding="utf-8"))
    candidates = payload.get("candidates") or []
    if not candidates:
        print(f"registry has 0 candidates: {candidates_src}")
        return 1

    columns, rows = build_rows(candidates)
    out_dir = run_dir / "exports"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "candidates.csv"
    with out_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow(row)

    print(f"wrote {out_path}  ({len(rows)} rows × {len(columns)} columns)")
    print(f"source: {candidates_src.relative_to(run_dir)}")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main(sys.argv))
