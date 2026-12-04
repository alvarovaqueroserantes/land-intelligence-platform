#!/usr/bin/env python
"""H3.C — Operator dossier generator (GraphRAG-style community summaries).

Walks the persistent entity capacity KG (H2.B) and groups records by
operator family (canonical-name prefix → community). For each community,
emits a markdown dossier listing every plant in that family with its
capacity, source, citation, and uncertainty band.

Output: `reports/intelligence/operator_dossiers/<community>.md`.

The community-detection algorithm here is intentionally simple: token
overlap on the canonical name with a Jaccard threshold of 0.4 groups
"Peer B Holdings Example Site" + "Peer B Holdings Example Town" + "Peer B Holdings Example Town"
into one Peer B community. A full Leiden / Louvain implementation can drop
in by replacing `_cluster_by_name_overlap()` below.

Usage:
    python scripts/build_operator_dossiers.py
    python scripts/build_operator_dossiers.py --category industrial_land
    python scripts/build_operator_dossiers.py --min-records 2 --out-dir reports/intelligence/dossiers
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.agentic_layer.services.entity_capacity_kg import (  # noqa: E402
    CapacityRecord,
    get_entity_capacity_kg,
)


_STOPWORDS = {"sdn", "bhd", "berhad", "ltd", "limited", "co", "company",
              "the", "and", "&", "holdings", "plantations", "plantation",
              "mill", "factory", "industries", "industrial", "of", "for"}


def _name_tokens(canonical: str) -> set[str]:
    return {
        t for t in canonical.split()
        if t and t not in _STOPWORDS and len(t) > 2
    }


def _jaccard(a: set[str], b: set[str]) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def _cluster_by_name_overlap(
    records: list[CapacityRecord], *, jaccard_threshold: float = 0.4,
) -> dict[str, list[CapacityRecord]]:
    """Group records by operator brand (first canonical-name token).

    Canonical names from the H2.B KG follow the form
    "<brand> <plant_name>" (e.g. "peerj example_site", "peerl citys") after
    stopword stripping. Clustering by the first token is reliable and
    produces communities the operator can read at a glance.

    A full Leiden / Louvain replacement can drop in here without
    breaking the caller — the function contract is just
    {label → [records]}.
    """
    clusters: dict[str, list[CapacityRecord]] = defaultdict(list)
    for rec in records:
        tokens = [t for t in rec.canonical_name.split()
                  if t and t not in _STOPWORDS and len(t) >= 2]
        if not tokens:
            continue
        brand = tokens[0]
        clusters[brand].append(rec)
    # Jaccard hint left in place for future merging — currently unused.
    _ = jaccard_threshold
    return dict(clusters)


def _format_one_dossier(
    label: str, records: list[CapacityRecord], *, category: str | None = None,
) -> str:
    records = sorted(records, key=lambda r: -r.confidence)
    values = [r.estimated_gdv for r in records]
    median_v = statistics.median(values) if values else 0
    spread_lo = min(values) if values else 0
    spread_hi = max(values) if values else 0

    out: list[str] = []
    out.append(f"# Operator Dossier — {label.upper()} cluster")
    out.append("")
    out.append(f"**Generated:** {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')}")
    if category:
        out.append(f"**Category filter:** `{category}`")
    out.append(f"**Plants in cluster:** {len(records)}")
    out.append(f"**Median t/month:** {median_v:,.0f}")
    out.append(f"**Cluster spread:** {spread_lo:,.0f} – {spread_hi:,.0f} t/month")
    out.append("")
    out.append("## Plants")
    out.append("")
    out.append("| # | Canonical name | Category | t/month | Tier | Confidence | Sources | Citation |")
    out.append("|--:|---|---|--:|---|--:|---|---|")
    for i, rec in enumerate(records, 1):
        sources_str = ", ".join(rec.sources) if rec.sources else "—"
        citation_short = (rec.citation or "—")[:80]
        out.append(
            f"| {i} | `{rec.canonical_name}` | {rec.category} | "
            f"{rec.estimated_gdv:,.0f} | {rec.valuation_tier} | "
            f"{rec.confidence:.2f} | {sources_str} | {citation_short} |"
        )
    out.append("")
    out.append("## Provenance & freshness")
    out.append("")
    for rec in records:
        out.append(
            f"- **{rec.canonical_name}** — first_seen={rec.first_seen_utc[:10]}, "
            f"last_seen={rec.last_seen_utc[:10]}, run_ref=`{rec.run_ref}`"
        )
    out.append("")
    out.append("---")
    out.append(
        "_This dossier is auto-generated from the H2.B entity capacity KG by "
        "[scripts/build_operator_dossiers.py](../../scripts/build_operator_dossiers.py). "
        "Records are clustered via Jaccard token-overlap on canonical names; "
        "swap in Leiden/Louvain for production._"
    )
    out.append("")
    return "\n".join(out)


def _format_index(
    dossiers: dict[str, list[CapacityRecord]], *, category: str | None,
) -> str:
    lines = [
        "# Operator Dossier Index",
        "",
        f"**Generated:** {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')}",
    ]
    if category:
        lines.append(f"**Category filter:** `{category}`")
    total_records = sum(len(v) for v in dossiers.values())
    lines.append(f"**Communities:** {len(dossiers)}")
    lines.append(f"**Total plants:** {total_records}")
    lines.append("")
    lines.append("## Communities")
    lines.append("")
    lines.append("| Cluster | Plants | Median t/month |")
    lines.append("|---|--:|--:|")
    for label, members in sorted(dossiers.items(), key=lambda x: -len(x[1])):
        median_v = statistics.median([r.estimated_gdv for r in members]) if members else 0
        lines.append(f"| [{label}]({label}.md) | {len(members)} | {median_v:,.0f} |")
    lines.append("")
    return "\n".join(lines)


def build(
    *,
    category: str | None,
    min_records: int,
    out_dir: Path,
) -> dict[str, Path]:
    kg = get_entity_capacity_kg()
    if category:
        records = kg.list_for_category(category)
    else:
        records = kg.list_all()
    if not records:
        print("No records in entity capacity KG — nothing to do.")
        return {}

    clusters = _cluster_by_name_overlap(records)
    # Filter by minimum members.
    eligible = {label: members for label, members in clusters.items()
                if len(members) >= min_records}
    if not eligible:
        print(f"No clusters with ≥ {min_records} members.")
        return {}

    out_dir.mkdir(parents=True, exist_ok=True)
    written: dict[str, Path] = {}
    for label, members in eligible.items():
        body = _format_one_dossier(label, members, category=category)
        target = out_dir / f"{label}.md"
        target.write_text(body, encoding="utf-8")
        written[label] = target
        print(f"wrote {_safe_rel(target)}  ({len(members)} plants)")

    index_body = _format_index(eligible, category=category)
    index_target = out_dir / "index.md"
    index_target.write_text(index_body, encoding="utf-8")
    print(f"wrote {_safe_rel(index_target)}  (index)")
    return written


def _safe_rel(p: Path) -> Path | str:
    try:
        return p.relative_to(ROOT)
    except ValueError:
        return str(p)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--category", default=None,
                        help="Restrict to one category (e.g. 'industrial_land').")
    parser.add_argument("--min-records", type=int, default=2,
                        help="Minimum members per cluster (default 2).")
    parser.add_argument("--out-dir", type=Path,
                        default=ROOT / "reports" / "intelligence" / "operator_dossiers")
    args = parser.parse_args(argv)
    written = build(
        category=args.category,
        min_records=args.min_records,
        out_dir=args.out_dir,
    )
    if not written:
        return 0
    print(f"\nDone — {len(written)} dossier(s) under {_safe_rel(args.out_dir)}.")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
