#!/usr/bin/env python
"""P9.B3 — Cross-anchor comparative analysis.

Consumes the 4 enriched candidate registries produced by the max-power
sweep (or any subset of run directories) and emits a single Markdown
report comparing each anchor's:

  • candidate yield by category
  • citation share by tier (the honest metric, not capability ceiling)
  • aggregate GDV by category
  • Tier-1-only IRR vs full-envelope IRR (from `dcf_analysis.json`)
  • aggregate asset yield (P9.A4) — the dimensionally-consistent figure
  • provider hit rates (which providers actually fired per anchor)
  • exclusion-category leak count (must be 0 across the board after A1)

Usage:
    python scripts/build_comparative_analysis.py \\
        --run-dirs <dir1> <dir2> ... \\
        --out reports/deliverable/FOUR_ANCHOR_ANALYSIS.md
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.agentic_layer.specialists import (  # noqa: E402
    EXCLUSION_NAME_PATTERNS,
    name_matches_excluded_category,
)


# ── Registry resolution + tier accounting ────────────────────────────────


def _resolve_registry(run_dir: Path) -> Path | None:
    for p in (
        run_dir / "exports" / "approved_candidate_registry_enriched.json",
        run_dir / "04_agentic" / "approved_candidate_registry.specialists.json",
        run_dir / "04_agentic" / "approved_candidate_registry.json",
    ):
        if p.is_file():
            return p
    return None


def _read_json(path: Path) -> dict[str, Any]:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}


def _tier_breakdown(candidates: list[dict]) -> dict[str, int]:
    return dict(Counter(c.get("valuation_tier") or "no_info_extracted" for c in candidates))


def _category_breakdown(candidates: list[dict]) -> dict[str, int]:
    return dict(Counter(
        (c.get("optimizer_category") or c.get("category") or "unknown").strip().lower()
        for c in candidates
    ))


def _category_gdv(candidates: list[dict]) -> dict[str, float]:
    out: dict[str, float] = {}
    for c in candidates:
        cat = (c.get("optimizer_category") or c.get("category") or "unknown").strip().lower()
        t = float(c.get("estimated_gdv") or 0.0)
        out[cat] = out.get(cat, 0.0) + t
    return {k: round(v, 0) for k, v in out.items()}


def _exclusion_leak_count(candidates: list[dict]) -> int:
    leaks = 0
    for c in candidates:
        name = str(c.get("company_name") or c.get("name") or "")
        if any(
            name_matches_excluded_category(name, cat)
            for cat in EXCLUSION_NAME_PATTERNS
        ):
            leaks += 1
    return leaks


# ── Provider call counts (parse pipeline.log) ────────────────────────────


_PROVIDER_PATTERNS: dict[str, re.Pattern[str]] = {
    "brightdata":     re.compile(r"BrightData /trigger accepted|BrightData /scrape", re.IGNORECASE),
    "brave":          re.compile(r"api\.search\.brave\.com"),
    "overpass":       re.compile(r"overpass-api\.de"),
    "google_places":  re.compile(r"places\.googleapis|maps\.googleapis"),
    "sentinel2":      re.compile(r"sentinel|landsatlook|stac\b", re.IGNORECASE),
    "wikidata":       re.compile(r"wikidata\.org"),
    "opencorporates": re.compile(r"opencorporates\.com"),
    "gleif":          re.compile(r"gleif\.org|api\.gleif"),
    "openai":         re.compile(r"api\.openai\.com"),
    "anthropic":      re.compile(r"api\.anthropic\.com"),
}


def _provider_counts(run_dir: Path) -> dict[str, int]:
    log_path = run_dir / "logs" / "pipeline.log"
    counts: dict[str, int] = {k: 0 for k in _PROVIDER_PATTERNS}
    if not log_path.is_file():
        return counts
    try:
        with log_path.open("r", encoding="utf-8", errors="replace") as fh:
            for line in fh:
                for prov, pat in _PROVIDER_PATTERNS.items():
                    if pat.search(line):
                        counts[prov] += 1
    except OSError:
        pass
    return counts


# ── DCF + asset-yield lifts (post-P9.A3 + P9.A4) ─────────────────────────


def _dcf_summary(run_dir: Path) -> dict[str, Any]:
    dcf_path = run_dir / "03_processed" / "dcf_analysis.json"
    if not dcf_path.is_file():
        return {}
    d = _read_json(dcf_path)
    tier_aware = d.get("tier_aware") or {}
    return {
        "irr_full_envelope_pct": tier_aware.get("irr_full_envelope_pct") or d.get("irr_pct"),
        "irr_high_confidence_pct": tier_aware.get("irr_high_confidence_pct"),
        "irr_tier1_only_pct": tier_aware.get("irr_tier1_only_pct"),
        "npv_eur": d.get("npv_eur"),
        "share_tier1": tier_aware.get("share_tier1"),
        "share_high_confidence": tier_aware.get("share_high_confidence"),
    }


def _yield_summary(run_dir: Path) -> dict[str, Any]:
    bcp = run_dir / "03_processed" / "business_case_projection.json"
    if not bcp.is_file():
        return {}
    d = _read_json(bcp)
    projection = d.get("asset_projection") or {}
    agg = projection.get("registry_aggregate") or {}
    return {
        "plant_only_y": projection.get("predicted_yield_y"),
        "registry_aggregate_y": agg.get("predicted_yield_y"),
        "registry_total_t_per_year": agg.get("registry_total_tons_per_year"),
        "yield_coverage_share": agg.get("yield_coverage_share"),
    }


# ── Per-anchor row builder ───────────────────────────────────────────────


def _anchor_row(run_dir: Path) -> dict[str, Any]:
    registry_path = _resolve_registry(run_dir)
    if registry_path is None:
        return {"run_dir": str(run_dir), "error": "no registry"}
    payload = _read_json(registry_path)
    candidates = payload.get("candidates") or []
    anchor = (payload.get("anchor_site") or {})

    tiers = _tier_breakdown(candidates)
    categories = _category_breakdown(candidates)
    gdv = _category_gdv(candidates)
    cited = tiers.get("web_evidence_cited", 0)

    return {
        "run_dir": str(run_dir.relative_to(ROOT)) if run_dir.is_relative_to(ROOT) else str(run_dir),
        "run_ref": run_dir.name,
        "slug": run_dir.parents[1].name if run_dir.parents[1] else "",
        "anchor": {
            "lat": anchor.get("lat"),
            "lon": anchor.get("lon"),
        },
        "n_candidates": len(candidates),
        "tier_counts": tiers,
        "category_counts": categories,
        "category_gdv": gdv,
        "citation_share": round(cited / len(candidates), 4) if candidates else 0.0,
        "exclusion_leaks": _exclusion_leak_count(candidates),
        "provider_calls": _provider_counts(run_dir),
        "dcf": _dcf_summary(run_dir),
        "asset_yield": _yield_summary(run_dir),
    }


# ── Renderer ─────────────────────────────────────────────────────────────


_CATEGORY_ORDER = (
    "industrial_land", "residential_land", "commercial_land",
    "agricultural_land", "mixed_development_land", "transit_oriented_land",
)


def _render(rows: list[dict[str, Any]]) -> str:
    lines: list[str] = []
    lines.append("# Cross-Anchor Max-Power Sweep Analysis")
    lines.append("")
    lines.append(
        f"**Generated:** {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')}"
    )
    lines.append(f"**Anchors compared:** {len(rows)}")
    lines.append("")
    lines.append(
        "_Every metric below is computed from each run's own enriched "
        "registry. No headline number is carried across anchors._"
    )
    lines.append("")
    lines.append("---")
    lines.append("")

    # ── 1 · Anchor identity ─────────────────────────────────────────────
    lines.append("## 1 · Anchors")
    lines.append("")
    lines.append("| Slug | Run ref | Anchor lat / lon | Candidates |")
    lines.append("|---|---|---|---:|")
    for r in rows:
        lat = r.get("anchor", {}).get("lat")
        lon = r.get("anchor", {}).get("lon")
        lat_s = f"{lat:.4f}" if isinstance(lat, (int, float)) else "?"
        lon_s = f"{lon:.4f}" if isinstance(lon, (int, float)) else "?"
        lines.append(
            f"| `{r.get('slug','?')}` | `{r.get('run_ref','?')}` | "
            f"{lat_s} / {lon_s} | {r.get('n_candidates', 0)} |"
        )
    lines.append("")

    # ── 2 · Citation share + tier breakdown ────────────────────────────
    lines.append("## 2 · Citation share by anchor (the honest metric)")
    lines.append("")
    lines.append("| Slug | n | Tier-1 share | Tier-1 cited | Scaled estimate | No info |")
    lines.append("|---|---:|---:|---:|---:|---:|")
    for r in rows:
        tc = r.get("tier_counts", {})
        lines.append(
            f"| `{r.get('slug','?')}` | {r.get('n_candidates', 0)} | "
            f"{100*r.get('citation_share',0):.1f} % | {tc.get('web_evidence_cited', 0)} | "
            f"{tc.get('scaled_estimate', 0)} | {tc.get('no_info_extracted', 0)} |"
        )
    lines.append("")
    lines.append(
        "_Tier-1 share is the share of approved candidates whose GDV was "
        "extracted directly from a cited web source. It is the platform's "
        "primary defensibility metric._"
    )
    lines.append("")

    # ── 3 · Category yield per anchor ──────────────────────────────────
    lines.append("## 3 · Candidate yield by category × anchor")
    lines.append("")
    header = "| Category | " + " | ".join(r.get("slug", "?") for r in rows) + " |"
    lines.append(header)
    lines.append("|---|" + "---:|" * len(rows))
    for cat in _CATEGORY_ORDER:
        row = f"| `{cat}`"
        for r in rows:
            row += f" | {r.get('category_counts', {}).get(cat, 0)}"
        row += " |"
        lines.append(row)
    lines.append("")

    # ── 4 · Aggregate GDV by category × anchor ─────────────────────────
    lines.append("## 4 · Aggregate GDV by category × anchor")
    lines.append("")
    lines.append(header)
    lines.append("|---|" + "---:|" * len(rows))
    for cat in _CATEGORY_ORDER:
        row = f"| `{cat}`"
        for r in rows:
            t = r.get("category_gdv", {}).get(cat, 0)
            row += f" | {int(t):,}" if t else " | -"
        row += " |"
        lines.append(row)
    lines.append("")

    # ── 5 · DCF — tier-aware IRR per anchor ────────────────────────────
    lines.append("## 5 · DCF — tier-aware IRR per anchor (P9.A3)")
    lines.append("")
    lines.append(
        "| Slug | Tier-1 only IRR | High-confidence IRR | Full envelope IRR | NPV (€) | Tier-1 share |"
    )
    lines.append("|---|---:|---:|---:|---:|---:|")
    for r in rows:
        dcf = r.get("dcf") or {}
        irr_t1 = dcf.get("irr_tier1_only_pct")
        irr_hc = dcf.get("irr_high_confidence_pct")
        irr_full = dcf.get("irr_full_envelope_pct")
        npv = dcf.get("npv_eur")
        share = dcf.get("share_tier1")
        lines.append(
            f"| `{r.get('slug','?')}` | "
            f"{f'{irr_t1:.2f} %' if isinstance(irr_t1,(int,float)) else '-'} | "
            f"{f'{irr_hc:.2f} %' if isinstance(irr_hc,(int,float)) else '-'} | "
            f"{f'{irr_full:.2f} %' if isinstance(irr_full,(int,float)) else '-'} | "
            f"{f'{int(npv):,}' if isinstance(npv,(int,float)) else '-'} | "
            f"{f'{100*share:.1f} %' if isinstance(share,(int,float)) else '-'} |"
        )
    lines.append("")
    lines.append(
        "_Tier-1-only IRR scales projected revenue by the cited-evidence "
        "share — the strictest defensibility envelope. Full-envelope IRR "
        "treats every approved candidate as equally well-sourced._"
    )
    lines.append("")

    # ── 6 · Asset-yield reconciliation per anchor ──────────────────────
    lines.append("## 6 · Asset yield — plant-only vs registry-aggregate (P9.A4)")
    lines.append("")
    lines.append(
        "| Slug | Plant-only (Nm³/y) | Registry aggregate (Nm³/y) | Registry t/y | Coverage |"
    )
    lines.append("|---|---:|---:|---:|---:|")
    for r in rows:
        bm = r.get("asset_yield") or {}
        po = bm.get("plant_only_y")
        agg = bm.get("registry_aggregate_y")
        ttot = bm.get("registry_total_t_per_year")
        cov = bm.get("yield_coverage_share")
        lines.append(
            f"| `{r.get('slug','?')}` | "
            f"{f'{int(po):,}' if isinstance(po,(int,float)) else '-'} | "
            f"{f'{int(agg):,}' if isinstance(agg,(int,float)) else '-'} | "
            f"{f'{int(ttot):,}' if isinstance(ttot,(int,float)) else '-'} | "
            f"{f'{100*cov:.0f} %' if isinstance(cov,(int,float)) else '-'} |"
        )
    lines.append("")
    lines.append(
        "_The registry-aggregate figure consumes the same GDV envelope "
        "as the DCF and applies category-specific yields from "
        "`config/asset_yields.yaml`. Implied conversion should fall "
        "within 50-200 Nm³/t for any healthy run._"
    )
    lines.append("")

    # ── 7 · Provider call counts ────────────────────────────────────────
    lines.append("## 7 · Provider call counts per anchor")
    lines.append("")
    providers = sorted(_PROVIDER_PATTERNS.keys())
    header = "| Slug | " + " | ".join(providers) + " |"
    lines.append(header)
    lines.append("|---|" + "---:|" * len(providers))
    for r in rows:
        pc = r.get("provider_calls", {}) or {}
        row = f"| `{r.get('slug','?')}`"
        for p in providers:
            n = pc.get(p, 0)
            row += f" | {n}" if n else " | -"
        row += " |"
        lines.append(row)
    lines.append("")
    lines.append(
        "_Zero-count columns show providers that are wired in code but "
        "did not actually fire on this run. Capability claims should "
        "reference exercised providers only._"
    )
    lines.append("")

    # ── 8 · Exclusion-category leaks (P9.A1) ───────────────────────────
    lines.append("## 8 · Exclusion-category leaks (P9.A1)")
    lines.append("")
    lines.append("| Slug | Approved | Name-token leaks | Status |")
    lines.append("|---|---:|---:|---|")
    for r in rows:
        leaks = r.get("exclusion_leaks", 0)
        status = "PASS" if leaks == 0 else f"FAIL ({leaks} leaks)"
        lines.append(
            f"| `{r.get('slug','?')}` | {r.get('n_candidates', 0)} | {leaks} | {status} |"
        )
    lines.append("")
    lines.append(
        "_Counts candidates whose company_name matches an excluded-category "
        "regex (the classes with the strongest exclusion contract). "
        "Should be 0 across the board after P9.A1 is wired._"
    )
    lines.append("")

    # ── Footer ─────────────────────────────────────────────────────────
    lines.append("---")
    lines.append("")
    lines.append(
        "*Compiled by `scripts/build_comparative_analysis.py` (P9.B3). "
        "Every figure is recomputed from each anchor's enriched registry, "
        "pipeline log, dcf_analysis.json, and business_case_projection.json.*"
    )
    lines.append("")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--run-dirs", type=Path, nargs="+", required=True,
        help="Run directories to compare (typically the 4 anchors' latest runs).",
    )
    parser.add_argument(
        "--out", type=Path,
        default=ROOT / "reports" / "deliverable" / "FOUR_ANCHOR_ANALYSIS.md",
    )
    args = parser.parse_args(argv)

    rows: list[dict[str, Any]] = []
    for run_dir in args.run_dirs:
        run_dir = run_dir.resolve()
        if not run_dir.is_dir():
            print(f"warn: skipping (not a dir): {run_dir}", file=sys.stderr)
            continue
        rows.append(_anchor_row(run_dir))

    if not rows:
        raise SystemExit("No usable run directories.")

    body = _render(rows)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(body, encoding="utf-8")
    rel = args.out.relative_to(ROOT) if args.out.is_relative_to(ROOT) else args.out
    print(f"wrote {rel}  ({len(body):,} chars)")
    print(f"anchors compared: {len(rows)}")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main(sys.argv[1:]))
