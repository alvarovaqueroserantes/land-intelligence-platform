#!/usr/bin/env python
"""P9.A2 — Per-run summary writer.

Emits ``<run_dir>/exports/RUN_SUMMARY.md`` for the supplied run. Reuses
:func:`scripts.export_run_candidates.build_rows` for the flattened
registry view, then layers on the three metrics the PO's audit asked us
to surface honestly:

  • **citation share by tier** — every value computed from the run's
    own registry (no cross-run carry-over of headline numbers).
  • **provider call counts** — parsed from ``logs/pipeline.log`` so
    the report reflects what actually fired, not what the architecture
    is capable of.
  • **HARD ZERO leak count** — uses the P9.A1 name-token regex to
    audit whether any excluded-category candidates slipped through the
    strict-quota filter.

The first line of the output report is ``# <run_ref> · Run Summary``
so the file cannot be confused with another run's audit.

Usage:
    python scripts/build_run_summary.py --run-dir <run_dir>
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


# ── Tier-label helper ─────────────────────────────────────────────────────


_TIER_LABEL = {
    "web_evidence_cited":     "Tier 1 · cited web evidence",
    "inventory_volume_tpd":   "Tier 1.5 · inventory volume",
    "public_registry_lookup": "Tier 2 · public registry",
    "satellite_size_proxy":   "Tier 2.5 · satellite footprint",
    "industry_code_inferred": "Tier 2.5 · industry code",
    "scaled_estimate":        "Tier 3 · scaled estimate",
    "density_model":          "Tier 3 · density model",
    "no_info_extracted":      "Tier 4 · no info extracted",
}


def _pct(num: int, denom: int) -> str:
    return f"{(100.0 * num / denom):.1f} %" if denom else "0.0 %"


# ── Citation share ────────────────────────────────────────────────────────


def _citation_block(candidates: list[dict[str, Any]]) -> list[str]:
    n = len(candidates)
    tiers = Counter(c.get("valuation_tier") or "no_info_extracted" for c in candidates)
    lines = ["## Citation share by tier", ""]
    lines.append("| Tier | Count | Share |")
    lines.append("|---|---:|---:|")
    for tier_key, label in _TIER_LABEL.items():
        c = tiers.get(tier_key, 0)
        if c == 0:
            continue
        lines.append(f"| {label} | {c} | {_pct(c, n)} |")
    cited = tiers.get("web_evidence_cited", 0)
    lines.append("")
    lines.append(
        f"**Cited (Tier-1) share:** {cited} / {n} = **{_pct(cited, n)}**"
    )
    lines.append("")
    return lines


# ── Provider call counts ──────────────────────────────────────────────────


_PROVIDER_PATTERNS: dict[str, re.Pattern[str]] = {
    "brightdata_trigger":   re.compile(r"BrightData /trigger accepted", re.IGNORECASE),
    "brightdata_scrape":    re.compile(r"BrightData /scrape", re.IGNORECASE),
    "brave_search":         re.compile(r"api\.search\.brave\.com"),
    "overpass":             re.compile(r"overpass-api\.de"),
    "google_places":        re.compile(r"places\.googleapis|maps\.googleapis"),
    "yahoo_polyglot":       re.compile(r"search\.yahoo\.com"),
    "sentinel2":            re.compile(r"sentinel|landsatlook|stac\b", re.IGNORECASE),
    "wikidata":             re.compile(r"wikidata\.org|query\.wikidata\.org"),
    "opencorporates":       re.compile(r"opencorporates\.com"),
    "gleif":                re.compile(r"gleif\.org|api\.gleif"),
    "openai":               re.compile(r"api\.openai\.com"),
    "anthropic":            re.compile(r"api\.anthropic\.com"),
}


def _count_provider_calls(log_path: Path) -> dict[str, int]:
    counts: dict[str, int] = {k: 0 for k in _PROVIDER_PATTERNS}
    if not log_path.is_file():
        return counts
    try:
        with log_path.open("r", encoding="utf-8", errors="replace") as fh:
            for line in fh:
                for provider, pattern in _PROVIDER_PATTERNS.items():
                    if pattern.search(line):
                        counts[provider] += 1
    except OSError:
        pass
    return counts


def _provider_block(log_path: Path) -> list[str]:
    counts = _count_provider_calls(log_path)
    lines = ["## Provider call counts (from `logs/pipeline.log`)", ""]
    lines.append("| Provider | Calls | Exercised? |")
    lines.append("|---|---:|---|")
    label_map = {
        "brightdata_trigger":   "BrightData (trigger)",
        "brightdata_scrape":    "BrightData (scrape)",
        "brave_search":         "Brave Search",
        "overpass":             "Overpass / OSM",
        "google_places":        "Google Places",
        "yahoo_polyglot":       "Yahoo (polyglot fallback)",
        "sentinel2":            "Sentinel-2 satellite",
        "wikidata":             "Wikidata",
        "opencorporates":       "OpenCorporates",
        "gleif":                "GLEIF",
        "openai":               "OpenAI (LLM)",
        "anthropic":            "Anthropic (LLM)",
    }
    for key, label in label_map.items():
        n = counts[key]
        flag = "YES" if n > 0 else "no"
        lines.append(f"| {label} | {n} | {flag} |")
    lines.append("")
    lines.append(
        "_Honest distinction: zero-count rows are wired in code but did **not** "
        "fire during this run. Capability-statements about multi-channel "
        "sourcing should reference exercised providers only._"
    )
    lines.append("")
    return lines


# ── HARD ZERO leak audit ──────────────────────────────────────────────────


def _hard_zero_audit(
    candidates: list[dict[str, Any]], manifest: dict[str, Any]
) -> list[str]:
    """Audit the registry for category-name leaks using the P9.A1
    regex. Two regimes:

    • **Manifest declares strict-zero** for one or more categories →
      any name-match is a hard LEAK (the platform should have dropped
      it). Result table is labelled accordingly.
    • **Manifest is silent** (no strict-zero) → the audit still runs
      and reports name-token MATCHES as informational signal. Useful
      for HARD ZERO scenarios where the manifest file was not archived
      but the operator wanted strict exclusion.
    """
    discovery = manifest.get("discovery", {}) or {}
    quotas = discovery.get("per_category_quotas", {}) or {}
    strategy = (discovery.get("quota_strategy") or "fill_down").strip().lower()
    declared = {
        str(c).strip().lower()
        for c, q in quotas.items()
        if strategy == "strict" and int(q or 0) == 0
    }

    # Always scan against every excluded category in the registry, even
    # when the manifest didn't declare strict-zero. This catches
    # excluded-category leaks regardless of intent.
    scan_categories = declared if declared else set(EXCLUSION_NAME_PATTERNS.keys())

    matches: list[tuple[str, str, str]] = []
    for c in candidates:
        name = str(c.get("company_name") or c.get("name") or "")
        for cat in scan_categories:
            if name_matches_excluded_category(name, cat):
                matches.append((name, cat, str(c.get("optimizer_category") or "?")))
                break

    lines = ["## Exclusion-category audit", ""]
    if declared:
        lines.append(
            f"**Manifest strict-zero categories:** `{', '.join(sorted(declared))}`"
        )
        lines.append("")
        if not matches:
            lines.append("**Result:** ✅ 0 leaks — name-token audit clean.")
        else:
            lines.append(
                f"**Result:** ⚠️  **{len(matches)} leaks detected** — "
                "candidates whose company_name matches a strict-zero category "
                "but were nonetheless approved. After P9.A1 is deployed in "
                "the qualify pipeline this number must be 0."
            )
    else:
        lines.append(
            "_Manifest does not declare strict-zero categories. The audit "
            "below scans for excluded-category name tokens as a signal — "
            f"finding {len(matches)} match(es) is informational, not a fault, "
            "unless the operator intended HARD ZERO for those categories._"
        )

    if matches:
        lines.append("")
        lines.append("| Company name | Name-token category | Was tagged as |")
        lines.append("|---|---|---|")
        for name, expected_cat, was_cat in matches[:25]:
            lines.append(f"| {name} | `{expected_cat}` | `{was_cat}` |")
        if len(matches) > 25:
            lines.append(f"| _…{len(matches) - 25} more rows omitted…_ | | |")
    lines.append("")
    return lines


# ── Manifest helper ───────────────────────────────────────────────────────


def _read_manifest(run_dir: Path) -> dict[str, Any]:
    """Recover the deployment manifest used for this run.

    Looks for ``manifests/*.yaml`` first; falls back to nothing if the
    run pre-dates the manifest-archival commit."""
    manifests_dir = run_dir / "manifests"
    if manifests_dir.is_dir():
        for candidate in sorted(manifests_dir.glob("*.yaml")):
            try:
                import yaml
                return yaml.safe_load(candidate.read_text(encoding="utf-8")) or {}
            except Exception:  # noqa: BLE001
                continue
    return {}


# ── Header + run identity ─────────────────────────────────────────────────


def _header_block(run_dir: Path, candidates: list[dict[str, Any]], reg: dict[str, Any]) -> list[str]:
    anchor = reg.get("anchor_site") or {}
    return [
        f"# {run_dir.name} · Run Summary",
        "",
        f"**Generated:** {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')}",
        f"**Run directory:** `{run_dir.relative_to(ROOT)}`",
        f"**Anchor:** lat={anchor.get('lat'):.5f}, lon={anchor.get('lon'):.5f}"
        if anchor.get('lat') is not None else "**Anchor:** (not recorded)",
        f"**Approved candidates:** {len(candidates)}",
        "",
        "_Every figure in this report is computed from THIS run's registry. "
        "No headline numbers carry over from prior runs._",
        "",
    ]


# ── Main ──────────────────────────────────────────────────────────────────


def _resolve_registry_path(run_dir: Path) -> Path:
    """Prefer the post-enrichment registry when present so the summary
    reflects the latest specialist verdicts (P9.A2)."""
    candidates = [
        run_dir / "exports" / "approved_candidate_registry_enriched.json",
        run_dir / "04_agentic" / "approved_candidate_registry.specialists.json",
        run_dir / "04_agentic" / "approved_candidate_registry.json",
        run_dir / "04_agentic" / "maps_candidate_registry.json",
    ]
    for p in candidates:
        if p.is_file():
            return p
    raise SystemExit(f"No candidate registry under {run_dir}")


def build(run_dir: Path) -> str:
    reg_path = _resolve_registry_path(run_dir)
    reg = json.loads(reg_path.read_text(encoding="utf-8"))
    candidates = reg.get("candidates") or []

    manifest = _read_manifest(run_dir)
    log_path = run_dir / "logs" / "pipeline.log"

    parts: list[str] = []
    parts.extend(_header_block(run_dir, candidates, reg))
    parts.append("---")
    parts.append("")
    parts.extend(_citation_block(candidates))
    parts.append("---")
    parts.append("")
    parts.extend(_provider_block(log_path))
    parts.append("---")
    parts.append("")
    parts.extend(_hard_zero_audit(candidates, manifest))
    parts.append("---")
    parts.append("")
    parts.append(
        "*Compiled by `scripts/build_run_summary.py` (P9.A2). Citation share "
        "uses the registry's `valuation_tier` field; provider counts use the "
        "run's `logs/pipeline.log`; leak audit uses the regex registry at "
        "`src/agentic_layer/specialists/_factory.py::EXCLUSION_NAME_PATTERNS`.*"
    )
    parts.append("")
    return "\n".join(parts)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--run-dir", type=Path, required=True,
        help="Run directory to summarise (e.g. data/scenarios/<slug>/runs/<RUN>)",
    )
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args(argv)

    run_dir: Path = args.run_dir.resolve()
    if not run_dir.is_dir():
        raise SystemExit(f"Run directory not found: {run_dir}")

    body = build(run_dir)
    out = args.out or (run_dir / "exports" / "RUN_SUMMARY.md")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(body, encoding="utf-8")
    rel = out.relative_to(ROOT) if out.is_relative_to(ROOT) else out
    print(f"wrote {rel}  ({len(body):,} chars)")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main(sys.argv[1:]))
