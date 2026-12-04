#!/usr/bin/env python
"""Post-load specialist sweep with H1/H2/H3 stack.

Walks a saved `approved_candidate_registry.json`, runs every candidate
through the same upgrade ladder the live qualify path now uses:

    H1  ─ CRAG-style retrieval evaluator on the per-candidate Brave
          snippet blob (already in `provenance_bundle.evidence_items`).
        ─ FLARE active re-search hop is OFF by default in this script
          (we already have the original snippets — no need for fresh
          Brave calls). Override with --enable-active-research if you
          want a second hop per candidate.
        ─ LongRAG PDF reader fires on any PDF URL found in the snippets
          (default ON; toggle with --no-pdf).
    H2.A ─ Multi-registry fan-out (cadastre + land registry + planning authority + zoning board + land office).
    H2.B ─ Persistent entity capacity KG: seed-on-load + upsert.
    H3.A ─ Sentinel-2 size proxy (OFF unless --sentinel).
    Specialist factor scaling — safety-net Tier-3 if everything misses.

The sweep is deterministic and TPM-free: no LLM calls are made anywhere
in this script. The H1 pipeline runs against the snippets the LLM
already saw on the original run, so the only side-effect is upgrading
candidates whose evidence contained signal the LLM missed in one shot.

Usage:
    python scripts/apply_specialists_post_load.py \\
        data/scenarios/example_operator_example_example_site/runs/<run_ref>/04_agentic/approved_candidate_registry.json \\
        [--inplace]                         # rewrite the same file
        [--dry-run]                         # compute deltas, do not write
        [--no-h1]                           # disable H1 pipeline
        [--no-pdf]                          # disable PDF extraction
        [--enable-active-research]          # let H1 fire a follow-up Brave query
        [--sentinel]                        # enable H3.A Sentinel-2 size proxy
        [--workers N]                       # PDF + KG concurrency (default 4)
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

# Strong tiers — DO NOT overwrite with weaker provenance.
PRESERVED_TIERS = frozenset({
    "inventory_volume_tpd",
    "web_evidence_cited",
})


def _evidence_blob_for_h1(candidate: dict[str, Any]) -> str:
    """Reassemble a flat snippet blob from `provenance_bundle.evidence_items`.

    The H1 enrichment expects a string; we concatenate every evidence
    item's `[title (url): snippet]` line so the retrieval evaluator can
    regex-scan it just like it would a fresh Brave response. The PDF
    extractor picks any `.pdf` URL out of this same blob.
    """
    pb = candidate.get("provenance_bundle", {}) or {}
    items = pb.get("evidence_items") or []
    if not items:
        return ""
    lines: list[str] = []
    for item in items:
        url = (item.get("url") or "").strip()
        snippet = (item.get("snippet") or "").strip()
        source = (item.get("source") or "").strip()
        if not snippet:
            continue
        prefix = f"- [{source}]"
        if url:
            prefix += f" ({url})"
        lines.append(f"{prefix}: {snippet}")
    return "\n".join(lines)


def _enrich_with_h1(
    candidate: dict[str, Any],
    *,
    enable_active_research: bool,
    enable_pdf: bool,
) -> str:
    """Run the H1 evidence pipeline against the candidate's saved snippets.

    Returns the enriched blob (with `[H1_VERDICT …]` / `[H1_PDF …]`
    headers) ready for the specialist override hook.
    """
    from src.agentic_layer.services.evidence_enrichment import enrich_evidence_blob

    blob = _evidence_blob_for_h1(candidate)
    if not blob:
        return ""

    category = (
        candidate.get("optimizer_category")
        or candidate.get("category")
        or ""
    ).strip().lower()

    # We don't make fresh Brave calls in post-load mode unless explicitly
    # asked — there's no fresh-evidence value if we already have the
    # original snippets.
    search_callback = None
    if enable_active_research:
        try:
            from src.agentic_layer.maps_provider import BraveSearchProvider
            brave = BraveSearchProvider()

            def _search(query: str) -> list[dict[str, Any]]:
                try:
                    res = brave.search_web(query=query, count=5)
                except Exception:
                    return []
                return list(res.get("results", []) or [])

            search_callback = _search
        except Exception:
            search_callback = None

    enriched = enrich_evidence_blob(
        blob,
        candidate=candidate,
        category=category,
        search_callback=search_callback,
        enable_active_research=enable_active_research,
        enable_pdf_extraction=enable_pdf,
    )
    return enriched.blob


def _stub_agent_for_override():
    """Construct a minimal LandIntelAgent shell that exposes the
    `_apply_specialist_override` method without touching the LLM client
    initialisation."""
    from src.agentic_layer.land_intel_agent import LandIntelAgent
    agent = LandIntelAgent.__new__(LandIntelAgent)
    agent.current_run_ref = os.getenv("REOS_POSTLOAD_RUN_REF", "postload_sweep")
    return agent


def _candidate_to_qualified(candidate: dict[str, Any]):
    """Build a `QualifiedDiscoveryCandidate` BaseModel from a saved-registry row.

    The registry has more fields than the schema; we extract just what
    the override pipeline needs and drop the rest. Defaults fill in any
    missing values so the schema's validators don't error on coerced ints.
    """
    from src.agentic_layer.land_intel_agent import QualifiedDiscoveryCandidate
    return QualifiedDiscoveryCandidate(
        company_name=str(candidate.get("company_name") or candidate.get("name") or ""),
        category=str(candidate.get("category") or candidate.get("optimizer_category") or ""),
        estimated_gdv=candidate.get("estimated_gdv"),
        valuation_tier=str(candidate.get("valuation_tier") or "no_info_extracted"),
        valuation_citation=candidate.get("valuation_citation"),
        specialist_audit=candidate.get("specialist_audit"),
        land_relevance_score=float(candidate.get("land_relevance_score") or 0.0),
        treatability=str(candidate.get("treatability") or "medium"),
        handling_difficulty=str(candidate.get("handling_difficulty") or "medium"),
        contact_priority=str(candidate.get("contact_priority") or "medium"),
        confidence_score=float(candidate.get("confidence_score") or 0.5),
        reasoning=str(candidate.get("reasoning") or ""),
        gdv_support=str(candidate.get("gdv_support") or "strong"),
    )


def _apply_qualified_back(candidate: dict[str, Any], qualified) -> dict[str, Any]:
    """Merge the override hook's updates back into the saved-registry candidate."""
    candidate["estimated_gdv"] = qualified.estimated_gdv
    candidate["valuation_tier"] = qualified.valuation_tier
    candidate["valuation_citation"] = qualified.valuation_citation
    if qualified.specialist_audit is not None:
        candidate["specialist_audit"] = qualified.specialist_audit
    candidate["confidence_score"] = qualified.confidence_score
    candidate["reasoning"] = qualified.reasoning
    return candidate


def apply_full_stack_to_candidate(
    candidate: dict[str, Any],
    *,
    agent,
    enable_h1: bool,
    enable_active_research: bool,
    enable_pdf: bool,
) -> dict[str, Any]:
    """Run a single candidate through the full upgrade ladder."""
    current_tier = (candidate.get("valuation_tier") or "").strip()
    if current_tier in PRESERVED_TIERS:
        candidate["_specialist_status"] = f"preserved:{current_tier}"
        return candidate

    qualified = _candidate_to_qualified(candidate)

    # H1 enrichment from saved snippets (no network unless active-research).
    if enable_h1:
        try:
            web_evidence = _enrich_with_h1(
                candidate,
                enable_active_research=enable_active_research,
                enable_pdf=enable_pdf,
            )
        except Exception as exc:  # noqa: BLE001
            web_evidence = ""
            candidate.setdefault("_h1_warnings", []).append(
                f"enrichment_failed:{type(exc).__name__}"
            )
    else:
        web_evidence = ""

    # Run the same override hook the live qualify path uses. This invokes:
    #   1. _maybe_apply_kg_seed       (H2.B seed-on-load)
    #   2. _maybe_apply_h1_verdict    (H1 verdict short-circuit)
    #   3. registry fan-out via specialist (H2.A)
    #   4. Sentinel-2 (H3.A) is included if REOS_H3_SENTINEL_SIZE_PROXY=true
    try:
        updated = agent._apply_specialist_override(  # noqa: SLF001
            result=qualified,
            listing=candidate,
            web_evidence=web_evidence,
        )
    except Exception as exc:  # noqa: BLE001
        candidate["_specialist_status"] = f"override_failed:{type(exc).__name__}:{exc}"
        return candidate

    if updated is None:
        candidate["_specialist_status"] = "override_returned_none"
        return candidate

    candidate = _apply_qualified_back(candidate, updated)
    candidate["_specialist_status"] = f"applied:{updated.valuation_tier}"
    return candidate


def sweep_registry(
    registry_path: Path,
    *,
    inplace: bool,
    dry_run: bool,
    enable_h1: bool,
    enable_active_research: bool,
    enable_pdf: bool,
    enable_sentinel: bool,
    workers: int,
) -> dict[str, Any]:
    """Walk a registry and apply the upgrade ladder to every candidate."""
    if enable_sentinel:
        os.environ["REOS_H3_SENTINEL_SIZE_PROXY"] = "true"

    payload = json.loads(registry_path.read_text(encoding="utf-8"))
    candidates = payload.get("candidates") or []
    if not candidates:
        raise SystemExit(f"No candidates found in {registry_path}")

    before_tiers = Counter(c.get("valuation_tier") for c in candidates)
    before_null = sum(1 for c in candidates if c.get("estimated_gdv") in (None, ""))

    agent = _stub_agent_for_override()

    # Workers parallelise PDF fetches across candidates (KG writes are
    # thread-safe via the singleton's write lock).
    workers = max(1, int(workers))
    if workers == 1:
        updated = [
            apply_full_stack_to_candidate(
                copy.deepcopy(c),
                agent=agent,
                enable_h1=enable_h1,
                enable_active_research=enable_active_research,
                enable_pdf=enable_pdf,
            )
            for c in candidates
        ]
    else:
        updated = [None] * len(candidates)  # type: ignore[list-item]
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = {
                pool.submit(
                    apply_full_stack_to_candidate,
                    copy.deepcopy(c),
                    agent=agent,
                    enable_h1=enable_h1,
                    enable_active_research=enable_active_research,
                    enable_pdf=enable_pdf,
                ): i
                for i, c in enumerate(candidates)
            }
            for fut in as_completed(futures):
                idx = futures[fut]
                try:
                    updated[idx] = fut.result()
                except Exception as exc:  # noqa: BLE001
                    src = copy.deepcopy(candidates[idx])
                    src["_specialist_status"] = f"executor_failed:{exc}"
                    updated[idx] = src

    after_tiers = Counter(c.get("valuation_tier") for c in updated)
    after_null = sum(1 for c in updated if c.get("estimated_gdv") in (None, ""))

    # Tier-shift bookkeeping.
    upgrades: dict[str, int] = Counter()
    for before_cand, after_cand in zip(candidates, updated):
        before_t = before_cand.get("valuation_tier") or "unknown"
        after_t = after_cand.get("valuation_tier") or "unknown"
        if before_t != after_t:
            upgrades[f"{before_t}->{after_t}"] += 1

    summary = {
        "registry_path": str(registry_path),
        "candidate_count": len(candidates),
        "flags": {
            "h1": enable_h1,
            "active_research": enable_active_research,
            "pdf": enable_pdf,
            "sentinel": enable_sentinel,
            "workers": workers,
        },
        "before": {
            "null_gdv": before_null,
            "tiers": dict(before_tiers),
        },
        "after": {
            "null_gdv": after_null,
            "tiers": dict(after_tiers),
        },
        "delta": {
            "null_gdv_recovered": before_null - after_null,
            "tier_shifts": dict(upgrades),
            "status_breakdown": dict(Counter(c.get("_specialist_status") for c in updated)),
        },
    }

    if not dry_run:
        payload["candidates"] = updated
        payload.setdefault("post_load_specialist_sweep", {}).update(summary)
        target = registry_path if inplace else registry_path.with_suffix(".specialists.json")
        target.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        summary["written_to"] = str(target)
    else:
        summary["written_to"] = None
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("registry", type=Path)
    parser.add_argument("--inplace", action="store_true",
                        help="Rewrite the source registry in place (default: sidecar .specialists.json)")
    parser.add_argument("--dry-run", action="store_true",
                        help="Compute the delta but do not write")
    parser.add_argument("--no-h1", action="store_true",
                        help="Disable the H1 evidence-enrichment pipeline entirely")
    parser.add_argument("--no-pdf", action="store_true",
                        help="Disable the H1.C PDF reader stage")
    parser.add_argument("--enable-active-research", action="store_true",
                        help="Let H1 fire a follow-up Brave query per candidate (network cost)")
    parser.add_argument("--sentinel", action="store_true",
                        help="Enable the H3.A Sentinel-2 size proxy enricher")
    parser.add_argument("--workers", type=int, default=4,
                        help="Concurrent candidate workers (default 4)")
    args = parser.parse_args(argv)
    if not args.registry.exists():
        raise SystemExit(f"registry not found: {args.registry}")
    summary = sweep_registry(
        args.registry,
        inplace=args.inplace,
        dry_run=args.dry_run,
        enable_h1=not args.no_h1,
        enable_active_research=args.enable_active_research,
        enable_pdf=not args.no_pdf,
        enable_sentinel=args.sentinel,
        workers=args.workers,
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
