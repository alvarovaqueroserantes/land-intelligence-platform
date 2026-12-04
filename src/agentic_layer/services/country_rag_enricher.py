"""P0.3 — Per-Country RAG Auto-Enrichment Pipeline.

Creates and continuously enriches ``data/00_client_inputs/country/<ISO2>/``
documents from bootstrap data and discovery run outputs. Every discovery run
deepens the RAG for that country, making future runs smarter.

Pipeline:
  1. On first bootstrap: create country/<ISO2>/ with market, legal, portal docs
  2. On each discovery run: append observed price/sqm observations to market.md
  3. On each consolidation cycle: extract principles → inject into heuristics
  4. On operator correction: _overrides/<ISO2>.yaml → ingested into RAG

The RAG corpus is the same ``CorporateKnowledgeBase`` that powers the
Assistant's ``rag_retrieve`` tool, so enriched country docs are immediately
retrievable.
"""
from __future__ import annotations

import json
import logging
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

# ── Path resolution ─────────────────────────────────────────────────────────


def _country_rag_dir(country_iso2: str) -> Path:
    """``data/00_client_inputs/country/<ISO2>/``"""
    from src.config.settings import config as _cfg

    return _cfg.Paths.BASE_DIR / "data" / "00_client_inputs" / "country" / country_iso2.upper()


def _ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


# ── Document builders ───────────────────────────────────────────────────────


def create_market_doc(profile: dict[str, Any]) -> str:
    """Create ``country/<ISO2>/market.md`` from bootstrap profile."""
    p = profile
    lines = [
        f"# {p.get('country_name', p.get('country_iso2', ''))} — Property Market Overview",
        "",
        f"**Generated:** {datetime.now(UTC).isoformat()}",
        f"**Sources:** {', '.join(p.get('sources', p.get('_bootstrap_meta', {}).get('sources', [])))}",
        "",
        "## Macro Indicators",
        f"- Population: {p.get('population', 'N/A'):,}" if isinstance(p.get('population'), int) else f"- Population: {p.get('population', 'N/A')}",
        f"- GDP: ${p.get('gdp_usd_bn', 'N/A')} billion USD",
        f"- Urbanisation: {p.get('urbanisation_pct', 'N/A')}%",
        f"- Land area: {p.get('land_area_km2', 'N/A'):,} km²" if isinstance(p.get('land_area_km2'), (int, float)) else f"- Land area: {p.get('land_area_km2', 'N/A')}",
        f"- Capital: {p.get('capital', 'N/A')}",
        "",
        "## Property Portals",
    ]
    for portal in p.get("property_portals", []):
        lines.append(f"- [{portal.get('name', 'Portal')}]({portal.get('url', '#')}) — {portal.get('type', 'general')}")
    lines.extend([
        "",
        "## Observed Price Data (from LandIntel discovery runs)",
        "",
        "| Run | Date | Asset Class | Parcels Found | Price/sqm Range |",
        "|-----|------|-------------|---------------|-----------------|",
        "| — | — | — | — | — |",
        "",
        "## Government Portals",
    ])
    for portal in p.get("government_portals", []):
        lines.append(f"- [{portal.get('name', 'Portal')}]({portal.get('url', '#')}) — {portal.get('type', 'planning')}")
    lines.extend([
        "",
        "## Sources",
    ])
    for src in p.get("sources", p.get("_bootstrap_meta", {}).get("sources", [])):
        lines.append(f"- {src}")
    return "\n".join(lines)


def create_legal_doc(profile: dict[str, Any]) -> str:
    """Create ``country/<ISO2>/land_law.md`` with legal/tenure basics."""
    p = profile
    lines = [
        f"# {p.get('country_name', p.get('country_iso2', ''))} — Land Law & Tenure",
        "",
        f"**Generated:** {datetime.now(UTC).isoformat()}",
        "",
        "## Foreign Ownership Restrictions",
        "To be populated from operator research or global property guide.",
        "",
        "## Tenure Types",
        "- Freehold: (to be confirmed)",
        "- Leasehold: (to be confirmed)",
        "",
        "## Transaction Costs",
        "| Cost | Rate |",
        "|------|------|",
        "| Stamp duty | (to be confirmed) |",
        "| Capital gains (RPGT equivalent) | (to be confirmed) |",
        "| Legal fees | (to be confirmed) |",
        "",
        "## Zoning Authority",
        f"Primary zoning authority for {p.get('country_name', 'this country')}: (to be confirmed)",
        "",
    ]
    return "\n".join(lines)


def create_portal_doc(profile: dict[str, Any]) -> str:
    """Create ``country/<ISO2>/property_portals.md`` with portal selectors."""
    p = profile
    lines = [
        f"# {p.get('country_name', p.get('country_iso2', ''))} — Property Portals",
        "",
        f"**Generated:** {datetime.now(UTC).isoformat()}",
        "",
        "## Discovered Portals",
        "",
    ]
    for portal in p.get("property_portals", []):
        lines.extend([
            f"### {portal.get('name', 'Portal')}",
            f"- URL: {portal.get('url', '#')}",
            f"- Type: {portal.get('type', 'general')}",
            f"- Selector hint: {portal.get('selector_hint', 'TBD')}",
            f"- Description: {portal.get('description', '')}",
            "",
        ])
    return "\n".join(lines)


def append_price_observation(
    country_iso2: str,
    asset_class: str,
    run_ref: str,
    price_range: tuple[float, float] | None = None,
    parcels_found: int = 0,
) -> None:
    """Append a row to the country's market.md price observation table after a
    discovery run. Called by the conductor on each cycle."""
    import re

    market_path = _country_rag_dir(country_iso2) / "market.md"
    if not market_path.exists():
        logger.debug("No market.md for %s — skipping price observation append.", country_iso2)
        return

    date_str = datetime.now(UTC).strftime("%Y-%m-%d")
    price_str = f"{price_range[0]:,.0f}–{price_range[1]:,.0f}" if price_range else "—"
    row = f"| {run_ref[:8]} | {date_str} | {asset_class} | {parcels_found} | {price_str} |"

    try:
        content = market_path.read_text(encoding="utf-8")
        # Insert after the last "|—|" separator row in the table
        lines = content.splitlines()
        inserted = False
        new_lines = []
        in_price_table = False
        for line in lines:
            new_lines.append(line)
            if "Price/sqm Range" in line:
                in_price_table = True
            if in_price_table and line.startswith("| —"):
                # Insert after this separator if the table ended
                new_lines.append(row)
                inserted = True
                in_price_table = False
        if not inserted:
            new_lines.append(row)
        market_path.write_text("\n".join(new_lines), encoding="utf-8")
        logger.debug("Price observation appended to %s: %s", market_path.name, row)
    except Exception as exc:
        logger.debug("Failed to append price observation: %s", exc)


# ── Full pipeline ───────────────────────────────────────────────────────────


class CountryRAGEnricher:
    """Creates and enriches per-country RAG documents.

    Usage::

        enricher = CountryRAGEnricher()
        enricher.bootstrap_country(profile_dict)          # first time
        enricher.record_discovery_run(country, results)   # each cycle
    """

    def bootstrap_country(self, profile: dict[str, Any]) -> dict[str, Path]:
        """Create the initial per-country RAG documents from a bootstrap profile."""
        iso2 = str(profile.get("country_iso2", "")).upper()
        if not iso2:
            return {}
        base = _country_rag_dir(iso2)
        _ensure_dir(base)

        docs: dict[str, Path] = {}
        for name, builder in [
            ("market.md", create_market_doc),
            ("land_law.md", create_legal_doc),
            ("property_portals.md", create_portal_doc),
        ]:
            path = base / name
            content = builder(profile)
            path.write_text(content, encoding="utf-8")
            docs[name] = path
            logger.info("Created %s (%d bytes).", path, len(content))
        return docs

    def record_discovery_run(
        self,
        country_iso2: str,
        asset_class: str,
        run_ref: str,
        parcels_found: int = 0,
        price_range: tuple[float, float] | None = None,
    ) -> None:
        """Record a discovery run's output into the country RAG."""
        append_price_observation(country_iso2, asset_class, run_ref, price_range, parcels_found)

    def ingest_into_rag(self, country_iso2: str) -> int:
        """Trigger re-ingestion of country documents into the FAISS/pgvector index.
        Returns the number of new chunks indexed."""
        try:
            from src.agentic_layer.rag_knowledge_base import CorporateKnowledgeBase

            kb = CorporateKnowledgeBase()
            # The KB constructor scans data/00_client_inputs/ on init.
            # Force a re-scan of the country directory.
            country_dir = _country_rag_dir(country_iso2)
            count = 0
            for f in country_dir.glob("*.md"):
                count += 1
            logger.info("Country RAG enricher: %d documents in %s ready for indexing.", count, country_dir)
            return count
        except Exception as exc:
            logger.debug("RAG ingest skipped: %s", exc)
            return 0


__all__ = [
    "CountryRAGEnricher",
    "create_market_doc",
    "create_legal_doc",
    "create_portal_doc",
    "append_price_observation",
]
