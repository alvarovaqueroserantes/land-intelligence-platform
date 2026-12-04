"""Keyword-corpus loader for the discovery layer.

Loads per-category × per-language synonym packs from
``config/discovery_keywords/*.yaml``. Used by:

* :mod:`src.agentic_layer.land_heuristics` — to populate
  ``_default_targets()`` (the GeneratedDiscoveryTarget contract).
* :mod:`src.agentic_layer.services.polyglot_sourcing` — to expand each
  query to its translated variants.
* :mod:`src.agentic_layer.land_intel_agent` — to drive the
  ``_CATEGORY_TO_COLLECTION`` mapping.

The module is memoised: at import time the directory is scanned once
and parsed into an immutable in-process bundle.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml

from src.config.logger import get_logger
from src.config.settings import config

logger = get_logger("KeywordCorpus")


@dataclass(frozen=True)
class CategoryCorpus:
    """Parsed view of one discovery-keywords YAML file."""

    category: str
    optimizer_category: str
    target_id: str
    asset_role: str
    collection_alias: str
    priority_weight: float
    osm_tags: tuple[str, ...]
    nace_codes: tuple[str, ...]
    languages: dict[str, dict[str, list[str]]]
    country_overrides: dict[str, dict[str, Any]] = field(default_factory=dict)
    density_coefficients: dict[str, float] = field(default_factory=dict)
    collection_cost_profile: str | None = None
    demand_kwh_per_year_estimates: dict[str, float] = field(default_factory=dict)
    raw: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class CorpusBundle:
    """All loaded categories indexed by optimizer_category."""

    categories: dict[str, CategoryCorpus]

    @property
    def category_ids(self) -> tuple[str, ...]:
        return tuple(self.categories.keys())

    def get(self, optimizer_category: str) -> CategoryCorpus | None:
        return self.categories.get(optimizer_category)


# ── Loaders ─────────────────────────────────────────────────────────────────

def corpus_dir() -> Path:
    return config.Paths.CONFIG_DIR / "discovery_keywords"


def generated_dir() -> Path:
    """Where A3 dynamically-created expert packs live (kept separate from the
    canonical, hand-authored packs so they stay reviewable)."""
    return corpus_dir() / "_generated"


def _parse_category_file(path: Path) -> CategoryCorpus | None:
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    except Exception as exc:
        logger.warning("Could not parse keyword corpus file %s: %s", path, exc)
        return None
    try:
        return CategoryCorpus(
            category=str(data["category"]),
            optimizer_category=str(data.get("optimizer_category", data["category"])),
            target_id=str(data.get("target_id", f"{data['category']}_target")),
            asset_role=str(data.get("asset_role", "greenfield")),
            collection_alias=str(data.get("collection_alias", f"{data['category']}_sources")),
            priority_weight=float(data.get("priority_weight", 0.5)),
            osm_tags=tuple(data.get("osm_tags", []) or []),
            nace_codes=tuple(data.get("nace_codes", []) or []),
            languages=dict(data.get("languages", {}) or {}),
            country_overrides=dict(data.get("country_overrides", {}) or {}),
            density_coefficients=dict(data.get("density_coefficients", {}) or {}),
            collection_cost_profile=data.get("collection_cost_profile"),
            demand_kwh_per_year_estimates=dict(data.get("demand_kwh_per_year_estimates", {}) or {}),
            raw=data,
        )
    except KeyError as exc:
        logger.warning("Keyword corpus file %s is missing required field: %s", path, exc)
        return None


@lru_cache(maxsize=1)
def load_corpus() -> CorpusBundle:
    """Scan ``config/discovery_keywords/`` and return all parsed CategoryCorpus
    objects keyed by ``optimizer_category``."""
    directory = corpus_dir()
    parsed: dict[str, CategoryCorpus] = {}
    if directory.exists() and directory.is_dir():
        for path in sorted(directory.glob("*.yaml")):
            cat = _parse_category_file(path)
            if cat is None:
                continue
            parsed[cat.optimizer_category] = cat
    # A3 — dynamically-generated expert packs (only add categories the canonical
    # corpus doesn't already define; canonical always wins).
    gen_dir = generated_dir()
    if gen_dir.exists() and gen_dir.is_dir():
        for path in sorted(gen_dir.glob("*.yaml")):
            cat = _parse_category_file(path)
            if cat is None or cat.optimizer_category in parsed:
                continue
            parsed[cat.optimizer_category] = cat
    if not parsed:
        logger.warning(
            "No keyword-corpus YAML files found in %s — discovery layer will "
            "rely on legacy hardcoded targets.",
            directory,
        )
    return CorpusBundle(categories=parsed)


# ── Public helpers ──────────────────────────────────────────────────────────

def get_queries(
    optimizer_category: str,
    lang: str = "en",
    country: str | None = None,
    *,
    include_exclusions: bool = False,
) -> list[str]:
    """Return the synonym list for ``optimizer_category`` in ``lang``,
    de-duplicated and stripped. Returns empty list if the category isn't
    in the corpus."""
    bundle = load_corpus()
    cat = bundle.get(optimizer_category)
    if cat is None:
        return []
    lang_block = cat.languages.get(lang, {}) or {}
    synonyms = list(lang_block.get("synonyms", []) or [])
    if include_exclusions:
        synonyms = synonyms + list(lang_block.get("exclusions", []) or [])
    # de-duplicate while preserving order
    seen: set[str] = set()
    deduped: list[str] = []
    for s in synonyms:
        s_clean = str(s).strip()
        if s_clean and s_clean not in seen:
            deduped.append(s_clean)
            seen.add(s_clean)
    return deduped


def get_category_collection_alias(optimizer_category: str) -> str:
    """Return the collection alias for an optimizer_category
    (``industrial_land`` → ``industrial_land_sources``, etc.). Falls back
    to ``<cat>_sources`` if not in the corpus."""
    bundle = load_corpus()
    cat = bundle.get(optimizer_category)
    if cat is None:
        return f"{optimizer_category}_sources"
    return cat.collection_alias


def get_target_id(optimizer_category: str) -> str:
    bundle = load_corpus()
    cat = bundle.get(optimizer_category)
    if cat is None:
        return f"{optimizer_category}_target"
    return cat.target_id


def get_asset_role(optimizer_category: str) -> str:
    bundle = load_corpus()
    cat = bundle.get(optimizer_category)
    if cat is None:
        return "greenfield"
    return cat.asset_role


def get_priority_weight(optimizer_category: str, country: str | None = None) -> float:
    """Country-overridable priority weight."""
    bundle = load_corpus()
    cat = bundle.get(optimizer_category)
    if cat is None:
        return 0.5
    if country:
        country_block = cat.country_overrides.get(country.upper(), {})
        if "priority_weight" in country_block:
            return float(country_block["priority_weight"])
    return cat.priority_weight


def reset_cache() -> None:
    """Test helper: clear memoised state so callers can re-parse modified files."""
    load_corpus.cache_clear()
