"""S1 — ISIC Rev. 4 ↔ internal-category resolver.

Reads `config/country_packs/_isic_taxonomy.yaml` and exposes:

  - `category_to_isic(internal_category) → ISIC code`
  - `isic_to_categories(isic_code) → tuple[internal_category, ...]`
  - `isic_metadata(isic_code) → dict[str, Any]`

The country-pack discovery agent (S4) uses this table to look up the
right ISIC sub-tree when bootstrapping a new country pack. ISIC is the
United Nations Statistics Division standard:
https://unstats.un.org/unsd/classifications/Econ/isic
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml

from src.config.logger import get_logger
from src.config.settings import config

logger = get_logger("IsicResolver")


@dataclass(frozen=True)
class IsicEntry:
    """One row in the ISIC taxonomy table."""
    internal_category: str
    primary_code: str
    label: str
    parent_section: str
    parent_section_label: str
    parent_division: str
    parent_division_label: str
    related_codes: tuple[str, ...]
    notes: str


def _taxonomy_path() -> Path:
    return config.Paths.CONFIG_DIR / "country_packs" / "_isic_taxonomy.yaml"


@lru_cache(maxsize=1)
def _load_taxonomy() -> dict[str, IsicEntry]:
    """Read `_isic_taxonomy.yaml` and parse into a category-keyed dict."""
    path = _taxonomy_path()
    if not path.exists():
        logger.warning(
            "ISIC taxonomy not present at %s — category↔ISIC lookups will return None.",
            path,
        )
        return {}
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    except Exception as exc:  # noqa: BLE001
        logger.warning("Could not parse ISIC taxonomy %s: %s", path, exc)
        return {}

    out: dict[str, IsicEntry] = {}
    for cat, block in (data.get("categories") or {}).items():
        if not isinstance(block, dict):
            continue
        try:
            out[str(cat)] = IsicEntry(
                internal_category=str(cat),
                primary_code=str(block.get("primary", "")),
                label=str(block.get("label", "")),
                parent_section=str(block.get("parent_section", "")),
                parent_section_label=str(block.get("parent_section_label", "")),
                parent_division=str(block.get("parent_division", "")),
                parent_division_label=str(block.get("parent_division_label", "")),
                related_codes=tuple(str(c) for c in (block.get("related_codes") or [])),
                notes=str(block.get("notes", "")),
            )
        except (TypeError, ValueError) as exc:
            logger.debug("Skipping malformed ISIC entry for %s: %s", cat, exc)
            continue
    return out


# ── Public API ─────────────────────────────────────────────────────────────


def category_to_isic(internal_category: str) -> str | None:
    """Return the primary ISIC code for an internal category, or None."""
    cat = (internal_category or "").strip().lower()
    if not cat:
        return None
    entry = _load_taxonomy().get(cat)
    return entry.primary_code if entry else None


def isic_to_categories(isic_code: str) -> tuple[str, ...]:
    """Reverse lookup: every internal category whose primary or related
    codes match this ISIC code. Empty tuple when nothing matches."""
    code = (isic_code or "").strip()
    if not code:
        return ()
    out: list[str] = []
    for cat, entry in _load_taxonomy().items():
        if entry.primary_code == code or code in entry.related_codes:
            out.append(cat)
    return tuple(out)


def isic_metadata(internal_category: str) -> IsicEntry | None:
    """Return the full ISIC entry for a category (or None if unknown)."""
    cat = (internal_category or "").strip().lower()
    return _load_taxonomy().get(cat)


def all_known_categories() -> tuple[str, ...]:
    """Every internal category declared in the taxonomy (sorted)."""
    return tuple(sorted(_load_taxonomy().keys()))


def reset_cache() -> None:
    """Test helper."""
    _load_taxonomy.cache_clear()
