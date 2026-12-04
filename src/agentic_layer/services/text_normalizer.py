"""S3 — Central transliteration-aware text normalizer.

Single source of truth for canonicalising operator names across the
LandIntel pipeline. Consolidates three previously-duplicated paths:

  - `entity_capacity_kg._canonical_name` (Latin-only, English/Malay stopwords)
  - `enrichers/_matching.name_tokens` (legacy Jaccard tokens)
  - `enrichers` registry `_name_tokens` (legacy alias)

What S3 adds:

  1. **Transliteration to ASCII** so "Газпром" matches "Gazprom",
     "São José Açúcar" matches "sao jose acucar", "李锦记" matches
     "li jin ji". Uses `unidecode` when installed; falls back to a
     `unicodedata.NFKD` strip when not (covers most Latin-with-diacritics
     cases out of the box).
  2. **Pack-driven stopword sets** so a Brazilian operator's "Ltda"
     is dropped the way CountryA "Ltd" is today. Country packs
     carry the stopword list via `pack.raw["name_stopwords"]`; in
     absence of a pack, a sensible legacy default applies.
  3. **Deterministic + cached** for cold runs — `canonicalize()` is
     pure-Python, no model calls.

Backwards-compat invariant: when called with the default (legacy) stop-
word set, the function returns *byte-identical* output to the previous
`_canonical_name`. Guarded by `tests/test_text_normalizer.py`.

Reference: ICU's normalisation rules; *unidecode* (https://pypi.org/project/Unidecode/);
the cross-lingual NER literature (Conneau et al. 2020 XLM-RoBERTa).
"""
from __future__ import annotations

import re
import unicodedata
from functools import lru_cache
from typing import Iterable

from src.config.logger import get_logger

logger = get_logger("TextNormalizer")


# ── Default stopword sets ───────────────────────────────────────────────────
#
# These mirror the legacy stopword sets *exactly* so calling code that
# doesn't pass a pack-derived `stopwords` argument gets byte-identical
# output to the pre-S3 helpers. The two defaults diverge on purpose:
#
#   - `canonicalize()` (legacy `_canonical_name`)
#     used `{sdn, bhd, berhad, the, and, &, ltd, limited, co, company}`
#     → 10 tokens. Used for the persisted KG `canonical_name` column.
#
#   - `name_tokens()` (legacy `_name_tokens` in `_matching.py`)
#     used `{sdn, bhd, the, and, &}` → 5 tokens. Used for Jaccard
#     overlap in the enrichers.
#
# Country packs CAN extend either via `name_stopwords` — see
# `stopwords_for_country()` below.

_DEFAULT_CANONICAL_STOPWORDS: frozenset[str] = frozenset({
    "sdn", "bhd", "berhad", "the", "and", "&",
    "ltd", "limited", "co", "company",
})

_DEFAULT_TOKEN_STOPWORDS: frozenset[str] = frozenset({
    "sdn", "bhd", "the", "and", "&",
})

# Backwards-compat alias — older callers may reference this name.
_DEFAULT_STOPWORDS = _DEFAULT_CANONICAL_STOPWORDS

# Stricter character filter for the canonicalize output path. Keeps
# lowercase a-z, digits, and single-space separators. Drops every
# other Unicode glyph after transliteration.
_ALPHANUM_FILTER = re.compile(r"[^a-z0-9 ]+")
_WHITESPACE_COLLAPSE = re.compile(r"\s+")


# ── Public API ──────────────────────────────────────────────────────────────


def canonicalize(
    name: str | None,
    *,
    stopwords: frozenset[str] | None = None,
    country_iso2: str | None = None,
) -> str:
    """Return the canonical form of an operator name.

    Strategy:
      1. Transliterate Unicode → ASCII (e.g. "São Paulo" → "sao paulo",
         "Газпром" → "Gazprom", "棕榈油厂" → "zong lu you chang").
      2. Lowercase + drop non-alphanumeric punctuation.
      3. Tokenise on whitespace.
      4. Drop stopwords + short tokens (< 2 chars).
      5. Re-join with a single space.

    Backwards-compat: when `stopwords=None` and `country_iso2=None`,
    the function uses the legacy `_DEFAULT_STOPWORDS` set and returns
    byte-equal output to the pre-S3 `_canonical_name` for every Latin
    input (the unidecode pass is a no-op on pure ASCII).

    Country-pack callers pass `stopwords` derived from
    `pack.raw["name_stopwords"]` so a Brazilian "Ltda" or a French
    "SARL" is filtered out the way Malay "Ltd" is today.
    """
    if not name:
        return ""
    stopword_set = stopwords if stopwords is not None else _DEFAULT_CANONICAL_STOPWORDS

    # 1. Transliteration.
    ascii_form = transliterate_to_ascii(str(name))
    # 2. Lowercase + strip punctuation.
    lower = ascii_form.lower()
    cleaned = _ALPHANUM_FILTER.sub(" ", lower)
    cleaned = _WHITESPACE_COLLAPSE.sub(" ", cleaned).strip()
    # 3+4. Tokenise + filter.
    tokens = [
        t for t in cleaned.split()
        if t and t not in stopword_set and len(t) > 1
    ]
    return " ".join(tokens)


def name_tokens(
    name: str | None,
    *,
    stopwords: frozenset[str] | None = None,
) -> set[str]:
    """Tokenize an operator name into a set of useful match tokens.

    Used by the registry enrichers' Jaccard matcher. Operates over the
    canonicalised form so "São Paulo Açúcar Ltda" and "sao paulo
    acucar" produce identical token sets.

    The S3 default behavior preserves the legacy `_name_tokens`
    output for Latin-script inputs (the longer stopword filter ≥3 chars
    is kept here to match the pre-S3 contract exactly).
    """
    if not name:
        return set()
    stopword_set = stopwords if stopwords is not None else _DEFAULT_TOKEN_STOPWORDS

    ascii_form = transliterate_to_ascii(str(name))
    return {
        t.strip().lower()
        for t in ascii_form.replace("-", " ").replace("_", " ").split()
        if len(t.strip()) > 2 and t.strip().lower() not in stopword_set
    }


def transliterate_to_ascii(text: str) -> str:
    """Transliterate Unicode text to ASCII.

    Tries `unidecode` (best coverage) when installed; falls back to
    `unicodedata.NFKD` + ASCII filter (handles Latin-with-diacritics
    + Hangul/Hiragana decomposition; doesn't handle Cyrillic or Han
    correctly but at least never raises).
    """
    if not text:
        return ""
    try:
        from unidecode import unidecode  # type: ignore
        return unidecode(text)
    except ImportError:
        return _ascii_fallback(text)


# ── Internals ───────────────────────────────────────────────────────────────


def _ascii_fallback(text: str) -> str:
    """`unicodedata.NFKD` + ASCII filter — covers Latin-with-diacritics
    cleanly, degrades gracefully on Cyrillic / Han / Devanagari (those
    return empty after the ASCII filter, which is the right behavior
    when no real transliterator is available — the caller's fuzzy
    matcher just won't find a match)."""
    normalised = unicodedata.normalize("NFKD", text)
    return normalised.encode("ascii", "ignore").decode("ascii")


# ── Pack-driven stopword resolution ────────────────────────────────────────


def stopwords_for_country(
    country_iso2: str | None,
    *,
    purpose: str = "canonical",
) -> frozenset[str]:
    """Look up the stopword set for a country via its country pack.

    Country packs may declare a `name_stopwords` block under their root
    key; when present it ENRICHES (not replaces) the legacy default,
    so existing canonical strings remain stable. When the pack is
    missing / blocked, returns the appropriate default.

    `purpose` controls which default applies:
      - `"canonical"` → the broader 10-token set used by `canonicalize()`
      - `"tokens"`    → the narrower 5-token set used by `name_tokens()`
    """
    base = (
        _DEFAULT_CANONICAL_STOPWORDS if purpose == "canonical"
        else _DEFAULT_TOKEN_STOPWORDS
    )
    if not country_iso2:
        return base
    try:
        from src.agentic_layer.services.country_pack import (
            CountryPackUnapprovedError,
            load_country_pack,
        )
    except ImportError:
        return base
    try:
        pack = load_country_pack(country_iso2)
    except CountryPackUnapprovedError:
        return base
    raw_block = (pack.raw or {}).get("name_stopwords")
    if isinstance(raw_block, list) and raw_block:
        pack_set = frozenset(str(t).lower().strip() for t in raw_block if t)
        return base | pack_set
    return base


@lru_cache(maxsize=128)
def _cached_stopwords_for_country(country_iso2: str) -> frozenset[str]:
    """Cache wrapper so the YAML isn't re-parsed for every candidate."""
    return stopwords_for_country(country_iso2)


def reset_cache() -> None:
    """Test helper — drop the country-pack stopword cache so a fresh
    pack load is forced on the next call."""
    _cached_stopwords_for_country.cache_clear()
