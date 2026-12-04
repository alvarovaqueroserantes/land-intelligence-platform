"""Shared geographic + name-matching helpers for every registry enricher.

Originally lived inside the first registry enricher (S1 lift). All the legacy
registry enrichers + the three new universal-ID enrichers (S2 Wikidata,
OpenCorporates, GLEIF) consume these helpers, so they live here as a
single source of truth.

The S3 multilingual stack will register a transliteration-aware
`canonicalize()` in `services/text_normalizer.py` that this module
delegates to when the country pack declares a non-Latin primary script.
For now the behavior is identical to the legacy `_name_tokens()`
(English/Malay stopword set, ASCII lowercase, split on hyphen/underscore).
"""
from __future__ import annotations

import math

# ── Geographic ─────────────────────────────────────────────────────────────


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Great-circle distance in km between two (lat, lon) pairs."""
    earth_radius_km = 6371.0088
    dlat = math.radians(lat2 - lat1)
    dlon = math.radians(lon2 - lon1)
    h = (
        math.sin(dlat / 2) ** 2
        + math.cos(math.radians(lat1))
        * math.cos(math.radians(lat2))
        * math.sin(dlon / 2) ** 2
    )
    return 2 * earth_radius_km * math.asin(math.sqrt(h))


# ── Name matching ──────────────────────────────────────────────────────────

# Legacy stopword set, kept for backwards-compat. The live default
# lives in `services/text_normalizer._DEFAULT_TOKEN_STOPWORDS`.
_DEFAULT_STOPWORDS = frozenset({
    "sdn", "bhd", "the", "and", "&",
})


def name_tokens(name: str | None, *, stopwords: frozenset[str] | None = None) -> set[str]:
    """Tokenize an operator name into a set of useful match tokens.

    S3 — delegates to `services/text_normalizer.name_tokens()` so the
    transliteration + stopword logic stays consistent across the
    pipeline. Drops legal-suffix stopwords ("Ltd", etc.) and
    short fragments (≤ 2 chars). Lowercase, split on hyphens and
    underscores. Defaults to the legacy 5-token stopword set so
    Jaccard scores stay byte-equal for MY runs.
    """
    from src.agentic_layer.services.text_normalizer import (
        name_tokens as _normalizer_name_tokens,
    )
    return _normalizer_name_tokens(name, stopwords=stopwords)


def jaccard(a: set[str], b: set[str]) -> float:
    """Jaccard token overlap, in [0, 1]."""
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


# ── Legacy aliases (backwards-compatibility for existing imports) ──────────
#
# The legacy registry enrichers import `_haversine_km`, `_name_tokens`,
# `_jaccard` from the original registry enricher. The S1 refactor lifts those
# into this module; the legacy names below preserve the existing public
# surface so no caller has to change in this sprint.

_haversine_km = haversine_km
_name_tokens = name_tokens
_jaccard = jaccard
