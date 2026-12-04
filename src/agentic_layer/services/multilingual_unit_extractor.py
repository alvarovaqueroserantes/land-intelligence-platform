"""S3.5 — Multilingual quantity extractor.

Reads `config/multilingual/unit_synonyms.yaml` and produces compiled
regex patterns for every (language, unit) pair. The H1 retrieval
evaluator (`services/retrieval_evaluator.py`) consults this module as
a fallback when the English regex misses — letting a non-English listing
extract a quantity just as cleanly as the English fast-path does today.

The English patterns stay in the retrieval evaluator as the primary
fast-path; this module covers the remaining 14+ languages already
declared in the unit-synonyms YAML.

TODO(land): deep — the unit grammar in `unit_synonyms.yaml` still ships the
legacy weight/throughput units. The scalar the extractor returns is
reinterpreted downstream as a land valuation / area signal (the field name
`gdv` is the kept cross-module slot; see `retrieval_evaluator.py`).
Migrating the YAML grammar to area/price units (m² / sqft / acre /
price-per-sqm) is a config + test change deferred until the multilingual
corpus is re-authored for the land domain. No legacy-domain term reaches operator
output — only the numeric scalar flows on.

Design constraints:
  - **Stateless + cached**: the compiled pattern table is built once
    on first call via `@lru_cache`.
  - **Language fan-out**: callers can scope to specific ISO-639-1
    codes (drives the country pack's `languages.primary/secondary`
    fields) or scan all languages.
  - **Time-unit normalisation**: every regex emits a `(value, unit)`
    tuple that maps to the same `_UNIT_TO_MULTIPLIER` table used by
    the English path — so downstream code doesn't care which language
    produced the hit.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml

from src.config.logger import get_logger
from src.config.settings import config

logger = get_logger("MultilingualUnitExtractor")


# Mirrors `_UNIT_TO_MULTIPLIER` in `services/retrieval_evaluator.py`.
# Local copy keeps the modules decoupled; callers may use either.
_UNIT_TO_MULTIPLIER_PER_MONTH: dict[str, float] = {
    "day":   30.0,
    "month": 1.0,
    "year":  1.0 / 12.0,
    "hour":  30.0 * 16.0,   # for proxy hourly throughput → t/month (16-hr ops)
}


@dataclass(frozen=True)
class MultilingualHit:
    """A single multilingual regex hit."""
    value: float                    # numeric value extracted
    time_unit: str                  # canonical: 'day' / 'month' / 'year' / 'hour'
    gdv: float              # value × multiplier
    iso_639_1: str
    raw_match: str
    span: tuple[int, int]


@dataclass(frozen=True)
class CompiledPattern:
    iso_639_1: str
    time_unit: str
    pattern: re.Pattern[str]
    multiplier: float


def _yaml_path() -> Path:
    return config.Paths.BASE_DIR / "config" / "multilingual" / "unit_synonyms.yaml"


@lru_cache(maxsize=1)
def _load_yaml() -> dict[str, Any]:
    path = _yaml_path()
    if not path.exists():
        logger.warning("Multilingual unit synonyms YAML not present at %s", path)
        return {}
    try:
        return yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    except Exception as exc:  # noqa: BLE001
        logger.warning("Could not parse %s: %s", path, exc)
        return {}


@lru_cache(maxsize=1)
def _build_compiled_patterns() -> tuple[CompiledPattern, ...]:
    """Compile every (language, time-unit) regex. Cached for the run."""
    data = _load_yaml()
    languages: dict[str, dict[str, Any]] = (data.get("languages") or {})
    patterns: list[CompiledPattern] = []
    for iso, block in languages.items():
        if not isinstance(block, dict):
            continue
        # English patterns live in the retrieval evaluator as the fast
        # path; we still compile them here so callers that pass `iso_codes=["en"]`
        # work (e.g. for tests). The main caller skips `en` in production.
        tonne_singular = str(block.get("tonne_singular", "")).strip()
        tonne_plural = str(block.get("tonne_plural", "")).strip()
        tonne_abbrev = str(block.get("tonne_abbrev", "")).strip()
        tonne_alts = sorted(
            {t for t in (tonne_singular, tonne_plural, tonne_abbrev) if t},
            key=lambda s: -len(s),  # match longest first
        )
        if not tonne_alts:
            continue
        for time_unit, multiplier in _UNIT_TO_MULTIPLIER_PER_MONTH.items():
            phrases = block.get(f"per_{time_unit}") or []
            if not isinstance(phrases, list) or not phrases:
                continue
            for phrase in phrases:
                regex = _compile_pattern(tonne_alts, str(phrase))
                if regex is not None:
                    patterns.append(CompiledPattern(
                        iso_639_1=iso,
                        time_unit=time_unit,
                        pattern=regex,
                        multiplier=float(multiplier),
                    ))
    return tuple(patterns)


def _compile_pattern(tonne_alts: list[str], time_phrase: str) -> re.Pattern[str] | None:
    """Compile a regex of the form:
       (value) (tonne_word) (time_phrase)
    """
    tonne_alt_pattern = "|".join(re.escape(a) for a in tonne_alts)
    time_phrase_escaped = re.escape(time_phrase).replace(r"\ ", r"\s+")
    try:
        return re.compile(
            r"(?P<value>\d{1,3}(?:[,\d]{0,9})?(?:\.\d+)?)"
            r"\s*"
            f"(?:{tonne_alt_pattern})"
            r"\s*"
            f"(?:{time_phrase_escaped})",
            re.IGNORECASE | re.UNICODE,
        )
    except re.error:
        return None


# ── Public API ─────────────────────────────────────────────────────────────


def scan(
    text: str,
    *,
    iso_codes: tuple[str, ...] | None = None,
    skip_english: bool = True,
) -> list[MultilingualHit]:
    """Scan `text` for quantity matches in any non-English language.

    Returns a list of `MultilingualHit` in match order (first hit
    wins for the caller, but all are surfaced for diagnostics).
    `iso_codes` scopes the scan; when None, every supported language
    is tried.
    """
    if not text:
        return []
    patterns = _build_compiled_patterns()
    if iso_codes is not None:
        iso_set = {c.lower() for c in iso_codes}
        patterns = tuple(p for p in patterns if p.iso_639_1.lower() in iso_set)
    if skip_english:
        patterns = tuple(p for p in patterns if p.iso_639_1.lower() != "en")

    hits: list[MultilingualHit] = []
    for cp in patterns:
        match = cp.pattern.search(text)
        if not match:
            continue
        raw_value = match.group("value").replace(",", "")
        try:
            value = float(raw_value)
        except ValueError:
            continue
        gdv = value * cp.multiplier
        if gdv <= 0 or gdv > 1_000_000:
            continue
        hits.append(MultilingualHit(
            value=value,
            time_unit=cp.time_unit,
            gdv=gdv,
            iso_639_1=cp.iso_639_1,
            raw_match=match.group(0),
            span=(match.start(), match.end()),
        ))
    return hits


def supported_iso_codes() -> tuple[str, ...]:
    """The list of language codes declared in the YAML (sorted)."""
    return tuple(sorted((_load_yaml().get("languages") or {}).keys()))


def reset_cache() -> None:
    """Test helper — re-load the YAML on next call."""
    _load_yaml.cache_clear()
    _build_compiled_patterns.cache_clear()
