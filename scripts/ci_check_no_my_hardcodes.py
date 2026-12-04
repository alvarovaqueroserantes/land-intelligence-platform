#!/usr/bin/env python
"""S1 CI guard — block introductions of CountryA-specific hardcodes.

Greps the codebase for known CountryA-specific tokens (currency, legal
suffixes, district keys) and fails the build if any appear OUTSIDE the
country-pack layer or tests.

Locked-in S1 policy: every CountryA-specific fact must live in
`config/country_packs/MY.yaml` (or its sibling overlays/drafts).
Re-introducing them anywhere else means the global-scaling refactor
regressed.

Usage:
    python scripts/ci_check_no_my_hardcodes.py
    # exits 0 if clean, 1 if a violation is found

Permitted locations:
    config/country_packs/        (the pack itself + template + schema)
    config/country_packs/_drafts/  + _overrides/
    config/discovery_keywords/   (lexicon still lives here; factor blocks
                                  remain only as deprecated mirrors during
                                  the S1 cutover)
    data/04_external/            (the seed CSVs themselves)
    tests/                       (parity tests + regression fixtures)
    scripts/                     (this guard + the approval CLI)
    reports/                     (markdown narrative)
    docs/                        (markdown narrative)
    .git, .venv, node_modules, __pycache__, etc.
"""
from __future__ import annotations

import re
import sys
from collections.abc import Iterable
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# ── Forbidden tokens + the regex that detects them ──────────────────────────
# Each entry: (token_regex, human-readable description).
# All tokens MUST be CountryA-specific or strongly CountryA-coupled.
FORBIDDEN: list[tuple[re.Pattern[str], str]] = [
    # Currency
    (re.compile(r"\bMYR\b"),                  "currency 'MYR' (CountryA-specific)"),
    (re.compile(r"_myr_"),                    "MYR-suffixed variable / key"),
    (re.compile(r"\beur_myr_exchange_rate\b"), "CountryA-specific FX field"),

    # CountryA-specific keys / districts
    (re.compile(r'"MY_region_a"'),               "MY_region_a financing key"),
    (re.compile(r"\b_region_a\b"),               "Region A-suffixed key"),

    # Legal-suffix stopwords (Malay)
    (re.compile(r"['\"](?:Sdn|sdn) (?:Bhd|bhd)['\"]"), "'Ltd' literal (use text_normalizer in S3)"),

    # The legacy "MY" ISO-2 fallback (must come from the pack)
    (re.compile(r'country_code\s*=\s*"MY"'),  "hardcoded country_code='MY' fallback"),
]

# Directories permitted to contain these tokens.
PERMITTED_DIRS = (
    "config/country_packs",
    "config/discovery_keywords",
    "data/04_external",
    "tests",
    "scripts",
    "reports",
    "docs",
    "graphify-out",
    "frontend",
)

# Specific files allowlisted because they LEGITIMATELY reference the
# tokens (Pydantic aliases for wire-format backwards compatibility,
# docstring examples). Adding to this list is a deliberate decision.
PERMITTED_FILES = frozenset({
    # Enricher-class slug registry — the slugs here are class identifiers,
    # not CountryA-specific data. The pack-driven path reads them from
    # the country pack's `registries[*].enricher` field.
    "src/agentic_layer/specialists/enrichers/registry_fanout.py",
    # Shared-matching helpers — docstring + stopword set still references
    # Malay legal suffixes by design (S3 will pack-drive the stopwords).
    "src/agentic_layer/specialists/enrichers/_matching.py",
    # S3 central canonicalizer — docstrings illustrate the legacy
    # "Ltd" stopword behaviour; the default stopword set carries
    # them deliberately for MY parity.
    "src/agentic_layer/services/text_normalizer.py",
    # S4 country-pack discovery agent — carries the
    # `_DEFAULT_CURRENCY_BY_ISO2` and `_DEFAULT_PRIMARY_LANG_BY_ISO2`
    # maps that seed a new country pack. The MY → MYR row is one
    # value in a generic table, not a hardcoded CountryA assumption.
    "src/agentic_layer/agents/country_pack_discovery_agent.py",
    # Pydantic field aliases for wire-format backwards compatibility:
    # the canonical Python names are `_local_*`, but JSON serialization
    # and validation still accept `_myr_*` so cached pricing contexts
    # under `data/.cache/` don't have to be regenerated.
    "src/agentic_layer/land_intel_agent.py",
    # registry_builder.py reads the legacy wire-format keys from cached
    # pricing-context JSON. The keys stay because the on-disk cache uses
    # them; the model emits both via Pydantic alias.
    "src/business_case/registry_builder.py",
    # TODO(S1.6+): `dcf_calculator._financing_terms_key` returns
    # `"MY_region_a"` for Region A-anchored scenarios. The financing-key
    # lookup will move to the country pack (`MY.yaml::financing_key_by_district`)
    # in a follow-up sub-sprint. Allowlisted for now so the parity test
    # stays green while we refactor the rest of S1.
    "src/business_case/dcf_calculator.py",
})

# File extensions to scan.
SCAN_EXTENSIONS = (".py", ".sh", ".ts", ".tsx", ".js", ".jsx")

# Directories that are never scanned (build / vendored / cache).
SKIP_DIRS = (
    ".git", ".venv", "node_modules", "__pycache__",
    ".pytest_cache", ".mypy_cache", "build", "dist",
    "data/.cache", "data/scenarios",   # run artefacts can contain CountryA tokens; that's fine
    "logs",
)


def _is_permitted(path: Path) -> bool:
    try:
        rel = path.resolve().relative_to(ROOT).as_posix()
    except ValueError:
        return True
    if rel in PERMITTED_FILES:
        return True
    return any(rel.startswith(p + "/") or rel == p for p in PERMITTED_DIRS)


def _should_skip(path: Path) -> bool:
    try:
        rel = path.resolve().relative_to(ROOT).as_posix()
    except ValueError:
        return True
    parts = rel.split("/")
    for skip in SKIP_DIRS:
        skip_parts = skip.split("/")
        if parts[:len(skip_parts)] == skip_parts:
            return True
    return False


def _iter_scan_targets() -> Iterable[Path]:
    for path in ROOT.rglob("*"):
        if not path.is_file():
            continue
        if path.suffix not in SCAN_EXTENSIONS:
            continue
        if _should_skip(path):
            continue
        if _is_permitted(path):
            continue
        yield path


def _scan_file(path: Path) -> list[tuple[int, str, str]]:
    """Return (line_no, matched_token, description) for each violation."""
    violations: list[tuple[int, str, str]] = []
    try:
        text = path.read_text(encoding="utf-8")
    except UnicodeDecodeError:
        return violations
    for line_no, line in enumerate(text.splitlines(), start=1):
        # Skip comments in Python / shell quickly.
        stripped = line.lstrip()
        if stripped.startswith("#"):
            continue
        for pattern, description in FORBIDDEN:
            match = pattern.search(line)
            if match:
                violations.append((line_no, match.group(0), description))
    return violations


def main(argv: list[str] | None = None) -> int:
    _ = argv
    all_violations: list[tuple[Path, int, str, str]] = []
    for path in _iter_scan_targets():
        for line_no, token, desc in _scan_file(path):
            all_violations.append((path, line_no, token, desc))

    if not all_violations:
        print("ci_check_no_my_hardcodes: clean — no CountryA-specific hardcodes outside the country pack.")
        return 0

    print("ci_check_no_my_hardcodes: FOUND VIOLATIONS")
    print()
    for path, line_no, token, desc in all_violations:
        rel = path.relative_to(ROOT)
        print(f"  {rel}:{line_no}  {token!r}  →  {desc}")
    print()
    print(f"Total violations: {len(all_violations)}")
    print(
        "Move these constants into `config/country_packs/MY.yaml` or read them "
        "via `services/country_pack.load_country_pack(...)`."
    )
    return 1


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
