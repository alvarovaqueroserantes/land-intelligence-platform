"""S1 — Country Pack loader + typed accessors.

The country pack abstraction lets the LandIntel pipeline operate against
any anchor in any country by reading country-specific facts (registries,
languages, regulators, ISIC codes, land-valuation factors, currency,
border pairs) from `config/country_packs/<ISO2>.yaml` instead of hardcoded
constants scattered across the codebase.

Locked-in policy (2026-05-26 PO decision): unknown countries (no
`<ISO2>.yaml` AND no `_overrides/<ISO2>.yaml`) BLOCK the pipeline with
`CountryPackUnapprovedError`. The S4 bootstrap agent drafts a candidate
pack to `_drafts/<ISO2>.yaml` for human approval via
`scripts/approve_country_pack.py`.

Backwards-compat invariant: loading `MY.yaml` reproduces the legacy
LandIntel behavior byte-for-byte (guarded by
`tests/test_country_pack_parity_my.py`).
"""
from __future__ import annotations

import json
import os
import threading
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml

from src.agentic_layer.services.country_district_context import (
    normalize_country_iso2,
)
from src.config.logger import get_logger
from src.config.settings import config

logger = get_logger("CountryPack")


# ── Custom errors ───────────────────────────────────────────────────────────


class CountryPackUnapprovedError(Exception):
    """Raised when the requested country has neither an approved pack
    nor an approved overlay. Wired into the orchestrator at S4.

    The CLI message is actionable: it tells the operator exactly which
    script to run to approve the draft pack.
    """

    def __init__(self, country_iso2: str, *, has_draft: bool = False) -> None:
        if has_draft:
            msg = (
                f"No approved country pack for '{country_iso2}'. "
                f"A draft exists at `config/country_packs/_drafts/{country_iso2}.yaml`. "
                f"Run `python scripts/approve_country_pack.py {country_iso2}` to review and approve it."
            )
        else:
            msg = (
                f"No approved country pack for '{country_iso2}'. "
                f"Run the S4 bootstrap discovery agent to draft one, then approve via "
                f"`python scripts/approve_country_pack.py {country_iso2}`."
            )
        super().__init__(msg)
        self.country_iso2 = country_iso2
        self.has_draft = has_draft


class CountryPackSchemaError(Exception):
    """Raised when a country pack file fails JSON-Schema validation."""


# ── Typed accessors ────────────────────────────────────────────────────────


@dataclass(frozen=True)
class Currency:
    iso: str
    eur_local_exchange_rate: float


@dataclass(frozen=True)
class BorderPair:
    with_country: str
    border_latitude: float


@dataclass(frozen=True)
class LanguageHint:
    code: str
    name: str
    weight: float = 1.0


@dataclass(frozen=True)
class LanguagePack:
    primary: LanguageHint
    secondary: tuple[LanguageHint, ...]

    def all_codes(self) -> tuple[str, ...]:
        return (self.primary.code, *(s.code for s in self.secondary))


@dataclass(frozen=True)
class MatchThresholds:
    haversine_threshold_km: float
    name_jaccard_threshold: float


@dataclass(frozen=True)
class RegistrySpec:
    """One registry declared in the pack — used by enrichers to know
    which CSV to read and how to match candidates."""
    id: str
    name: str
    enricher: str
    csv: str
    categories: tuple[str, ...] | None     # None ⇒ multi-category (carries `category` column)
    match: MatchThresholds
    conversion: dict[str, Any] = field(default_factory=dict)

    def csv_path(self, base_dir: Path | None = None) -> Path:
        root = base_dir or config.Paths.BASE_DIR
        return root / self.csv

    def covers_category(self, category: str) -> bool:
        if self.categories is None:
            return True
        return category in self.categories


@dataclass(frozen=True)
class CategoryFactors:
    """Per-asset-class land-valuation block. The country pack is the
    single source of truth for each land asset class's valuation factors
    and price bounds."""
    isic: str | None
    valuation_factors: dict[str, Any]
    default_operator_proxy: dict[str, Any]
    price_bounds: dict[str, Any]
    sentinel2_size_bands: tuple[dict[str, Any], ...] = ()
    density_coefficients: dict[str, float] = field(default_factory=dict)
    raw: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class CountryPack:
    """The loaded country pack — single source of truth for one country."""
    country_iso2: str
    country_name: str
    currency: Currency
    border_pairs: tuple[BorderPair, ...]
    languages: LanguagePack
    registries: tuple[RegistrySpec, ...]
    categories: dict[str, CategoryFactors]
    schema_version: str
    source_path: Path
    is_overlay: bool = False                # True if loaded from `_overrides/`
    raw: dict[str, Any] = field(default_factory=dict)

    # ── Convenience accessors ─────────────────────────────────────────────

    def factors_for(self, category: str) -> CategoryFactors | None:
        return self.categories.get(category)

    def registries_for(self, category: str) -> tuple[RegistrySpec, ...]:
        return tuple(r for r in self.registries if r.covers_category(category))

    def registry_by_id(self, registry_id: str) -> RegistrySpec | None:
        for r in self.registries:
            if r.id == registry_id:
                return r
        return None

    def border_with(self, other_country_iso2: str) -> BorderPair | None:
        for bp in self.border_pairs:
            if bp.with_country == other_country_iso2.upper():
                return bp
        return None


# ── Loader internals ───────────────────────────────────────────────────────


def _packs_dir() -> Path:
    return config.Paths.CONFIG_DIR / "country_packs"


def _schema_path() -> Path:
    return _packs_dir() / "schema.json"


@lru_cache(maxsize=1)
def _load_schema() -> dict[str, Any] | None:
    """Returns the JSON-Schema dict if available + jsonschema is installed."""
    path = _schema_path()
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:  # noqa: BLE001
        logger.warning("Could not parse country_packs/schema.json: %s", exc)
        return None


def _validate_against_schema(data: dict[str, Any], *, source_path: Path) -> None:
    """Best-effort JSON-Schema validation. Raises CountryPackSchemaError
    on failure; silently passes when jsonschema isn't installed (the
    loader fails open in that case — Sprint 1 acceptance criterion is
    byte-equality of the parsed dicts, not schema enforcement)."""
    try:
        from jsonschema import Draft202012Validator
    except ImportError:
        logger.debug(
            "jsonschema not installed — skipping schema validation for %s",
            source_path,
        )
        return

    schema = _load_schema()
    if schema is None:
        return

    validator = Draft202012Validator(schema)
    errors = sorted(validator.iter_errors(data), key=lambda e: e.path)
    if errors:
        first = errors[0]
        raise CountryPackSchemaError(
            f"Country pack {source_path.name} failed schema validation: "
            f"{first.message} at /{('/'.join(str(p) for p in first.path)) or '<root>'}"
        )


def _parse_match(block: dict[str, Any]) -> MatchThresholds:
    return MatchThresholds(
        haversine_threshold_km=float(block["haversine_threshold_km"]),
        name_jaccard_threshold=float(block["name_jaccard_threshold"]),
    )


def _parse_registry(block: dict[str, Any]) -> RegistrySpec:
    cats = block.get("categories")
    return RegistrySpec(
        id=str(block["id"]),
        name=str(block["name"]),
        enricher=str(block["enricher"]),
        csv=str(block["csv"]),
        categories=tuple(cats) if isinstance(cats, list) else None,
        match=_parse_match(block["match"]),
        conversion=dict(block.get("conversion", {}) or {}),
    )


def _parse_category(block: dict[str, Any]) -> CategoryFactors:
    bands_raw = block.get("sentinel2_size_bands") or []
    return CategoryFactors(
        isic=str(block.get("isic")) if block.get("isic") is not None else None,
        valuation_factors=dict(block.get("valuation_factors", {}) or {}),
        default_operator_proxy=dict(block.get("default_operator_proxy", {}) or {}),
        price_bounds=dict(block.get("price_bounds", {}) or {}),
        sentinel2_size_bands=tuple(dict(b) for b in bands_raw),
        density_coefficients=dict(block.get("density_coefficients", {}) or {}),
        raw=dict(block),
    )


def _parse_languages(block: dict[str, Any]) -> LanguagePack:
    primary_block = block["primary"]
    secondary_block = block.get("secondary", []) or []
    return LanguagePack(
        primary=LanguageHint(
            code=str(primary_block["code"]),
            name=str(primary_block["name"]),
            weight=1.0,
        ),
        secondary=tuple(
            LanguageHint(
                code=str(s["code"]),
                name=str(s["name"]),
                weight=float(s.get("weight", 1.0)),
            )
            for s in secondary_block
        ),
    )


def _parse_pack(data: dict[str, Any], *, source_path: Path, is_overlay: bool) -> CountryPack:
    return CountryPack(
        country_iso2=str(data["country_iso2"]).upper(),
        country_name=str(data["country_name"]),
        currency=Currency(
            iso=str(data["currency"]["iso"]).upper(),
            eur_local_exchange_rate=float(data["currency"]["eur_local_exchange_rate"]),
        ),
        border_pairs=tuple(
            BorderPair(
                with_country=str(bp["with_country"]).upper(),
                border_latitude=float(bp["border_latitude"]),
            )
            for bp in (data.get("border_pairs") or [])
        ),
        languages=_parse_languages(data["languages"]),
        registries=tuple(_parse_registry(r) for r in (data.get("registries") or [])),
        categories={
            cat_key: _parse_category(cat_block)
            for cat_key, cat_block in (data.get("categories") or {}).items()
        },
        schema_version=str(data.get("schema_version", "1.0.0")),
        source_path=source_path,
        is_overlay=is_overlay,
        raw=data,
    )


# ── Public API ─────────────────────────────────────────────────────────────


def pack_path(country_iso2: str, *, in_drafts: bool = False, in_overrides: bool = False) -> Path:
    """Where does the pack for this country live?"""
    iso = normalize_country_iso2(country_iso2) or country_iso2.upper()
    base = _packs_dir()
    if in_drafts:
        return base / "_drafts" / f"{iso}.yaml"
    if in_overrides:
        return base / "_overrides" / f"{iso}.yaml"
    return base / f"{iso}.yaml"


def has_approved_pack(country_iso2: str) -> bool:
    """True if either `<ISO2>.yaml` or `_overrides/<ISO2>.yaml` exists."""
    return pack_path(country_iso2).exists() or pack_path(country_iso2, in_overrides=True).exists()


@lru_cache(maxsize=64)
def _load_pack_cached(source_path_str: str, is_overlay: bool) -> CountryPack:
    """Single-file load + parse. Cached by absolute path."""
    source_path = Path(source_path_str)
    raw = yaml.safe_load(source_path.read_text(encoding="utf-8")) or {}
    if not isinstance(raw, dict):
        raise CountryPackSchemaError(
            f"Country pack {source_path.name} did not parse to a dict"
        )
    _validate_against_schema(raw, source_path=source_path)
    return _parse_pack(raw, source_path=source_path, is_overlay=is_overlay)


def _country_bootstrap_enabled() -> bool:
    """`REOS_COUNTRY_BOOTSTRAP_ENABLED` (feature-flags default ``1``): an un-packed
    country auto-generates a PROVISIONAL pack instead of blocking / silently
    degrading to USD SE-Asia priors. Set ``0`` to restore the hard block."""
    raw = os.getenv("REOS_COUNTRY_BOOTSTRAP_ENABLED")
    if raw is None or raw.strip() == "":
        return True
    return raw.strip().lower() in {"1", "true", "yes", "on", "enabled"}


# Thread-local set of ISO codes whose provisional pack is *currently* being
# bootstrapped on this thread. Building a provisional pack computes offline land
# economics via the country-prior ladder, whose rung-1 (`_country_pack_economics`)
# reads back through `load_country_pack(iso)` → `_provisional_pack(iso)`. For an
# un-packed country that is unbounded MUTUAL RECURSION; the guard below detects
# the re-entry and returns None so the ladder falls through to region/global
# priors instead of recursing until the stack limit. Thread-local so concurrent
# desks (M3 fan-out) never interfere.
_BOOTSTRAPPING = threading.local()


def _provisional_pack(iso: str) -> CountryPack | None:
    """Re-entrancy-guarded wrapper around the cached provisional-pack builder.

    A re-entrant call (bootstrap → ladder → load_country_pack → here, same iso)
    returns None *without* caching, so the outer bootstrap still caches the real
    pack. Non-re-entrant calls delegate to the lru_cached core."""
    active = getattr(_BOOTSTRAPPING, "active", None)
    if active and iso in active:
        return None  # mutual-recursion break — not cached
    return _provisional_pack_cached(iso)


@lru_cache(maxsize=64)
def _provisional_pack_cached(iso: str) -> CountryPack | None:
    """An in-memory PROVISIONAL pack for a real, un-packed country.

    Offline + deterministic (no network, no keys): land economics from the
    country-prior ladder, currency + language from the free ISO maps. Gated to
    countries we hold baseline priors for — a bogus/unknown code returns ``None``
    so the caller still blocks (no fabricated packs). Approved packs + overrides
    are resolved *before* this, so they always win. The pack is flagged
    ``raw['provisional'] = True`` for cockpit / operator visibility."""
    active = getattr(_BOOTSTRAPPING, "active", None)
    if active is None:
        active = set()
        _BOOTSTRAPPING.active = active
    active.add(iso)
    try:
        return _build_provisional_pack(iso)
    finally:
        active.discard(iso)


def _build_provisional_pack(iso: str) -> CountryPack | None:
    try:
        from src.agentic_layer.agents.country_pack_discovery_agent import (
            _DEFAULT_CURRENCY_BY_ISO2,
        )

        if iso not in _DEFAULT_CURRENCY_BY_ISO2:
            return None  # not a country we have priors for → don't fabricate

        from src.agentic_layer.agents.land_country_pack_bootstrap import (
            LandCountryPackBootstrap,
        )

        result = LandCountryPackBootstrap().bootstrap(country_iso2=iso, write_draft=False)
        if not result.success or not result.pack:
            return None
        # Strip bootstrap metadata (`_provenance`, …) the schema doesn't allow.
        raw = {k: v for k, v in result.pack.items() if not str(k).startswith("_")}
        synthetic = _packs_dir() / f"{iso}.provisional.yaml"
        _validate_against_schema(raw, source_path=synthetic)
        pack = _parse_pack(raw, source_path=synthetic, is_overlay=False)
        pack.raw["provisional"] = True
        logger.info(
            "Country pack for %s auto-bootstrapped (PROVISIONAL — offline priors, "
            "currency=%s; operator review recommended).",
            iso, raw.get("currency", {}).get("iso", "?"),
        )
        return pack
    except Exception as exc:  # noqa: BLE001 — never break discovery on bootstrap failure
        logger.warning("Provisional country-pack bootstrap for %s failed: %s", iso, exc)
        return None


def load_country_pack(country_iso2: str, *, allow_bootstrap: bool = True) -> CountryPack:
    """Load the country pack for `country_iso2`.

    Resolution order:
      1. `config/country_packs/_overrides/<ISO2>.yaml` (operator override)
      2. `config/country_packs/<ISO2>.yaml` (approved pack)
      3. **auto-bootstrapped PROVISIONAL pack** for a real, un-packed country
         (offline priors; `REOS_COUNTRY_BOOTSTRAP_ENABLED`, default on) — so
         discovery works consistently for ANY offered country
      4. → BLOCK with `CountryPackUnapprovedError` (bogus/unknown code, or
         bootstrap disabled)

    ``allow_bootstrap=False`` restricts resolution to the *approved/override*
    pack (steps 1-2) and never triggers the provisional bootstrap. Callers that
    are themselves *inside* the provisional-bootstrap economics ladder must use
    this to avoid the mutual recursion (rung-1 reading back through bootstrap).

    The bootstrap agent may also have left a draft at `_drafts/<ISO2>.yaml`; when
    the block fires, the error message points at it so the operator can approve.
    """
    iso = (normalize_country_iso2(country_iso2) or country_iso2 or "").upper()
    if not iso:
        raise CountryPackUnapprovedError("?", has_draft=False)

    overlay_path = pack_path(iso, in_overrides=True)
    if overlay_path.exists():
        return _load_pack_cached(str(overlay_path.resolve()), is_overlay=True)

    approved_path = pack_path(iso)
    if approved_path.exists():
        return _load_pack_cached(str(approved_path.resolve()), is_overlay=False)

    if allow_bootstrap and _country_bootstrap_enabled():
        provisional = _provisional_pack(iso)
        if provisional is not None:
            return provisional

    has_draft = pack_path(iso, in_drafts=True).exists()
    raise CountryPackUnapprovedError(iso, has_draft=has_draft)


def reset_cache() -> None:
    """Test helper: clear all LRU caches so the next call re-reads disk."""
    _load_pack_cached.cache_clear()
    _load_schema.cache_clear()
    _provisional_pack_cached.cache_clear()


def list_approved_packs() -> tuple[str, ...]:
    """Return ISO-2 codes of every approved pack on disk (sorted)."""
    base = _packs_dir()
    if not base.exists():
        return ()
    iso_codes: set[str] = set()
    for path in base.glob("*.yaml"):
        if path.stem.startswith("_"):
            continue
        if len(path.stem) == 2 and path.stem.isupper():
            iso_codes.add(path.stem)
    return tuple(sorted(iso_codes))


def list_draft_packs() -> tuple[str, ...]:
    """Return ISO-2 codes of every draft pack awaiting approval."""
    drafts_dir = _packs_dir() / "_drafts"
    if not drafts_dir.exists():
        return ()
    iso_codes: set[str] = set()
    for path in drafts_dir.glob("*.yaml"):
        if path.stem.startswith("_"):
            continue
        if len(path.stem) == 2 and path.stem.isupper():
            iso_codes.add(path.stem)
    return tuple(sorted(iso_codes))
