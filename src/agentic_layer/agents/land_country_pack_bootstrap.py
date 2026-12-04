"""Spec 2, Tier-2 item (a) — auto-generated land country experts.

A bounded, **offline-safe** bootstrap that, for a NEW country, drafts a
land-shaped country pack (``config/country_packs/_drafts/<ISO2>.yaml``) for
operator approval. It is the country-scope analog of the A3 ``ExpertFactory``
(asset-class scope): both invent a draft expert from the priors the platform
already has, then hold it for human review.

Two tiers (mirroring A3 + A2):
  • **offline / template** (default, no keys): seed the draft from the
    country-prior ladder's region/SE-Asia/global land economics + the
    canonical zoning_far_table FAR + a free ISO-currency / primary-language
    map. Always produces a best-effort, fully-formed land draft.
  • **LLM-assisted** (opt-in, ``llm_complete`` injected / a key present):
    refine the land economics + a short rationale for the country. Falls back
    to the offline draft on any error — true graceful degradation.

The draft is land-shaped (``land_economics`` + per-asset-class
``valuation_factors`` / ``price_bounds`` + a ``government_portals`` block) —
no legacy-domain placeholders. The operator approves via
``scripts/approve_country_pack.py`` (existing CLI) once the numbers are checked.

This is a NEW module rather than a rewrite of the legacy S4
``CountryPackDiscoveryAgent`` (which still drafts the prior-domain shape) so
the change stays surgical and the legacy agent's tests stay green.
"""
from __future__ import annotations

import json
import os
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import yaml

from src.agentic_layer.agents.country_pack_discovery_agent import (
    _DEFAULT_CURRENCY_BY_ISO2,
    _DEFAULT_PRIMARY_LANG_BY_ISO2,
)
from src.agentic_layer.services.country_pack import pack_path
from src.business_case.country_prior_resolver import resolve_land_factors
from src.business_case.land_valuation import load_zoning_far_table, resolve_zoning_key
from src.config.logger import get_logger

logger = get_logger("LandCountryPackBootstrap")

LLMComplete = Callable[[str], str]

# The six canonical land asset classes (asset_class → zoning key). Kept local
# so the bootstrap doesn't depend on the specialist import graph.
_ASSET_CLASSES: tuple[tuple[str, str], ...] = (
    ("industrial_land", "industrial"),
    ("residential_land", "residential"),
    ("commercial_land", "commercial"),
    ("agricultural_land", "agricultural"),
    ("mixed_development_land", "mixed_use"),
    ("transit_oriented_land", "transit_oriented"),
)

_ZONINGS: tuple[str, ...] = tuple(zoning for _, zoning in _ASSET_CLASSES)


def bootstrap_agent_enabled() -> bool:
    """Tier-2 is opt-in for live LLM refinement. The offline draft always runs
    (it is keyless); this flag gates the LLM-assisted refinement tier."""
    v = os.getenv("REOS_LAND_COUNTRY_BOOTSTRAP_LLM", "false").strip().lower()
    return v in {"1", "true", "yes", "on"}


@dataclass(frozen=True)
class LandBootstrapResult:
    """Outcome of a bootstrap run."""

    country_iso2: str
    draft_path: Path | None
    pack: dict[str, Any] = field(default_factory=dict)
    source: str = "offline"            # "offline" | "llm"
    success: bool = False
    warnings: tuple[str, ...] = field(default_factory=tuple)


class LandCountryPackBootstrap:
    """Drafts a land country pack for a new country from priors + (opt) LLM."""

    _LLM_PROMPT = (
        "You are a real-estate land-development analyst. For country {country} "
        "(ISO2 {iso2}), give realistic sale price per m2 of BUILT floor area and "
        "construction cost per m2 in {currency}, for each zoning: "
        "industrial, residential, commercial, agricultural, mixed_use, "
        "transit_oriented. Return ONLY a JSON object: "
        '{{"sale_price_per_sqm_by_zoning": {{...}}, "construction_cost_per_sqm": {{...}}, '
        '"rpgt_rate_pct": <num>, "stamp_duty_pct": <num>, '
        '"rezoning_timeline_months": <num>, "rationale": "<=40 words"}}'
    )

    def __init__(
        self,
        *,
        use_llm: bool = False,
        llm_complete: LLMComplete | None = None,
    ) -> None:
        self._use_llm = bool(use_llm)
        self._llm_complete = llm_complete

    # ── public API ────────────────────────────────────────────────────────────

    def bootstrap(
        self,
        *,
        country_iso2: str,
        country_name: str | None = None,
        write_draft: bool = True,
    ) -> LandBootstrapResult:
        iso2 = (country_iso2 or "").upper().strip()
        if len(iso2) != 2 or not iso2.isalpha():
            return LandBootstrapResult(
                country_iso2=iso2, draft_path=None, success=False,
                warnings=("invalid_country_iso2",),
            )

        warnings: list[str] = []
        # 1. offline land economics from the country-prior ladder (always works).
        offline_econ, ladder_tiers = self._offline_economics(iso2)
        source = "offline"
        rationale = (
            f"Offline best-effort draft for {iso2}: land economics seeded from the "
            f"country-prior ladder ({', '.join(sorted(set(ladder_tiers)))}); FAR from "
            f"zoning_far_table; currency/language from the free ISO maps. "
            f"OPERATOR REVIEW REQUIRED before approval."
        )

        # 2. optional LLM refinement (graceful: any failure keeps the offline draft).
        econ = offline_econ
        if self._use_llm:
            refined, llm_rationale = self._llm_economics(iso2, country_name, econ)
            if refined is not None:
                econ = refined
                source = "llm"
                rationale = llm_rationale or rationale
            else:
                warnings.append("llm_refinement_unavailable_used_offline")

        pack = self._synthesise_pack(
            iso2, country_name=country_name, econ=econ, rationale=rationale, source=source,
        )

        draft_path: Path | None = None
        if write_draft:
            draft_path = self._write_draft(iso2, pack)

        return LandBootstrapResult(
            country_iso2=iso2,
            draft_path=draft_path,
            pack=pack,
            source=source,
            success=True,
            warnings=tuple(warnings),
        )

    # ── offline economics (the always-on land prior) ───────────────────────────

    @staticmethod
    def _offline_economics(iso2: str) -> tuple[dict[str, Any], list[str]]:
        """Seed land economics for every zoning from the country-prior ladder.

        Since the country has no pack yet, the ladder resolves at the
        region / SE-Asia / global rung — exactly the graceful fallback the
        spec asks for."""
        sale: dict[str, float] = {}
        cost: dict[str, float] = {}
        tiers: list[str] = []
        for zoning in _ZONINGS:
            r = resolve_land_factors(country_iso2=iso2, zoning_key=zoning)
            if r.sale_price_per_sqm is not None:
                sale[zoning] = round(float(r.sale_price_per_sqm), 2)
            if r.construction_cost_per_sqm is not None:
                cost[zoning] = round(float(r.construction_cost_per_sqm), 2)
            tiers.append(r.tier.value)
        return (
            {
                "sale_price_per_sqm_by_zoning": sale,
                "construction_cost_per_sqm": cost,
                "rpgt_rate_pct": 0.0,
                "stamp_duty_pct": 0.0,
                "rezoning_timeline_months": 24,
            },
            tiers,
        )

    # ── optional LLM refinement ────────────────────────────────────────────────

    def _llm_economics(
        self, iso2: str, country_name: str | None, offline: dict[str, Any]
    ) -> tuple[dict[str, Any] | None, str | None]:
        complete = self._llm_complete or _default_llm_complete()
        if complete is None:
            return None, None
        currency = _DEFAULT_CURRENCY_BY_ISO2.get(iso2, "USD")
        prompt = self._LLM_PROMPT.format(
            country=country_name or iso2, iso2=iso2, currency=currency
        )
        try:
            raw = complete(prompt)
        except Exception as exc:  # noqa: BLE001 — never abort on LLM failure
            logger.warning("Land bootstrap LLM refine failed for %s: %s", iso2, exc)
            return None, None
        data = _extract_json_object(raw)
        if not data:
            return None, None

        sale = _coerce_zoning_map(data.get("sale_price_per_sqm_by_zoning"))
        cost = _coerce_zoning_map(data.get("construction_cost_per_sqm"))
        if not sale and not cost:
            return None, None
        econ = {
            "sale_price_per_sqm_by_zoning": sale or offline["sale_price_per_sqm_by_zoning"],
            "construction_cost_per_sqm": cost or offline["construction_cost_per_sqm"],
            "rpgt_rate_pct": _clamp_pct(data.get("rpgt_rate_pct"), offline["rpgt_rate_pct"]),
            "stamp_duty_pct": _clamp_pct(data.get("stamp_duty_pct"), offline["stamp_duty_pct"]),
            "rezoning_timeline_months": _as_nonneg(
                data.get("rezoning_timeline_months"), offline["rezoning_timeline_months"]
            ),
        }
        rationale = str(data.get("rationale") or "")[:300] or None
        return econ, rationale

    # ── pack synthesis ──────────────────────────────────────────────────────────

    def _synthesise_pack(
        self,
        iso2: str,
        *,
        country_name: str | None,
        econ: dict[str, Any],
        rationale: str,
        source: str,
    ) -> dict[str, Any]:
        currency_iso = _DEFAULT_CURRENCY_BY_ISO2.get(iso2, "USD")
        primary_code, primary_name = _DEFAULT_PRIMARY_LANG_BY_ISO2.get(iso2, ("en", "English"))

        sale = econ.get("sale_price_per_sqm_by_zoning", {})
        cost = econ.get("construction_cost_per_sqm", {})

        categories: dict[str, dict[str, Any]] = {}
        for asset_class, zoning in _ASSET_CLASSES:
            far = self._far_for(zoning)
            price = float(sale.get(zoning, 0.0) or 0.0)
            build = float(cost.get(zoning, 0.0) or 0.0)
            categories[asset_class] = {
                "isic": "6810",
                "zoning": zoning,
                "valuation_factors": {
                    "permitted_far": far,
                    "sale_price_per_sqm": round(price, 2),
                    "construction_cost_per_sqm": round(build, 2),
                    "unit": f"{currency_iso} per m² of built floor area (DRAFT — review)",
                    "source": f"bootstrap draft ({source}); country-prior ladder + zoning_far_table",
                    "confidence_floor": 0.35,
                    "confidence_ceiling_with_registry_lookup": 0.55,
                },
                "price_bounds": {
                    "sale_price_per_sqm_min": round(price * 0.5, 2),
                    "sale_price_per_sqm_max": round(max(price * 2.0, price + 1.0), 2),
                    "rationale": "DRAFT ±50%/×2 band around the prior; operator narrows on review",
                },
            }

        return {
            "schema_version": "1.0.0",
            "country_iso2": iso2,
            "country_name": country_name or iso2,
            "currency": {"iso": currency_iso, "eur_local_exchange_rate": 1.0},
            "border_pairs": [],
            "languages": {
                "primary": {"code": primary_code, "name": primary_name},
                "secondary": [],
            },
            "registries": [],
            "land_economics": {
                "sale_price_per_sqm_by_zoning": {k: round(float(v), 2) for k, v in sale.items()},
                "construction_cost_per_sqm": {k: round(float(v), 2) for k, v in cost.items()},
                "rpgt_rate_pct": float(econ.get("rpgt_rate_pct", 0.0)),
                "stamp_duty_pct": float(econ.get("stamp_duty_pct", 0.0)),
                "rezoning_timeline_months": float(econ.get("rezoning_timeline_months", 24)),
            },
            "government_portals": [],
            "categories": categories,
            "_provenance": {
                "drafted_by": "land_country_pack_bootstrap",
                "drafted_at_utc": datetime.now(UTC).isoformat(),
                "source": source,
                "rationale": rationale,
                "needs_operator_review": True,
            },
        }

    @staticmethod
    def _far_for(zoning: str) -> float:
        """Permitted FAR for a zoning from config/zoning_far_table.yaml
        (the land FAR catalog), defaulting to 1.0."""
        try:
            catalog = load_zoning_far_table()
            entry = (catalog.get("zoning_far") or {}).get(resolve_zoning_key(zoning)) or {}
            return float(entry.get("permitted_far", 1.0) or 1.0)
        except Exception:  # noqa: BLE001
            return 1.0

    def _write_draft(self, iso2: str, pack: dict[str, Any]) -> Path:
        path = pack_path(iso2, in_drafts=True)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".yaml.tmp")
        tmp.write_text(
            yaml.safe_dump(pack, sort_keys=False, allow_unicode=True), encoding="utf-8"
        )
        os.replace(tmp, path)
        logger.info("Land country-pack draft written to %s (%s).", path, pack["_provenance"]["source"])
        return path


# ── helpers ─────────────────────────────────────────────────────────────────


def _coerce_zoning_map(value: Any) -> dict[str, float]:
    if not isinstance(value, dict):
        return {}
    out: dict[str, float] = {}
    for k, v in value.items():
        key = str(k).strip().lower()
        if key not in _ZONINGS:
            continue
        try:
            num = float(v)
        except (TypeError, ValueError):
            continue
        if num > 0:
            out[key] = num
    return out


def _clamp_pct(value: Any, default: float) -> float:
    try:
        num = float(value)
    except (TypeError, ValueError):
        return float(default)
    return max(0.0, min(100.0, num))


def _as_nonneg(value: Any, default: float) -> float:
    try:
        num = float(value)
    except (TypeError, ValueError):
        return float(default)
    return max(0.0, num)


def _extract_json_object(raw: str) -> dict[str, Any] | None:
    text = str(raw or "").strip()
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end == -1 or end <= start:
        return None
    try:
        data = json.loads(text[start : end + 1])
    except json.JSONDecodeError:
        return None
    return data if isinstance(data, dict) else None


def _default_llm_complete() -> LLMComplete | None:
    """Lazily build the LandIntel cheap LLM; None when no key/endpoint."""
    try:
        from src.agentic_layer.services.landintel_llm_clients import (
            LandIntelLLMClientFactory,
        )

        llm = LandIntelLLMClientFactory.build_haiku_chat_llm(
            LandIntelLLMClientFactory.triage_config()
        )

        def _complete(prompt: str) -> str:
            result = llm.invoke(prompt)
            return getattr(result, "content", str(result))

        return _complete
    except Exception as exc:  # noqa: BLE001
        logger.info("Land bootstrap LLM factory unavailable (%s).", exc)
        return None


__all__ = [
    "LandBootstrapResult",
    "LandCountryPackBootstrap",
    "bootstrap_agent_enabled",
]
