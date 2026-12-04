"""ExpertFactory — the platform creates its own asset-class expert (A3).

When A2 surfaces a land asset class with no specialist, this meta-agent
**invents one** — no hardcoded region or country. Because a specialist is
data-driven (a discovery-keyword pack + ``valuation_factors`` + ``price_bounds``
read by
:class:`~src.agentic_layer.specialists._generic_specialist.LandExpertSpecialist`),
"creating an expert" means drafting + persisting a generated corpus pack and
clearing the caches so the rest of the platform immediately resolves it.

A3 emits a fully **land-shaped** expert pack — zoning/keyword discovery blocks
plus a land ``valuation_factors`` block (representative GDV, price-per-sqm,
permitted FAR, site risks) and a GDV ``price_bounds`` band. No prior-domain
chemistry roles or capacity factors survive the conversion; ``asset_role`` now
carries the development posture (greenfield / brownfield / rezoning_play).

Two drafting tiers (mirroring A2): a deterministic **template** (free, for
shadow / zero-spend) and an opt-in **LLM** draft (region-aware keywords, OSM
tags, a representative GDV, and a price band). Every draft is
**guardrailed** (snake_case asset class, never shadow a canonical asset class,
sane positive bounds under a global ceiling) before it is written.
"""

from __future__ import annotations

import json
import os
import re
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import yaml

from src.agentic_layer.config import keyword_corpus
from src.agentic_layer.specialists._factory import (
    KNOWN_SPECIALIST_CATEGORIES,
    reset_factory_cache,
)
from src.config.logger import get_logger

logger = get_logger("Swarm.ExpertFactory")

LLMComplete = Callable[[str], str]

# Guardrails. These `*_GDV` scalar-slot constants are GDV (gross
# development value) ceilings in local currency.
GLOBAL_MAX_GDV = 5_000_000_000.0  # global GDV ceiling
_DEFAULT_SCALED_GDV = 15_000_000.0  # default representative-parcel GDV
_DEFAULT_MAX_GDV = 500_000_000.0  # default per-asset-class GDV ceiling
# Development posture values for `asset_role` (kept as the stable field name).
_DEVELOPMENT_POSTURES = ("greenfield", "brownfield", "rezoning_play")
_DEFAULT_DEVELOPMENT_POSTURE = "greenfield"
# Name hints that suggest a brownfield (already-developed / redevelopment) posture.
_BROWNFIELD_HINTS = ("brownfield", "redevelopment", "infill", "regeneration", "former", "ex_")
_SNAKE_RE = re.compile(r"[^a-z0-9]+")


def _to_snake(value: str) -> str:
    return _SNAKE_RE.sub("_", str(value).strip().lower()).strip("_")


@dataclass(frozen=True)
class DynamicSpecialistSpec:
    """A generated land expert: a discovery-keyword pack + valuation model.

    The ``*_gdv`` suffix on the scalar fields is a frozen on-disk /
    cross-module slot name kept for schema stability; in the land domain each
    such field carries a GDV (gross development value) in local currency — a
    parcel valuation, never a monthly volume.
    """

    category: str
    synonyms: list[str]
    asset_role: str  # development posture: greenfield | brownfield | rezoning_play
    scaled_estimate_gdv: float  # representative-parcel GDV (stable slot)
    bound_min_gdv: float  # GDV floor (stable slot)
    bound_max_gdv: float  # GDV ceiling (stable slot)
    osm_tags: list[str] = field(default_factory=list)
    nace_codes: list[str] = field(default_factory=list)
    rationale: str = ""
    source: str = "template"
    region_context: dict[str, Any] = field(default_factory=dict)
    # Land valuation factors — the land-development drivers for this asset class.
    price_per_sqm: float | None = None
    permitted_far: float | None = None
    site_risks: list[str] = field(default_factory=list)

    def to_corpus_yaml(self) -> dict[str, Any]:
        """Serialize to the canonical discovery-keyword pack schema (+ provenance)."""
        return {
            "schema_version": "1.0.0",
            "category": self.category,
            "optimizer_category": self.category,
            "target_id": f"{self.category}_target",
            "asset_role": self.asset_role,
            "collection_alias": f"{self.category}_sources",
            "priority_weight": 0.5,
            "generated": True,
            "generated_provenance": {
                "generated_at": datetime.now(UTC).isoformat(),
                "source": self.source,
                "region_context": self.region_context,
                "rationale": self.rationale,
            },
            "osm_tags": list(self.osm_tags),
            "nace_codes": list(self.nace_codes),
            "languages": {"en": {"synonyms": list(self.synonyms), "exclusions": []}},
            # Land valuation block (mirrors the canonical asset-class packs).
            # `scaled_estimate_gdv` keeps the frozen scalar-slot key the
            # generated-expert specialist reads; it carries a representative GDV.
            "valuation_factors": {
                "scaled_estimate_gdv": self.scaled_estimate_gdv,
                "price_per_sqm": self.price_per_sqm,
                "permitted_far": self.permitted_far,
                "gdv_reference": self.scaled_estimate_gdv,
                "confidence_floor": 0.35,
                "source": f"generated:{self.source}",
            },
            "price_bounds": {
                "gdv_min": self.bound_min_gdv,
                "gdv_max": self.bound_max_gdv,
            },
            "site_factors": {
                "site_risks": list(self.site_risks),
            },
        }


_LLM_PROMPT = """You are a real-estate land-development analyst for the Platform LandIntel platform.
Design a discovery + valuation profile for the land asset class "{category}" (region: {region}).
Base your estimates on known regional benchmarks from the LandIntel knowledge corpus where available.
Note: `asset_role` and `*_gdv` are frozen schema-slot names; `asset_role` carries the development posture (greenfield/brownfield/rezoning_play) and `*_gdv` carries GDV in local currency.

The region context is a dictionary containing regional keys, e.g. 'country_code' (ISO2), 'climate_zone' (e.g., tropical, temperate), and 'regulatory_regime' (e.g., zoning authority).

CANONICAL REFERENCE EXAMPLE (industrial_land):
{{
  "synonyms": ["industrial land for sale", "logistics warehouse plot", "industrial park parcel"],
  "asset_role": "greenfield",
  "osm_tags": ["landuse=industrial", "industrial=yes"],
  "nace_codes": ["68.10"],
  "scaled_estimate_gdv": 15000000.0,
  "min_gdv": 1000000.0,
  "max_gdv": 500000000.0,
  "price_per_sqm": 1000.0,
  "permitted_far": 1.5,
  "site_risks": ["flood_zone", "steep_terrain"],
  "rationale": "Representative 10,000 m2 industrial plot at FAR 1.5 and a typical regional price of ~1,000 per m2 -> buildable GDV ~15M. The scaled_estimate / min / max fields all carry GDV (a parcel valuation, not a volume)."
}}

Return ONLY a valid JSON object matching the schema above. The scaled_estimate_gdv / min_gdv / max_gdv fields carry gross development value (GDV) in local currency (a parcel valuation, not a volume); the *_gdv suffix is a frozen schema-slot name only. asset_role is the development posture (greenfield / brownfield / rezoning_play). price_per_sqm is the typical regional land price per m2; permitted_far is the plot ratio / floor-area ratio; site_risks lists the dominant site constraints (e.g. flood_zone, steep_terrain). Rationale must be <= 50 words explaining the valuation basis and the primary data source.
"""


class ExpertFactory:
    """Drafts, guardrails, persists and registers generated asset-class experts."""

    def __init__(
        self,
        *,
        use_llm: bool = False,
        llm_complete: LLMComplete | None = None,
        output_dir: Path | None = None,
    ) -> None:
        self._use_llm = bool(use_llm)
        self._llm_complete = llm_complete
        self._output_dir = output_dir  # defaults lazily to keyword_corpus.generated_dir()

    # ── drafting ────────────────────────────────────────────────────────────────

    def _template_spec(
        self, category: str, region_context: dict[str, Any]
    ) -> DynamicSpecialistSpec:
        words = category.replace("_", " ").strip()
        posture = (
            "brownfield"
            if any(h in category for h in _BROWNFIELD_HINTS)
            else _DEFAULT_DEVELOPMENT_POSTURE
        )
        return DynamicSpecialistSpec(
            category=category,
            synonyms=[words, f"{words} parcel", f"{words} plot", f"{words} site"],
            asset_role=posture,
            scaled_estimate_gdv=_DEFAULT_SCALED_GDV,
            bound_min_gdv=0.0,
            bound_max_gdv=_DEFAULT_MAX_GDV,
            rationale="template draft (no LLM) — operator review recommended",
            source="template",
            region_context=region_context,
        )

    def _llm_spec(
        self, category: str, region_context: dict[str, Any]
    ) -> DynamicSpecialistSpec | None:
        complete = self._llm_complete or _default_llm_complete()
        if complete is None:
            return None
        prompt = _LLM_PROMPT.format(category=category, region=region_context or "unknown")
        try:
            raw = complete(prompt)
        except Exception as exc:  # noqa: BLE001
            logger.warning("ExpertFactory LLM draft failed for %s: %s", category, exc)
            return None
        data = _extract_json_object(raw)
        if not data:
            return None
        synonyms = [str(s).strip() for s in data.get("synonyms", []) if str(s).strip()]
        if not synonyms:
            synonyms = [category.replace("_", " ")]
        posture = str(data.get("asset_role") or "").strip().lower()
        if posture not in _DEVELOPMENT_POSTURES:
            posture = (
                "brownfield"
                if any(h in category for h in _BROWNFIELD_HINTS)
                else _DEFAULT_DEVELOPMENT_POSTURE
            )
        return DynamicSpecialistSpec(
            category=category,
            synonyms=synonyms[:8],
            asset_role=posture,
            scaled_estimate_gdv=_as_float(
                data.get("scaled_estimate_gdv"), _DEFAULT_SCALED_GDV
            ),
            bound_min_gdv=_as_float(data.get("min_gdv"), 0.0),
            bound_max_gdv=_as_float(data.get("max_gdv"), _DEFAULT_MAX_GDV),
            osm_tags=[str(t).strip() for t in data.get("osm_tags", []) if str(t).strip()][:8],
            nace_codes=[str(c).strip() for c in data.get("nace_codes", []) if str(c).strip()][:6],
            rationale=str(data.get("rationale") or "")[:500],
            source="llm",
            region_context=region_context,
            price_per_sqm=_as_float(data.get("price_per_sqm"), None) if data.get("price_per_sqm") is not None else None,
            permitted_far=_as_float(data.get("permitted_far"), None) if data.get("permitted_far") is not None else None,
            site_risks=[str(r).strip() for r in data.get("site_risks", []) if str(r).strip()][:6],
        )

    @staticmethod
    def _guardrail(spec: DynamicSpecialistSpec) -> DynamicSpecialistSpec:
        """Clamp a draft into a sane, safe GDV band before it is persisted."""
        lo = max(0.0, spec.bound_min_gdv)
        hi = min(GLOBAL_MAX_GDV, max(spec.bound_max_gdv, lo + 1.0))
        scaled = min(hi, max(lo, spec.scaled_estimate_gdv))
        synonyms = spec.synonyms or [spec.category.replace("_", " ")]
        from dataclasses import replace

        return replace(
            spec,
            synonyms=synonyms,
            scaled_estimate_gdv=round(scaled, 2),
            bound_min_gdv=round(lo, 2),
            bound_max_gdv=round(hi, 2),
        )

    # ── create ──────────────────────────────────────────────────────────────────

    def _dir(self) -> Path:
        return self._output_dir or keyword_corpus.generated_dir()

    def exists(self, category: str) -> bool:
        return (self._dir() / f"{_to_snake(category)}.yaml").exists()

    def create(
        self,
        category: str,
        *,
        region_context: dict[str, Any] | None = None,
        overwrite: bool = False,
    ) -> DynamicSpecialistSpec | None:
        """Create + register a generated expert for ``category``. Returns the
        spec, or None if skipped (a canonical category, or already generated)."""
        key = _to_snake(category)
        region_context = region_context or {}
        if not key:
            return None
        if key in KNOWN_SPECIALIST_CATEGORIES:
            logger.info("Skipping expert creation for canonical category %s", key)
            return None
        if self.exists(key) and not overwrite:
            logger.info("Expert for %s already generated — skipping.", key)
            return None

        spec = (
            self._llm_spec(key, region_context) if self._use_llm else None
        ) or self._template_spec(key, region_context)
        spec = self._guardrail(spec)
        self._persist(spec)
        # Make the new expert immediately resolvable everywhere.
        keyword_corpus.reset_cache()
        reset_factory_cache()
        logger.info(
            "Created generated expert '%s' (%s, GDV %.0f, band %.0f-%.0f).",
            key,
            spec.source,
            spec.scaled_estimate_gdv,
            spec.bound_min_gdv,
            spec.bound_max_gdv,
        )
        return spec

    def _persist(self, spec: DynamicSpecialistSpec) -> Path:
        out_dir = self._dir()
        out_dir.mkdir(parents=True, exist_ok=True)
        path = out_dir / f"{spec.category}.yaml"
        tmp = path.with_suffix(".yaml.tmp")
        tmp.write_text(yaml.safe_dump(spec.to_corpus_yaml(), sort_keys=False), encoding="utf-8")
        os.replace(tmp, path)
        return path


def _as_float(value: Any, default: float) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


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
    try:
        from src.agentic_layer.claude_provider import build_utility_model

        model = build_utility_model(temperature=0.1)

        def _complete(prompt: str) -> str:
            result = model.invoke(prompt)
            return getattr(result, "content", str(result))

        return _complete
    except Exception as exc:  # noqa: BLE001
        logger.warning("ExpertFactory LLM unavailable: %s", exc)
        return None


__all__ = ["DynamicSpecialistSpec", "ExpertFactory"]
