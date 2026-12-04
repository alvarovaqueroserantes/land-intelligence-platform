"""Region asset-class detector (Flow 1 / A2).

Given a region (lat/lon, optional country/continent), decide **which land asset
classes matter there** — so each region runs the *right* experts instead of a
fixed list, and any asset class *without* an expert is surfaced for dynamic
creation (A3).

Three tiers, increasing power + cost (no region/country is hardcoded — all signal
comes from config + models + data):

1. **Corpus tier** (always on, free, deterministic): ranks the registered asset
   classes by their country-adjusted ``priority_weight`` from
   ``config/discovery_keywords/*.yaml``. Works fully in shadow / zero-spend.
2. **LLM tier** (opt-in, ``use_llm``): asks Claude which asset classes are most
   numerous/valuable for the region — region-aware, and may surface **novel
   asset classes not yet in the corpus** (``has_specialist=False`` → A3 will
   create an expert). Cached per country/continent to bound spend.
3. **Places-Aggregate tier** (injectable seam, ``poi_density_fn``): empirical
   POI density per asset class from Google **Places Aggregate** — wired in the
   Google-APIs workstream; off by default.

Every detected asset class is flagged ``has_specialist`` (a registered specialist
+ keyword corpus exists) so the conductor runs supported asset classes now and
records the rest as the A3 work queue.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from src.agentic_layer.config.keyword_corpus import get_priority_weight
from src.agentic_layer.specialists._factory import (
    KNOWN_SPECIALIST_CATEGORIES,
    is_supported_asset_class,
    supported_asset_classes,
)
from src.config.logger import get_logger

logger = get_logger("Swarm.TypeDetector")

# A free-text LLM completion: prompt -> raw text. Injectable for tests; the
# default lazily builds Claude's utility model.
LLMComplete = Callable[[str], str]
# Empirical POI density per asset class for a region (Google Places Aggregate).
PoiDensityFn = Callable[..., dict[str, float]]

_SNAKE_RE = re.compile(r"[^a-z0-9]+")


def _to_snake(value: str) -> str:
    return _SNAKE_RE.sub("_", str(value).strip().lower()).strip("_")


@dataclass(frozen=True)
class DetectedAssetClass:
    """One land asset class the detector believes is relevant to a region."""

    category: str
    priority: float
    has_specialist: bool
    source: str  # "corpus" | "llm" | "places_aggregate"
    rationale: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "category": self.category,
            "priority": round(self.priority, 4),
            "hasSpecialist": self.has_specialist,
            "source": self.source,
            "rationale": self.rationale,
        }


def _default_llm_complete() -> LLMComplete | None:
    """Lazily build Claude's utility model as the default LLM tier backend."""
    try:
        from src.agentic_layer.claude_provider import build_utility_model

        model = build_utility_model(temperature=0.0)

        def _complete(prompt: str) -> str:
            result = model.invoke(prompt)
            return getattr(result, "content", str(result))

        return _complete
    except Exception as exc:  # noqa: BLE001
        logger.warning("LLM type-detection unavailable: %s", exc)
        return None


_LLM_PROMPT = """You are a real-estate land-opportunity analyst.
For the region near latitude {lat:.3f}, longitude {lon:.3f} (country: {country}, \
continent: {continent}), list the 3-6 land asset classes that are most \
NUMEROUS and VALUABLE for land investment / development THERE, most important first.

Prefer these canonical asset classes when one fits: {known}. If a locally important \
land asset class fits none of them, propose a new short snake_case asset-class name.

Return ONLY a JSON array, each item: {{"type": "<name or canonical>", \
"canonical": "<one of the canonical ids or null>", "rationale": "<<=12 words>"}}."""


class RegionAssetClassDetector:
    """Ranks region-relevant land asset classes across corpus + LLM (+ POI) tiers."""

    def __init__(
        self,
        *,
        top_k: int = 4,
        use_llm: bool = False,
        llm_complete: LLMComplete | None = None,
        poi_density_fn: PoiDensityFn | None = None,
    ) -> None:
        self._top_k = max(1, int(top_k))
        self._use_llm = bool(use_llm)
        self._llm_complete = llm_complete
        self._poi_density_fn = poi_density_fn
        self._llm_cache: dict[str, list[DetectedAssetClass]] = {}

    # ── corpus tier ─────────────────────────────────────────────────────────────

    def _corpus_tier(self, country_iso2: str | None) -> list[DetectedAssetClass]:
        # Ranks ALL supported asset classes — the canonical ones and any A3
        # generated experts — so a created expert becomes a candidate everywhere.
        items = [
            DetectedAssetClass(
                category=cat,
                priority=float(get_priority_weight(cat, country_iso2)),
                has_specialist=True,
                source="corpus",
                rationale="registered specialist; country-adjusted priority",
            )
            for cat in supported_asset_classes()
        ]
        items.sort(key=lambda d: d.priority, reverse=True)
        return items

    # ── llm tier ────────────────────────────────────────────────────────────────

    @staticmethod
    def _parse_llm(raw: str) -> list[tuple[str, str | None, str]]:
        """Extract (type, canonical|None, rationale) tuples from an LLM reply."""
        text = raw.strip()
        start, end = text.find("["), text.rfind("]")
        if start == -1 or end == -1 or end <= start:
            return []
        try:
            data = json.loads(text[start : end + 1])
        except json.JSONDecodeError:
            return []
        out: list[tuple[str, str | None, str]] = []
        for item in data if isinstance(data, list) else []:
            if not isinstance(item, dict):
                continue
            name = str(item.get("type") or item.get("canonical") or "").strip()
            if not name:
                continue
            canonical = item.get("canonical")
            canonical = str(canonical).strip().lower() if canonical else None
            out.append((name, canonical, str(item.get("rationale") or "")))
        return out

    def _llm_tier(
        self, lat: float, lon: float, country_iso2: str | None, continent: str | None
    ) -> list[DetectedAssetClass]:
        cache_key = (country_iso2 or continent or f"{round(lat, 1)},{round(lon, 1)}").upper()
        if cache_key in self._llm_cache:
            return self._llm_cache[cache_key]

        complete = self._llm_complete or _default_llm_complete()
        if complete is None:
            return []
        prompt = _LLM_PROMPT.format(
            lat=lat,
            lon=lon,
            country=country_iso2 or "unknown",
            continent=continent or "unknown",
            known=", ".join(KNOWN_SPECIALIST_CATEGORIES),
        )
        try:
            raw = complete(prompt)
        except Exception as exc:  # noqa: BLE001 — LLM failure must not halt detection
            logger.warning("LLM type-detection call failed: %s", exc)
            return []

        parsed = self._parse_llm(raw)
        out: list[DetectedAssetClass] = []
        n = len(parsed)
        for rank, (name, canonical, rationale) in enumerate(parsed):
            category = (
                canonical
                if canonical in KNOWN_SPECIALIST_CATEGORIES
                else _to_snake(canonical or name)
            )
            if not category:
                continue
            # Supported = a canonical OR an A3 generated expert exists.
            has_specialist = is_supported_asset_class(category)
            out.append(
                DetectedAssetClass(
                    category=category,
                    priority=round(1.0 - (rank / max(1, n)), 4),
                    has_specialist=has_specialist,
                    source="llm",
                    rationale=rationale,
                )
            )
        self._llm_cache[cache_key] = out
        return out

    # ── merge + detect ──────────────────────────────────────────────────────────

    @staticmethod
    def _merge(
        primary: list[DetectedAssetClass], fill: list[DetectedAssetClass]
    ) -> list[DetectedAssetClass]:
        seen = {d.category for d in primary}
        merged = list(primary)
        for d in fill:
            if d.category not in seen:
                merged.append(d)
                seen.add(d.category)
        return merged

    def detect(
        self,
        *,
        latitude: float,
        longitude: float,
        country_iso2: str | None = None,
        continent: str | None = None,
    ) -> list[DetectedAssetClass]:
        """Ranked, deduplicated land asset classes for a region (length ≤ top_k)."""
        corpus = self._corpus_tier(country_iso2)
        detected = corpus
        if self._use_llm:
            llm = self._llm_tier(latitude, longitude, country_iso2, continent)
            if llm:
                detected = self._merge(llm, corpus)  # region-aware LLM first, corpus fills
        return detected[: self._top_k]


__all__ = ["DetectedAssetClass", "RegionAssetClassDetector"]
