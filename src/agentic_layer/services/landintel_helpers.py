"""Pure helper functions extracted from ``LandIntelAgent`` (TD-006 / D-011, Phase 1).

These are the Tier-1, zero-`self`-coupling helpers — deterministic geo/string
utilities, LLM-failure predicates, and strict-zero-quota math — moved out of the
5.6k-LOC god object verbatim. ``LandIntelAgent`` keeps thin ``@staticmethod`` /
``@classmethod`` wrappers that delegate here, so the public surface, attribute
access (e.g. ``LandIntelAgent._is_cognitive_failure``) and the source-text wiring
tests stay green while the monolith shrinks.

Behaviour is intentionally identical to the original methods — do not "improve"
the logic here without regenerating the LandIntel golden baseline.
"""
from __future__ import annotations

import json
import math
import os
import re
from typing import Any

__all__ = [
    "should_use_deterministic_scoring",
    "candidate_id",
    "haversine_km",
    "query_tokens",
    "resolve_query_categories",
    "source_search_text",
    "discovery_dedupe_key",
    "query_category_from_text",
    "is_cognitive_failure",
    "resolve_strict_zero_quota_categories",
    "filter_strict_zero_quota",
    "is_transient_tpm_failure",
]


def should_use_deterministic_scoring(
    *, source_type: str, llm_scored_count: int, llm_score_limit: int
) -> bool:
    if source_type == "inventory_grounded":
        return True
    return llm_score_limit >= 0 and llm_scored_count >= llm_score_limit


def candidate_id(
    name: str, lat: float | None, lon: float | None, source_type: str, provider: str
) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-") or "candidate"
    lat_label = "na" if lat is None else f"{lat:.5f}"
    lon_label = "na" if lon is None else f"{lon:.5f}"
    return f"{provider}:{source_type}:{slug}:{lat_label}:{lon_label}"


def haversine_km(lat_a: float, lon_a: float, lat_b: float, lon_b: float) -> float:
    radius_km = 6371.0088
    d_lat = math.radians(float(lat_b) - float(lat_a))
    d_lon = math.radians(float(lon_b) - float(lon_a))
    term = (
        math.sin(d_lat / 2.0) ** 2
        + math.cos(math.radians(float(lat_a)))
        * math.cos(math.radians(float(lat_b)))
        * math.sin(d_lon / 2.0) ** 2
    )
    return float(2.0 * radius_km * math.asin(math.sqrt(term)))


def query_tokens(query: str) -> list[str]:
    return [token for token in re.findall(r"[a-z0-9]+", query.lower()) if len(token) >= 3]


def resolve_query_categories(query: str) -> set[str]:
    lowered = query.lower()
    categories: set[str] = set()
    if any(token in lowered for token in ("industrial", "logistics", "warehouse", "factory", "industrial park")):
        categories.add("industrial_land")
    if any(token in lowered for token in ("residential", "housing", "subdivision", "bungalow", "apartment")):
        categories.add("residential_land")
    if any(token in lowered for token in ("commercial", "retail", "office", "shoplot", "shopping")):
        categories.add("commercial_land")
    if any(token in lowered for token in ("agricultural", "farm", "farmland", "plantation", "orchard", "paddy")):
        categories.add("agricultural_land")
    if any(token in lowered for token in ("mixed", "mixed-use", "integrated", "township")):
        categories.add("mixed_development_land")
    if any(token in lowered for token in ("transit", "mrt", "lrt", "tod", "station", "interchange")):
        categories.add("transit_oriented_land")
    return categories or {
        "industrial_land",
        "residential_land",
        "commercial_land",
        "mixed_development_land",
    }


def source_search_text(source: dict[str, Any]) -> str:
    detail_values = source.get("details", {})
    if isinstance(detail_values, dict):
        details = " ".join(str(value) for value in detail_values.values())
    else:
        details = str(detail_values or "")
    return " ".join(
        [
            str(source.get("name", "")),
            # `asset_class` is the land-domain key.
            str(source.get("asset_class", "")),
            str(source.get("category", "")),
            str(source.get("district", "")),
            str(source.get("province", "")),
            str(source.get("location", "")),
            details,
        ]
    ).lower()


def discovery_dedupe_key(site: dict[str, Any]) -> tuple[str, str, str]:
    source_id = str(site.get("source_id", "")).strip().lower()
    name = re.sub(r"\s+", " ", str(site.get("name", "")).strip().lower())
    lat = site.get("lat")
    lon = site.get("lon")
    if source_id:
        return ("source_id", source_id, "")
    if lat in (None, "") or lon in (None, ""):
        return ("name", name, "")
    return ("name_coords", name, f"{float(lat):.4f}:{float(lon):.4f}")


def query_category_from_text(query: str) -> str:
    lowered = query.lower()
    if any(token in lowered for token in ("residential", "housing", "subdivision", "bungalow")):
        return "residential_land"
    if any(token in lowered for token in ("commercial", "retail", "office", "shoplot")):
        return "commercial_land"
    if any(token in lowered for token in ("agricultural", "farm", "plantation", "orchard", "paddy")):
        return "agricultural_land"
    if any(token in lowered for token in ("transit", "mrt", "lrt", "tod", "station", "interchange")):
        return "transit_oriented_land"
    if any(token in lowered for token in ("mixed", "integrated", "township")):
        return "mixed_development_land"
    return "industrial_land"


def is_cognitive_failure(exc: Exception) -> bool:
    """Return True if exc is an auth or quota error that means all LLM providers are dead."""
    msg = str(exc).lower()
    type_name = type(exc).__name__.lower()
    auth_types = {"authenticationerror", "permissiondeniederror", "authenticationsucceeds"}
    auth_keywords = {"authentication", "api key", "apikey", "unauthorized", "invalid api key",
                    "quota exceeded", "insufficient_quota", "rate_limit_exceeded",
                    "you didn't provide an api key", "incorrect api key"}
    if any(t in type_name for t in auth_types):
        return True
    return any(k in msg for k in auth_keywords)


def resolve_strict_zero_quota_categories() -> set[str]:
    """P6 — Return the set of categories with ``quota=0`` under ``quota_strategy='strict'``.

    Reads ``REOS_PER_CATEGORY_QUOTAS_JSON`` + ``REOS_QUOTA_STRATEGY``. Returns an empty
    set when the strategy is not strict, the env vars are absent, or parsing fails
    (best-effort — falls back to the legacy "qualify everything" behaviour).
    """
    strategy = (os.getenv("REOS_QUOTA_STRATEGY", "fill_down") or "").strip().lower()
    if strategy != "strict":
        return set()
    raw = os.getenv("REOS_PER_CATEGORY_QUOTAS_JSON", "")
    if not raw:
        return set()
    try:
        parsed = json.loads(raw)
    except Exception:  # noqa: BLE001
        return set()
    if not isinstance(parsed, dict):
        return set()
    zero_cats: set[str] = set()
    for cat, q in parsed.items():
        try:
            if int(q) == 0:
                zero_cats.add(str(cat).strip().lower())
        except (TypeError, ValueError):
            continue
    return zero_cats


def filter_strict_zero_quota(
    candidates_with_context: list[tuple[str, str, dict[str, Any], str]],
    *,
    zero_cats: set[str],
) -> tuple[list[tuple[str, str, dict[str, Any], str]], int]:
    """P6 + P9.A1 — Drop candidates whose category sits at ``quota=0`` under the
    strict quota strategy.

    Two-pass exclusion: (1) ``optimizer_category``/``category`` field match, and
    (2) ``company_name`` name-token match against the excluded category's regex
    (closes the agro_industrial-relabel leak from run ``20260530T221941Z``).

    ``zero_cats`` is resolved by the caller (``LandIntelAgent._filter_strict_zero_quota``
    delegates to ``cls._resolve_strict_zero_quota_categories()``), preserving the
    original class-level dispatch. Returns ``(kept, dropped_count)``.
    """
    if not zero_cats:
        return list(candidates_with_context), 0

    from src.agentic_layer.specialists import name_matches_excluded_category

    def _row_category(row: tuple[str, str, dict[str, Any], str]) -> str:
        listing = row[2] or {}
        return str(
            listing.get("optimizer_category")
            or listing.get("category")
            or ""
        ).strip().lower()

    def _row_name(row: tuple[str, str, dict[str, Any], str]) -> str:
        listing = row[2] or {}
        return str(
            listing.get("company_name")
            or listing.get("name")
            or ""
        )

    kept: list[tuple[str, str, dict[str, Any], str]] = []
    dropped = 0
    for row in candidates_with_context:
        # Pass 1 — category-field match.
        if _row_category(row) in zero_cats:
            dropped += 1
            continue
        # Pass 2 — name-token match against any excluded category.
        name = _row_name(row)
        if any(name_matches_excluded_category(name, cat) for cat in zero_cats):
            dropped += 1
            continue
        kept.append(row)
    return kept, dropped


def is_transient_tpm_failure(exc: Exception) -> bool:
    """P6 — Return True for a *transient* 429 (TPM exhausted) that the provider tells
    us to retry on (OpenAI/Anthropic rate-limit messages). Provider-agnostic; matches
    on the message text.
    """
    msg = str(exc).lower()
    if "429" not in msg:
        return False
    return any(
        tok in msg for tok in (
            "rate limit", "rate_limit", "tokens per min", "tpm",
            "too many requests", "please try again",
        )
    )
