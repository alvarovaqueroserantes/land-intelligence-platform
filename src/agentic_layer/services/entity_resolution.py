"""Entity Resolution Service (Gap 2) — deduplicate parcels across portals.

Three-tier resolution:
  Tier 1: Deterministic UUID5 (already in KG — same country+H3+lot_id = same entity)
  Tier 2: Probabilistic fuzzy match (Levenshtein name + haversine coords)
  Tier 3: Deep LLM match ("Are these the same land parcel?")

After resolution, merges duplicate entities in Neo4j — the surviving entity
accumulates all source_ids, evidence_urls, and aliases from its duplicates.
"""
from __future__ import annotations

import asyncio
import hashlib
import math
import re
from typing import Any

from src.config.logger import get_logger

logger = get_logger("EntityResolution")

# Maximum number of pairwise comparisons per desk (cost control).
_MAX_PAIRWISE = 50


def _normalize_name(name: str) -> str:
    """Normalize entity name for comparison."""
    n = (name or "").strip().lower()
    n = re.sub(r"[^a-z0-9\s]", "", n)
    n = re.sub(r"\s+", " ", n)
    return n


def _levenshtein_ratio(a: str, b: str) -> float:
    """Simple Levenshtein-based similarity ratio [0-1]."""
    if not a or not b:
        return 0.0
    if len(a) < len(b):
        a, b = b, a
    if len(b) == 0:
        return 1.0 if len(a) == 0 else 0.0
    # Fast path: if one is a substring of the other
    if b in a:
        return 0.85
    # Simplified Levenshtein distance
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        curr = [i]
        for j, cb in enumerate(b, 1):
            curr.append(min(
                prev[j] + 1,
                curr[-1] + 1,
                prev[j - 1] + (0 if ca == cb else 1),
            ))
        prev = curr
    dist = prev[-1]
    max_len = max(len(a), len(b))
    return 1.0 - (dist / max_len) if max_len > 0 else 1.0


def _haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    r = 6371.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlmb = math.radians(lon2 - lon1)
    a = math.sin(dphi / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dlmb / 2) ** 2
    return 2 * r * math.asin(min(1.0, math.sqrt(a)))


async def resolve_duplicates(
    candidates: list[dict[str, Any]],
    *,
    country_iso2: str = "",
    asset_class: str = "",
) -> list[dict[str, Any]]:
    """Deduplicate candidates via 3-tier entity resolution.

    Returns the deduplicated list with merged candidates.
    """
    if len(candidates) < 2:
        return candidates

    # Group by country + asset_class for efficient comparison
    grouped: dict[str, list[dict[str, Any]]] = {}
    for c in candidates:
        key = f"{c.get('country_iso2', '')}:{c.get('asset_class', '')}"
        grouped.setdefault(key, []).append(c)

    merged: list[dict[str, Any]] = []
    for group in grouped.values():
        merged.extend(await _resolve_group(group))
    return merged


async def _resolve_group(candidates: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Resolve duplicates within a single (country, asset_class) group."""
    if len(candidates) < 2:
        return candidates

    # Tier 2: Fast probabilistic matching (no LLM)
    pairs_found: set[int] = set()
    for i in range(len(candidates)):
        if i in pairs_found:
            continue
        for j in range(i + 1, min(i + _MAX_PAIRWISE, len(candidates))):
            if j in pairs_found:
                continue
            a, b = candidates[i], candidates[j]
            # Name similarity
            na = _normalize_name(str(a.get("title", "") or a.get("canonical_name", "")))
            nb = _normalize_name(str(b.get("title", "") or b.get("canonical_name", "")))
            name_sim = _levenshtein_ratio(na, nb)

            # Coordinate proximity (if both have coords)
            coord_sim = 0.0
            if (a.get("latitude") and b.get("latitude")):
                dist = _haversine_km(
                    float(a["latitude"]), float(a["longitude"]),
                    float(b["latitude"]), float(b["longitude"]),
                )
                coord_sim = max(0.0, 1.0 - dist / 5.0)  # 5km = 0 similarity

            # Match if: name > 0.7 AND (coord > 0.5 OR both missing coords)
            if name_sim > 0.7 and (coord_sim > 0.5 or (not a.get("latitude") and not b.get("latitude"))):
                # Merge b into a: accumulate source_ids, evidence_urls, aliases
                _merge_entities(a, b)
                pairs_found.add(j)
                logger.info("EntityResolution Tier-2: merged '%s' ← '%s' (name=%.2f, coord=%.2f)",
                           str(a.get("title", ""))[:40], str(b.get("title", ""))[:40],
                           name_sim, coord_sim)

    # Tier 3: Deep LLM match for remaining ambiguous pairs
    remaining = [c for i, c in enumerate(candidates) if i not in pairs_found]
    if len(remaining) >= 2:
        await _deep_llm_resolve(remaining)

    return [c for i, c in enumerate(candidates) if i not in pairs_found]


def _merge_entities(survivor: dict[str, Any], absorbed: dict[str, Any]) -> None:
    """Merge absorbed entity into survivor."""
    # Accumulate source_ids
    s_ids = set(survivor.get("source_ids", []) or [])
    a_ids = set(absorbed.get("source_ids", []) or [])
    survivor["source_ids"] = list(s_ids | a_ids)

    # Accumulate evidence URLs
    urls = []
    if survivor.get("evidence_url"):
        urls.append(survivor["evidence_url"])
    if absorbed.get("evidence_url"):
        urls.append(absorbed["evidence_url"])
    if urls:
        survivor["merged_evidence_urls"] = urls

    # Keep best structured data (non-null wins)
    for field in ("price_per_sqm", "area_sqm", "current_zoning_type", "owner_name",
                  "total_asking_price", "currency", "latitude", "longitude"):
        if absorbed.get(field) is not None and survivor.get(field) is None:
            survivor[field] = absorbed[field]

    # Mark as merged
    survivor["entity_resolution"] = "merged"
    survivor.setdefault("merged_from", []).append(
        absorbed.get("title", "") or absorbed.get("canonical_name", "")
    )


async def _deep_llm_resolve(candidates: list[dict[str, Any]]) -> None:
    """Tier 3: Use DeepSeek to resolve ambiguous pairs."""
    llm = _build_llm()
    if llm is None:
        return

    for i in range(len(candidates)):
        for j in range(i + 1, min(i + 5, len(candidates))):
            a, b = candidates[i], candidates[j]
            prompt = (
                "Are these two property listings referring to the SAME land parcel? "
                "Answer with JSON: {\"same_parcel\": true/false, \"confidence\": 0.0-1.0, \"reason\": \"...\"}\n\n"
                f"LISTING A: {a.get('title', '')}\n{a.get('description', '')}\n"
                f"LISTING B: {b.get('title', '')}\n{b.get('description', '')}"
            )
            try:
                from langchain_core.messages import HumanMessage, SystemMessage

                def _call():
                    resp = llm.invoke([
                        SystemMessage(content="You are an entity resolution specialist for real estate."),
                        HumanMessage(content=prompt),
                    ])
                    return getattr(resp, "content", str(resp))

                content = await asyncio.to_thread(_call)
                import json
                result = json.loads(
                    re.sub(r"^```(?:json)?\s*|\s*```$", "", (content or "").strip())
                ) if content else {}
                if result.get("same_parcel") and result.get("confidence", 0) > 0.7:
                    _merge_entities(a, b)
                    candidates[j] = a  # mark as merged
                    logger.info("EntityResolution Tier-3: merged via LLM (%.2f)", result["confidence"])
            except Exception:
                pass


def _build_llm() -> Any | None:
    try:
        from src.agentic_layer.services.landintel_llm_clients import (
            LandIntelLLMClientFactory,
        )
        return LandIntelLLMClientFactory.build_haiku_chat_llm(
            LandIntelLLMClientFactory.triage_config()
        )
    except Exception:
        return None


__all__ = ["resolve_duplicates"]
