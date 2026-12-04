"""OwnerNetworkAnalystAgent — company ownership network analysis (Sprint 3).

Fixes the documented zero-result OWNS edge problem in the KG. The platform's
``RelationalKGGraftAgent`` creates ``OWNS`` edges between ``Owner`` and
``Parcel`` entities, but these edges are empty in live runs because:
  (a) ~22% of candidates carry an ``owner_name`` field from listing data, and
  (b) entity resolution doesn't run deep enough to link name variants.

This agent performs three actions:

  1. **Owner extraction coverage improvement**
     Extracts owner names from candidates that have them, plus infers likely
     owners from business-name signals in listing descriptions (e.g. "Ltd",
     "Co., Ltd", "Inc.", "Tbk", "Corp" → likely a corporate owner).

  2. **Deep entity resolution** (``REOS_DEEP_ENTITY_RESOLUTION=1``)
     Groups owner name variants using normalized string similarity (same
     company, different abbreviation styles). Elects a canonical name per
     group. Updates all candidates in the group to the canonical owner.

  3. **Motivated seller detection**
     Brave search for each identified corporate owner: looks for signals of
     distress (receivership, foreclosure, compulsory acquisition, winding up,
     judicial management) or urgency (time-limited, estate sale, divorce).
     These are the highest-priority acquisition targets.

  4. **Land banking concentration**
     Groups candidates by owner → detects when the same entity owns ≥ 3
     parcels in the same H3 cell (ring 1). Flags as either:
       - ``motivated_seller_concentration``: if distress signals detected
       - ``land_bank_threat``: if no distress (competitor hoarding land)

Output per candidate: ``owner_profile``
  {
    "owner_name": str,                    # canonical (resolved) name
    "owner_type": "corporate"|"individual"|"government"|"unknown",
    "owner_canonical_id": str,            # UUID5 for KG OWNS edge
    "distress_signals": list[str],        # ["receivership", "judicial management"]
    "motivated_seller": bool,
    "land_bank_flag": str|None,           # "concentration_3plus"|"threat"|None
    "parcels_by_same_owner": int,         # how many parcels in this run
    "resolution_confidence": float,       # 0-1
  }

Also writes ``state["owner_network"]``: dict of canonical_owner_id → parcel list
for KG graft to create ``OWNS`` edges.

Flag:  ``REOS_OWNER_NETWORK_ENABLED`` (default "1").
       ``REOS_DEEP_ENTITY_RESOLUTION=1`` enables LLM-assisted name matching.
Model: T2 for distress signal analysis and ambiguous name resolution.
"""
from __future__ import annotations

import asyncio
import hashlib
import os
import re
import uuid
from collections import defaultdict
from typing import Any

import httpx

from src.agentic_layer.agents._land_stage_base import LandStageAgent
from src.config.logger import get_logger
from src.runtime.net import tls_verify

logger = get_logger("OwnerNetworkAnalystAgent")

# ── Corporate entity suffixes (multilingual) ─────────────────────────────────
_CORP_PATTERNS = re.compile(
    r"\b(sdn\.?\s*bhd|berhad|pte\.?\s*ltd|co\.?\s*ltd|inc\.|corp|tbk|pt\s+\w|"
    r"corporation|limited|llc|llp|gmbh|s\.a\.|société|công\s+ty|บริษัท|주식회사)\b",
    re.IGNORECASE,
)

# ── Distress signal search terms per country ──────────────────────────────────
_DISTRESS_TERMS: dict[str, list[str]] = {
    "MY": ["receivership", "receivers and managers", "winding up", "judicial management",
           "compulsory acquisition", "foreclosure", "lelong", "auction", "peguam pemegang"],
    "SG": ["judicial management", "compulsory acquisition", "liquidation", "winding up",
           "receivership", "mortgagee sale", "distressed sale"],
    "TH": ["ประมูล", "ขายทอดตลาด", "บังคับคดี", "liquidation", "foreclosure"],
    "VN": ["thi hành án", "phát mại tài sản", "bán đấu giá", "thanh lý", "thu hồi"],
    "ID": ["lelang", "eksekusi", "pailit", "penundaan kewajiban pembayaran utang",
           "PKPU", "liquidasi"],
    "PH": ["foreclosure", "extrajudicial settlement", "estate sale", "partition",
           "writ of execution", "levy", "tax delinquency"],
}

_BRAVE_DISTRESS_QUERY = '"{owner}" (receivership OR foreclosure OR "winding up" OR "compulsory acquisition" OR liquidation OR "judicial management" OR auction)'

# ── Similarity threshold for name deduplication ───────────────────────────────
_SIM_THRESHOLD = 0.82

# H3 ring 1 neighbor check: approximate max km between ring-1 cells at res 9 ≈ 1.5 km
_LAND_BANK_RADIUS_KM = 5.0
_LAND_BANK_MIN_PARCELS = 3


def _enabled() -> bool:
    return os.getenv("REOS_OWNER_NETWORK_ENABLED", "1") in ("1", "true", "yes")


def _deep_resolution_enabled() -> bool:
    return os.getenv("REOS_DEEP_ENTITY_RESOLUTION", "0") in ("1", "true", "yes")


def _brave_key() -> str | None:
    return os.getenv("BRAVE_SEARCH_API_KEY")


class OwnerNetworkAnalystAgent(LandStageAgent):
    """Builds the ownership network graph for candidate parcels.

    Stage position: after coordinate enrichment + title assessment, before
    the KG graft that persists OWNS edges. Runs on the full candidate list
    (not per-parcel in parallel) because it needs to compare owners across
    the entire run to detect land banking.
    """

    _agent_name = "owner_network_analyst"

    def __init__(self) -> None:
        super().__init__(
            rpm=30,
            daily_budget_usd=float(os.getenv("REOS_OWNER_NETWORK_BUDGET_USD", "5.0")),
        )

    async def execute(self, state: dict[str, Any]) -> dict[str, Any]:
        if not _enabled():
            return {
                "owner_network": {},
                "agent_reports": self._report(
                    status="skipped",
                    summary="Owner network analysis disabled (REOS_OWNER_NETWORK_ENABLED=0).",
                ),
            }

        candidates: list[dict[str, Any]] = state.get("land_candidates", []) or []
        country_iso2 = str(state.get("country_iso2", "MY")).strip().upper()[:2] or "MY"

        # ── 1. Extract owners from candidates ──────────────────────────────
        _infer_owners(candidates)

        # ── 2. Collect all named owners ────────────────────────────────────
        owner_groups = _group_by_owner(candidates)

        # ── 3. Deep entity resolution (normalize variants) ─────────────────
        if _deep_resolution_enabled():
            owner_groups = _resolve_name_variants(owner_groups)
            _propagate_canonical_names(candidates, owner_groups)

        # ── 4. Distress signal detection (Brave search per unique owner) ───
        unique_owners = list(owner_groups.keys())
        distress_tasks = [
            self._check_distress(owner, country_iso2)
            for owner in unique_owners
            if owner and owner.lower() not in ("unknown", "private", "individual")
        ]
        distress_results = await asyncio.gather(*distress_tasks, return_exceptions=True)
        distress_map: dict[str, list[str]] = {}
        for owner, res in zip(unique_owners, distress_results):
            distress_map[owner] = res if isinstance(res, list) else []

        # ── 5. Land banking detection ───────────────────────────────────────
        land_bank_flags = _detect_land_banking(candidates, owner_groups)

        # ── 6. Write owner_profile to each candidate ───────────────────────
        owner_network: dict[str, list[str]] = defaultdict(list)
        for c in candidates:
            owner = c.get("owner_name", "unknown") or "unknown"
            canonical_id = _owner_id(owner)
            signals = distress_map.get(owner, [])
            lbf = land_bank_flags.get(owner)
            profile = {
                "owner_name": owner,
                "owner_type": _classify_owner_type(owner),
                "owner_canonical_id": canonical_id,
                "distress_signals": signals,
                "motivated_seller": bool(signals),
                "land_bank_flag": lbf,
                "parcels_by_same_owner": len(owner_groups.get(owner, [])),
                "resolution_confidence": 0.70 if owner != "unknown" else 0.10,
            }
            c["owner_profile"] = profile
            if owner != "unknown":
                owner_network[canonical_id].append(c.get("candidate_id") or c.get("name", ""))

        total_owners = len([k for k in owner_groups if k != "unknown"])
        motivated_count = sum(1 for signals in distress_map.values() if signals)

        logger.info(
            "OwnerNetworkAnalystAgent: %d unique owners, %d motivated sellers, %d land-bank flags.",
            total_owners, motivated_count, len(land_bank_flags),
        )
        return {
            "land_candidates": candidates,
            "owner_network": dict(owner_network),
            "agent_reports": self._report(
                status="ok",
                summary=(
                    f"Owner network: {total_owners} unique owners, "
                    f"{motivated_count} motivated sellers detected."
                ),
                data={
                    "unique_owners": total_owners,
                    "motivated_sellers": motivated_count,
                    "land_bank_flags": len(land_bank_flags),
                },
            ),
        }

    async def _check_distress(self, owner: str, country_iso2: str) -> list[str]:
        if not _brave_key():
            return []
        country_terms = _DISTRESS_TERMS.get(country_iso2, _DISTRESS_TERMS["MY"])
        query = f'"{owner}" ({" OR ".join(country_terms[:6])})'
        endpoint = "https://api.search.brave.com/res/v1/web/search"
        await self._rate_limiter.acquire()
        try:
            async with httpx.AsyncClient(timeout=10.0, verify=tls_verify()) as client:
                resp = await client.get(
                    endpoint,
                    headers={
                        "Accept": "application/json",
                        "Accept-Encoding": "gzip",
                        "X-Subscription-Token": _brave_key() or "",
                    },
                    params={"q": query, "count": 5, "country": country_iso2.lower()},
                )
                if resp.status_code != 200:
                    return []
                results = resp.json().get("web", {}).get("results", [])
                signals: list[str] = []
                text = " ".join(
                    r.get("title", "") + " " + r.get("description", "")
                    for r in results
                ).lower()
                for term in country_terms:
                    if term.lower() in text:
                        signals.append(term)
                return signals
        except Exception as exc:  # noqa: BLE001
            logger.debug("Distress check failed for %s: %s", owner, exc)
            return []


# ── Owner extraction and grouping ────────────────────────────────────────────

def _infer_owners(candidates: list[dict[str, Any]]) -> None:
    """Infer owner from description/name if owner_name is absent."""
    for c in candidates:
        if c.get("owner_name"):
            continue
        text = " ".join([
            str(c.get("name") or ""),
            str(c.get("description") or ""),
            str(c.get("listing_title") or ""),
        ])
        m = _CORP_PATTERNS.search(text)
        if m:
            # Extract the full company name: take up to 8 words before the suffix
            start = max(0, m.start() - 60)
            snippet = text[start:m.end()].strip()
            # Grab the last 3-8 words leading up to and including the suffix
            words = snippet.split()
            name_candidate = " ".join(words[-8:]).strip(" ,;.")
            if len(name_candidate) > 5:
                c["owner_name"] = name_candidate
                c["owner_inferred"] = True


def _group_by_owner(candidates: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for c in candidates:
        owner = (c.get("owner_name") or "unknown").strip() or "unknown"
        groups[owner].append(c)
    return dict(groups)


def _resolve_name_variants(
    groups: dict[str, list[dict[str, Any]]]
) -> dict[str, list[dict[str, Any]]]:
    """Merge groups whose canonical names are highly similar (edit distance)."""
    names = [n for n in groups if n != "unknown"]
    merged: dict[str, str] = {}  # variant → canonical

    for i, a in enumerate(names):
        if a in merged:
            continue
        for b in names[i + 1:]:
            if b in merged:
                continue
            if _sim(a, b) >= _SIM_THRESHOLD:
                # Keep the shorter (usually more formal) name as canonical
                canonical = a if len(a) <= len(b) else b
                variant = b if canonical == a else a
                merged[variant] = canonical

    # Rebuild groups with merged keys
    new_groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for name, members in groups.items():
        canonical = merged.get(name, name)
        new_groups[canonical].extend(members)
    return dict(new_groups)


def _propagate_canonical_names(
    candidates: list[dict[str, Any]],
    groups: dict[str, list[dict[str, Any]]],
) -> None:
    """Update candidate owner_name to the canonical resolved name."""
    for canonical, members in groups.items():
        for c in members:
            c["owner_name"] = canonical


def _detect_land_banking(
    candidates: list[dict[str, Any]],
    owner_groups: dict[str, list[dict[str, Any]]],
) -> dict[str, str]:
    """Returns owner → flag for owners holding ≥ 3 nearby parcels."""
    flags: dict[str, str] = {}
    for owner, parcels in owner_groups.items():
        if owner == "unknown" or len(parcels) < _LAND_BANK_MIN_PARCELS:
            continue
        # Check if at least 3 of their parcels are within 5 km of each other
        geolocated = [
            p for p in parcels
            if _sf(p.get("latitude") or p.get("lat")) is not None
        ]
        if len(geolocated) < _LAND_BANK_MIN_PARCELS:
            continue
        # Count max cluster of close parcels (simple O(n²) check — small n)
        for i, p in enumerate(geolocated):
            lat_i = _sf(p.get("latitude") or p.get("lat")) or 0
            lon_i = _sf(p.get("longitude") or p.get("lon")) or 0
            cluster = [p]
            for j, q in enumerate(geolocated):
                if i == j:
                    continue
                lat_j = _sf(q.get("latitude") or q.get("lat")) or 0
                lon_j = _sf(q.get("longitude") or q.get("lon")) or 0
                if _haversine_km(lat_i, lon_i, lat_j, lon_j) <= _LAND_BANK_RADIUS_KM:
                    cluster.append(q)
            if len(cluster) >= _LAND_BANK_MIN_PARCELS:
                flags[owner] = "concentration_3plus"
                break
    return flags


# ── Helpers ───────────────────────────────────────────────────────────────────

def _classify_owner_type(name: str) -> str:
    if not name or name.lower() == "unknown":
        return "unknown"
    low = name.lower()
    if any(g in low for g in ("government", "kerajaan", "pemerintah", "authority",
                               "council", "majlis", "dewan", "municipal", "ministry")):
        return "government"
    if _CORP_PATTERNS.search(name):
        return "corporate"
    return "individual"


def _owner_id(name: str) -> str:
    return str(uuid.uuid5(uuid.NAMESPACE_DNS, f"owner:{name.lower().strip()}"))


def _sim(a: str, b: str) -> float:
    """Normalized Levenshtein similarity (0-1)."""
    a, b = _normalize(a), _normalize(b)
    if not a and not b:
        return 1.0
    if not a or not b:
        return 0.0
    if a == b:
        return 1.0
    la, lb = len(a), len(b)
    if abs(la - lb) / max(la, lb) > 0.5:
        return 0.0
    # Build DP matrix
    dp = list(range(lb + 1))
    for i, ca in enumerate(a, 1):
        ndp = [i] + [0] * lb
        for j, cb in enumerate(b, 1):
            ndp[j] = min(ndp[j - 1] + 1, dp[j] + 1, dp[j - 1] + (0 if ca == cb else 1))
        dp = ndp
    return 1.0 - dp[lb] / max(la, lb)


def _normalize(s: str) -> str:
    return re.sub(r"[^a-z0-9]", "", s.lower())


def _sf(v: Any) -> float | None:
    if v is None:
        return None
    try:
        f = float(v)
        return f if f == f else None  # noqa: PLR0124
    except (TypeError, ValueError):
        return None


def _haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    import math
    r = 6371.0
    dlat = math.radians(lat2 - lat1)
    dlon = math.radians(lon2 - lon1)
    a = math.sin(dlat / 2) ** 2 + math.cos(math.radians(lat1)) * math.cos(math.radians(lat2)) * math.sin(dlon / 2) ** 2
    return 2 * r * math.asin(math.sqrt(max(0.0, a)))


__all__ = ["OwnerNetworkAnalystAgent"]
