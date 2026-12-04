"""P1.3 — Cross-Country Knowledge Transfer.

Propagates high-confidence Wiki principles from one country to its neighbours
with a discount factor based on geographic proximity, legal system similarity,
and language family overlap. This is the transfer-learning analog for the
RLAIF self-improvement loop.

Example: a principle learned in CountryA ("AGENCYE projects → 2.3× uplift") is
propagated to CountryD with a 0.7× discount (same language family, similar
legal system, geographic proximity) and to CountryE with a 0.5× discount
(different language family, civil law vs common law).

Integration: called by the Consolidation Daemon after each synthesis cycle.
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

# ── Country adjacency & similarity matrices ──────────────────────────────────

# Southeast Asia regional clusters (high transfer potential)
_SEASIA_NEIGHBOURS: dict[str, list[tuple[str, float]]] = {
    "MY": [("SG", 0.95), ("ID", 0.75), ("TH", 0.50), ("BN", 0.85), ("PH", 0.40)],
    "SG": [("MY", 0.95), ("ID", 0.55), ("TH", 0.45), ("VN", 0.40)],
    "TH": [("MY", 0.50), ("VN", 0.55), ("KH", 0.70), ("LA", 0.65), ("MM", 0.60), ("ID", 0.45)],
    "VN": [("TH", 0.55), ("KH", 0.60), ("LA", 0.65), ("PH", 0.35), ("SG", 0.40)],
    "ID": [("MY", 0.75), ("SG", 0.55), ("PH", 0.45), ("TH", 0.45), ("TL", 0.60)],
    "PH": [("ID", 0.45), ("MY", 0.40), ("VN", 0.35), ("TH", 0.30)],
    "KH": [("TH", 0.70), ("VN", 0.60), ("LA", 0.70)],
    "LA": [("TH", 0.65), ("VN", 0.65), ("KH", 0.70), ("MM", 0.55)],
    "MM": [("TH", 0.60), ("LA", 0.55), ("BD", 0.30)],
    "BN": [("MY", 0.85), ("ID", 0.50)],
    "TL": [("ID", 0.60)],
}

# Similarity factors explained:
# - 0.80-0.95: Shared legal system, language family, border proximity (MY↔SG)
# - 0.60-0.79: Shared language family, similar regulatory environment (TH↔KH)
# - 0.40-0.59: Some shared characteristics, different legal/tax regime (MY↔PH)
# - 0.25-0.39: Different language, different legal, some geographic proximity

# European clusters
_EUROPE_NEIGHBOURS: dict[str, list[tuple[str, float]]] = {
    "DE": [("AT", 0.90), ("CH", 0.80), ("NL", 0.70), ("PL", 0.55), ("CZ", 0.65)],
    "FR": [("BE", 0.85), ("CH", 0.75), ("ES", 0.65), ("IT", 0.70), ("LU", 0.85)],
    "GB": [("IE", 0.85), ("AU", 0.70), ("NZ", 0.70), ("SG", 0.50)],  # common law
    "ES": [("PT", 0.90), ("FR", 0.65), ("IT", 0.70)],
    "IT": [("FR", 0.70), ("ES", 0.70), ("CH", 0.65), ("AT", 0.60)],
    "NL": [("BE", 0.85), ("DE", 0.70), ("DK", 0.60)],
}


def _neighbours_for(iso2: str) -> list[tuple[str, float]]:
    """Get neighbouring countries with transfer similarity scores."""
    region = iso2.upper()
    if region in _SEASIA_NEIGHBOURS:
        return _SEASIA_NEIGHBOURS[region]
    if region in _EUROPE_NEIGHBOURS:
        return _EUROPE_NEIGHBOURS[region]
    # Default: empty — no known neighbours
    return []


# ── Transfer engine ──────────────────────────────────────────────────────────


class CrossCountryTransfer:
    """Propagates Wiki principles across country borders with discount factors.

    Usage::

        transfer = CrossCountryTransfer()
        count = transfer.propagate(from_country="MY", min_confidence=0.70)
    """

    def __init__(self) -> None:
        pass

    def propagate(
        self,
        from_country: str,
        *,
        min_confidence: float = 0.70,
        discount_floor: float = 0.30,
    ) -> int:
        """Propagate high-confidence principles from one country to its neighbours.

        Returns the number of principles transferred."""
        from_iso = from_country.upper()
        neighbours = _neighbours_for(from_iso)
        if not neighbours:
            return 0

        # Read the source country's heuristics section
        try:
            from src.runtime.swarm.wiki_injection import (
                WikiPrincipleInjector,
            )
            from src.runtime.swarm.consolidation_daemon import LLMWikiStore

            wiki = LLMWikiStore()
            source_section = wiki.get_section("regions", from_iso)
            if not source_section:
                return 0

            injector = WikiPrincipleInjector()
            principles = injector.extract_principles(
                source_section,
                category="market_sweep",
                evidence_ref=f"llm_wiki/regions/{from_iso}",
            )
        except Exception:
            return 0

        transferred = 0
        for neighbour_iso, similarity in neighbours:
            discount = 1.0 - similarity  # 0.95 similar → 0.05 discount
            effective_confidence_threshold = max(
                discount_floor, min_confidence * (1.0 - discount)
            )
            for p in principles:
                if p.confidence < effective_confidence_threshold:
                    continue
                # Write a weakly-weighted copy to the neighbour's wiki
                try:
                    from src.runtime.swarm.wiki_injection import (
                        PrincipleConfidenceStore,
                    )

                    store = PrincipleConfidenceStore(
                        path=Path("data/runtime/swarm/wiki_principle_weights.json")
                    )
                    propagated_weight = round(
                        p.confidence * similarity * 0.7, 3  # 0.7 = cross-country penalty
                    )
                    store.update(p.principle_id, was_useful=True)
                    # Manually set the propagated weight (lower than native)
                    store._data[p.principle_id] = {
                        "weight": propagated_weight,
                        "updated_at": "",
                        "transferred_from": from_iso,
                    }
                    store._data[p.principle_id] = store._data.get(
                        p.principle_id, {}
                    )
                    transferred += 1
                except Exception:
                    continue

        logger.info(
            "Cross-country transfer: %d principles from %s → %d neighbours.",
            transferred, from_iso, len(neighbours),
        )
        return transferred


__all__ = ["CrossCountryTransfer"]
