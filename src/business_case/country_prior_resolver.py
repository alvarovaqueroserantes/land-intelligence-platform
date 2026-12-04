"""Country-prior ladder for land valuation factors (Spec 2, Tier-1 item 1).

Resolves the per-zoning land economics a valuation needs — the realisable
sale price per m² of built floor area and the construction cost per m² — for
**any** country, gracefully degrading down a three-rung ladder:

    1. country-tier   — an approved country pack
                        (``config/country_packs/<ISO2>.yaml``) carries
                        ``land_economics.sale_price_per_sqm_by_zoning`` and
                        ``construction_cost_per_sqm``. Strongest provenance.
    2. region default — the country's macro-region defaults, used when no
                        country pack exists but the country belongs to a
                        modelled region. Regions are peers (add more over
                        time); NONE is privileged as a "home region".
    3. global default — a neutral, conservative global prior. Always
                        available, so a parcel in a never-seen country still
                        gets a working (indicative) estimate instead of a hard
                        failure — and is NEVER priced off some other region's
                        anchor.

Neutrality invariant: a country that is not in an approved pack and not in a
modelled region resolves at the GLOBAL rung — never off another region's
numbers or label. This is what keeps a Spanish parcel from being valued (or
narrated) with Southeast-Asian economics.

Each rung carries a **confidence weight** in [0, 1] and a **provenance tier**
string so the cockpit can show where the number came from. The resolver never
raises for an unknown country — that is the whole point of the ladder (the
old behaviour silently fell back to a single hard default; this surfaces the
fallback explicitly).

Design note: this resolver is read-only over the country pack's *raw* YAML
(``CountryPack.raw``) — it does not require the typed ``CategoryFactors``
accessor to model land economics, mirroring how ``catalyst_scout`` reads the
``government_portals`` block. New countries therefore only need a YAML pack,
no code change.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any

from src.config.logger import get_logger

logger = get_logger("CountryPriorResolver")


# ── Provenance tiers (ordered strongest → weakest) ──────────────────────────


class PriorTier(str, Enum):
    """Which rung of the prior ladder a valuation factor was resolved at."""

    COUNTRY_PACK = "country_pack"        # approved <ISO2>.yaml land_economics
    REGION_DEFAULT = "region_default"    # macro-region default for the country
    GLOBAL_DEFAULT = "global_default"    # neutral conservative last-resort prior


# Confidence weight attached to each tier. A country-pack number is treated as
# strong; a global default as weak. These multiply the specialist's own tier
# confidence so a well-sourced country beats a global guess.
_TIER_CONFIDENCE: dict[PriorTier, float] = {
    PriorTier.COUNTRY_PACK: 0.90,
    PriorTier.REGION_DEFAULT: 0.65,
    PriorTier.GLOBAL_DEFAULT: 0.35,
}


# ── Region membership (which countries belong to which modelled region) ─────
# Regions are peers — add a new one by adding its ISO2 set + a defaults block
# below. No region is a privileged "home"/fallback; a country outside every
# modelled region resolves at the neutral global rung, not off a region anchor.
_SEASIA_ISO2: frozenset[str] = frozenset(
    {"MY", "SG", "TH", "VN", "ID", "PH", "KH", "LA", "MM", "BN", "TL"}
)


def _region_for(country_iso2: str | None) -> str | None:
    """Map a country to its modelled macro-region key, or None if unknown."""
    iso = (country_iso2 or "").strip().upper()
    if iso in _SEASIA_ISO2:
        return "se_asia"
    return None


# ── Region + global default land economics ──────────────────────────────────
# Sourced from the RAG corpus:
#   • build cost: PeerS 2025 (SG US$3,104/m², MY US$1,354/m²)
#     → data/00_client_inputs/land_valuation/development_appraisal_dcf_sensitivity.md
#   • price/sqm bands: market_intelligence/price_per_sqm_benchmarks_seasia.csv
#     + yields_pricing_and_absorption.md
# The SE-Asia region default is a conservative blended USD/m² figure for the
# SE-Asia region ONLY (the region spans MY-low to SG-high, so the default sits
# toward the lower-mid — same conservative posture as zoning_far_table). It is
# used exclusively for countries in `_SEASIA_ISO2`; it is NOT a global fallback.
# All region/global figures are denominated in USD/m² (FX-neutral broad prior);
# a country pack overrides with its own local-currency numbers at Tier-1.

_SE_ASIA_REGION_ECONOMICS: dict[str, dict[str, float]] = {
    # zoning → { sale_price_per_sqm (USD), construction_cost_per_sqm (USD) }
    "industrial": {"sale_price_per_sqm": 700.0, "construction_cost_per_sqm": 450.0},
    "residential": {"sale_price_per_sqm": 3000.0, "construction_cost_per_sqm": 900.0},
    "commercial": {"sale_price_per_sqm": 4500.0, "construction_cost_per_sqm": 1200.0},
    "agricultural": {"sale_price_per_sqm": 25.0, "construction_cost_per_sqm": 120.0},
    "mixed_use": {"sale_price_per_sqm": 3200.0, "construction_cost_per_sqm": 1000.0},
    "transit_oriented": {"sale_price_per_sqm": 5000.0, "construction_cost_per_sqm": 1300.0},
}

# Global last-resort prior: a neutral, deliberately conservative worldwide floor
# so a never-seen country gets a working (indicative) estimate without inflating
# a GDV — and without borrowing any specific region's numbers. Same shape.
_GLOBAL_DEFAULT_ECONOMICS: dict[str, dict[str, float]] = {
    "industrial": {"sale_price_per_sqm": 500.0, "construction_cost_per_sqm": 400.0},
    "residential": {"sale_price_per_sqm": 1800.0, "construction_cost_per_sqm": 800.0},
    "commercial": {"sale_price_per_sqm": 2800.0, "construction_cost_per_sqm": 1000.0},
    "agricultural": {"sale_price_per_sqm": 15.0, "construction_cost_per_sqm": 100.0},
    "mixed_use": {"sale_price_per_sqm": 2200.0, "construction_cost_per_sqm": 900.0},
    "transit_oriented": {"sale_price_per_sqm": 3500.0, "construction_cost_per_sqm": 1100.0},
}

# Region → its default economics table. Extend with more regions over time.
_REGION_DEFAULT_ECONOMICS: dict[str, dict[str, dict[str, float]]] = {
    "se_asia": _SE_ASIA_REGION_ECONOMICS,
}


# ── Resolved result ─────────────────────────────────────────────────────────


@dataclass(frozen=True)
class ResolvedLandFactors:
    """The land-economics numbers + where they came from, for one zoning key.

    ``sale_price_per_sqm`` / ``construction_cost_per_sqm`` are the realisable
    sale price and build cost of built floor area, in whatever currency the
    resolving rung used (country pack → local currency; region/global → USD).
    ``tier`` + ``confidence_weight`` + ``provenance`` describe the rung used so
    the verdict can surface provenance to the cockpit.
    """

    sale_price_per_sqm: float | None
    construction_cost_per_sqm: float | None
    tier: PriorTier
    confidence_weight: float
    country_iso2: str | None
    zoning_key: str
    currency: str | None = None
    provenance: str = ""
    # The full ordered ladder that was walked (for audit / debugging).
    ladder: tuple[str, ...] = field(default_factory=tuple)

    def to_audit_dict(self) -> dict[str, Any]:
        return {
            "sale_price_per_sqm": self.sale_price_per_sqm,
            "construction_cost_per_sqm": self.construction_cost_per_sqm,
            "prior_tier": self.tier.value,
            "prior_confidence_weight": round(float(self.confidence_weight), 3),
            "country_iso2": self.country_iso2,
            "zoning_key": self.zoning_key,
            "currency": self.currency,
            "provenance": self.provenance,
            "ladder_walked": list(self.ladder),
        }


# ── Country-pack land-economics reader (raw YAML, no hard dependency) ────────


def _country_pack_economics(
    country_iso2: str, zoning_key: str
) -> tuple[float | None, float | None, str | None]:
    """Read ``(sale_price, construction_cost, currency_iso)`` for ``zoning_key``
    from the approved country pack's ``land_economics`` block.

    Returns ``(None, None, None)`` when the country has no approved pack, the
    pack lacks a ``land_economics`` block, or the zoning isn't priced — every
    failure mode is non-fatal (the ladder falls through to the next rung)."""
    try:
        from src.agentic_layer.services.country_pack import load_country_pack

        # Rung 1 reads a *real approved/override* pack only — `allow_bootstrap=False`.
        # Two reasons:
        #  1. Correctness: a PROVISIONAL pack derives its economics from this very
        #     ladder (region/global rungs), so reading them back as rung-1 would
        #     mislabel region-tier numbers as full COUNTRY_PACK confidence and
        #     break the packed > un-packed > global confidence ordering.
        #  2. Termination: bootstrapping here recurses — load_country_pack →
        #     provisional bootstrap → offline economics → resolve_land_factors →
        #     here → … (the mutual recursion that filled the whole stack budget).
        # Un-packed countries correctly fall through to the region/global rungs;
        # the provisional pack is still built elsewhere for discovery metadata.
        pack = load_country_pack(country_iso2, allow_bootstrap=False)
    except Exception:  # noqa: BLE001 — unapproved/missing pack is expected
        return None, None, None

    raw = getattr(pack, "raw", None)
    if not isinstance(raw, dict):
        return None, None, None

    econ = raw.get("land_economics")
    currency = None
    cur_block = raw.get("currency")
    if isinstance(cur_block, dict):
        currency = cur_block.get("iso")
    if not isinstance(econ, dict):
        return None, None, currency

    price_by_zoning = econ.get("sale_price_per_sqm_by_zoning") or {}
    cost_by_zoning = econ.get("construction_cost_per_sqm") or {}
    price = price_by_zoning.get(zoning_key) if isinstance(price_by_zoning, dict) else None
    cost = cost_by_zoning.get(zoning_key) if isinstance(cost_by_zoning, dict) else None

    def _f(v: Any) -> float | None:
        try:
            return float(v) if v is not None else None
        except (TypeError, ValueError):
            return None

    return _f(price), _f(cost), currency


# ── Public resolver ─────────────────────────────────────────────────────────


def resolve_land_factors(
    *,
    country_iso2: str | None,
    zoning_key: str,
) -> ResolvedLandFactors:
    """Resolve the land-economics factors for ``zoning_key`` in
    ``country_iso2`` via the four-rung prior ladder.

    Never raises: an unknown country resolves at the neutral global rung, with
    the tier + confidence weight surfaced so the caller (and the cockpit) can
    see the estimate is a fallback, not a hard default — and never off another
    region's anchor.
    """
    zoning = (zoning_key or "").strip().lower() or "industrial"
    iso = (country_iso2 or "").strip().upper() or None
    ladder: list[str] = []

    # Rung 1 — country pack.
    if iso:
        ladder.append(f"country_pack[{iso}]")
        price, cost, currency = _country_pack_economics(iso, zoning)
        if price is not None or cost is not None:
            return ResolvedLandFactors(
                sale_price_per_sqm=price,
                construction_cost_per_sqm=cost,
                tier=PriorTier.COUNTRY_PACK,
                confidence_weight=_TIER_CONFIDENCE[PriorTier.COUNTRY_PACK],
                country_iso2=iso,
                zoning_key=zoning,
                currency=currency,
                provenance=f"country pack {iso}.yaml land_economics",
                ladder=tuple(ladder),
            )

    # Rung 2 — region default (only when the country maps to a modelled region).
    region = _region_for(iso)
    if region is not None:
        ladder.append(f"region_default[{region}]")
        econ = _REGION_DEFAULT_ECONOMICS.get(region, {}).get(zoning)
        if econ:
            return ResolvedLandFactors(
                sale_price_per_sqm=econ.get("sale_price_per_sqm"),
                construction_cost_per_sqm=econ.get("construction_cost_per_sqm"),
                tier=PriorTier.REGION_DEFAULT,
                confidence_weight=_TIER_CONFIDENCE[PriorTier.REGION_DEFAULT],
                country_iso2=iso,
                zoning_key=zoning,
                currency="USD",
                provenance=f"{region} regional benchmark (indicative, USD/m²)",
                ladder=tuple(ladder),
            )

    # Rung 3 — neutral global default (always available; never a region anchor).
    ladder.append("global_default")
    glob = _GLOBAL_DEFAULT_ECONOMICS.get(zoning) or _GLOBAL_DEFAULT_ECONOMICS["industrial"]
    return ResolvedLandFactors(
        sale_price_per_sqm=glob.get("sale_price_per_sqm"),
        construction_cost_per_sqm=glob.get("construction_cost_per_sqm"),
        tier=PriorTier.GLOBAL_DEFAULT,
        confidence_weight=_TIER_CONFIDENCE[PriorTier.GLOBAL_DEFAULT],
        country_iso2=iso,
        zoning_key=zoning,
        currency="USD",
        provenance="global benchmark (indicative, USD/m²)",
        ladder=tuple(ladder),
    )


__all__ = [
    "PriorTier",
    "ResolvedLandFactors",
    "resolve_land_factors",
]
