"""LandValuationSpecialist — the valuation brain for the Platform LandIntel swarm.

A single generic specialist parameterised by ``asset_class`` that produces
a land valuation verdict per candidate parcel.

Primary interface: ``estimate_land_value(candidate, ...) -> LandValuationVerdict``

Estimation ladder (provenance tiers):

1. **Web-evidence cited** — explicit price/area in evidence snippets
2. **Scaled estimate** — corpus ``valuation_factors``, clamped to ``price_bounds``
3. **No info** — LLM rubric path stays in control
"""
from __future__ import annotations

import logging
import re
from typing import Any

logger = logging.getLogger(__name__)

from src.agentic_layer.specialists._base import (
    SpecialistAgent,
    ValuationTier,
    LandValuationVerdict,
)
from src.business_case.country_prior_resolver import (
    PriorTier,
    ResolvedLandFactors,
    resolve_land_factors,
)

# ── Per-asset-class value-driver policy (Spec 2, Tier-1 item 3) ──────────────
# One generic specialist class, but each asset class has different value
# drivers: transit-oriented land lives or dies on catalyst proximity;
# agricultural land's upside is a rezoning play; commercial land carries
# absorption/build-cost risk. The policy table tilts the deterministic
# investment score's weighting per asset class without forking the class.
#
# Each policy carries:
#   • zoning_key            — the config/zoning_far_table.yaml + country-pack
#                             land_economics key for this asset class.
#   • catalyst_weight       — how much catalyst (transit/port/SEZ) proximity
#                             drives value here (0..1).
#   • rezoning_weight       — how much a rezoning play drives value here.
#   • magnitude_weight      — how much raw GDV magnitude drives the score.
#   • tier_weight           — how much the resolution-tier prior drives it.
# (weights are blended + renormalised, so they need not sum to 1.)


class _AssetClassPolicy:
    __slots__ = (
        "zoning_key",
        "catalyst_weight",
        "rezoning_weight",
        "magnitude_weight",
        "tier_weight",
    )

    def __init__(
        self,
        *,
        zoning_key: str,
        catalyst_weight: float = 0.0,
        rezoning_weight: float = 0.0,
        magnitude_weight: float = 0.4,
        tier_weight: float = 0.6,
    ) -> None:
        self.zoning_key = zoning_key
        self.catalyst_weight = catalyst_weight
        self.rezoning_weight = rezoning_weight
        self.magnitude_weight = magnitude_weight
        self.tier_weight = tier_weight


# transit_oriented weights catalyst-proximity heavily; agricultural weights
# rezoning_probability; commercial leans on magnitude (big GDV, big risk);
# residential/mixed sit in the middle. Defaults cover any A3-generated class.
_ASSET_CLASS_POLICIES: dict[str, _AssetClassPolicy] = {
    "industrial_land": _AssetClassPolicy(
        zoning_key="industrial", catalyst_weight=0.30, magnitude_weight=0.35, tier_weight=0.35
    ),
    "residential_land": _AssetClassPolicy(
        zoning_key="residential", rezoning_weight=0.15, magnitude_weight=0.40, tier_weight=0.45
    ),
    "commercial_land": _AssetClassPolicy(
        zoning_key="commercial", catalyst_weight=0.15, magnitude_weight=0.50, tier_weight=0.35
    ),
    "agricultural_land": _AssetClassPolicy(
        zoning_key="agricultural", rezoning_weight=0.50, magnitude_weight=0.15, tier_weight=0.35
    ),
    "mixed_development_land": _AssetClassPolicy(
        zoning_key="mixed_use", catalyst_weight=0.15, rezoning_weight=0.15, magnitude_weight=0.35, tier_weight=0.35
    ),
    "transit_oriented_land": _AssetClassPolicy(
        zoning_key="transit_oriented", catalyst_weight=0.55, magnitude_weight=0.20, tier_weight=0.25
    ),
}

# P1.4 — Per-country adaptive policy weights. Markets with strong, transparent
# governance weight rezoning and catalyst more heavily. Only countries with a
# positive, evidenced governance signal receive a bonus; everyone else uses the
# NEUTRAL default (no bonus, no penalty) — an unmodelled country is never assumed
# "opaque" and never silently down-scored. Extend this table with a country's own
# governance signal to move it off neutral (never assume it from the region).
_COUNTRY_POLICY_MODIFIERS: dict[str, dict[str, float]] = {
    # Strong rule of law, transparent markets (evidenced bonus)
    "SG": {"catalyst_mult": 1.3, "rezoning_mult": 0.7, "confidence_bonus": 0.10},
    "GB": {"catalyst_mult": 1.2, "rezoning_mult": 0.8, "confidence_bonus": 0.08},
    "AU": {"catalyst_mult": 1.2, "rezoning_mult": 0.8, "confidence_bonus": 0.08},
    "DE": {"catalyst_mult": 1.1, "rezoning_mult": 0.9, "confidence_bonus": 0.05},
    # Neutral: no assumption for/against a country we have no governance signal on.
    "default": {"catalyst_mult": 1.0, "rezoning_mult": 1.0, "confidence_bonus": 0.00},
}


def _country_policy_modifier(iso2: str | None) -> dict[str, float]:
    """Return the per-country policy modifier dict for adaptive specialist weights."""
    if iso2 is None:
        return _COUNTRY_POLICY_MODIFIERS["default"]
    return _COUNTRY_POLICY_MODIFIERS.get(iso2.upper(), _COUNTRY_POLICY_MODIFIERS["default"])


_DEFAULT_POLICY = _AssetClassPolicy(zoning_key="industrial")


def _policy_for(asset_class: str) -> _AssetClassPolicy:
    return _ASSET_CLASS_POLICIES.get(asset_class, _DEFAULT_POLICY)

# ── Land-evidence regex scanning ─────────────────────────────────────────────

# "5,000 sqm", "5000 m2", "2.5 acres", "1.2 hectares", "3 ha" → area in m².
_AREA_REGEX = re.compile(
    r"""
    (?P<value>\d{1,3}(?:[,\d]{0,9})?(?:\.\d+)?)        # 1 — 999,999,999.99
    \s*
    (?P<unit>sq\s?m|sqm|m2|m²|square\smet(?:re|er)s?|
             acres?|hectares?|ha)\b
    """,
    re.IGNORECASE | re.VERBOSE,
)

# "RM 1,200 per sqm", "$850/m2", "price per sqm 1,500" → price per m².
_PRICE_PER_SQM_REGEX = re.compile(
    r"""
    (?:(?:rm|myr|usd|sgd|idr|thb|vnd|php|\$|€|£)\s*)?   # optional currency
    (?P<value>\d{1,3}(?:[,\d]{0,9})?(?:\.\d+)?)
    \s*
    (?:per\s*|/)\s*
    (?:sq\s?m|sqm|m2|m²|square\smet(?:re|er)s?)\b
    """,
    re.IGNORECASE | re.VERBOSE,
)

# Area-unit → square-metre multiplier.
_AREA_UNIT_TO_SQM = {
    "sqm": 1.0,
    "sq m": 1.0,
    "m2": 1.0,
    "m²": 1.0,
    "square metre": 1.0,
    "square metres": 1.0,
    "square meter": 1.0,
    "square meters": 1.0,
    "acre": 4046.86,
    "acres": 4046.86,
    "hectare": 10_000.0,
    "hectares": 10_000.0,
    "ha": 10_000.0,
}


def _coerce_positive(value: Any) -> float | None:
    """Parse a candidate's numeric economic field to a positive float, else None."""
    try:
        f = float(value)
    except (TypeError, ValueError):
        return None
    return f if f > 0 else None


def _scan_evidence_for_land_signals(
    evidence_items: list[dict[str, Any]] | None,
) -> tuple[float | None, float | None, str | None]:
    """Tier-1 regex scan over evidence snippets.

    Returns ``(area_sqm, price_per_sqm, citation)`` — either may be None when
    the corresponding signal isn't present in any snippet. ``citation`` points
    at the first snippet that contributed a signal."""
    if not evidence_items:
        return None, None, None
    area_sqm: float | None = None
    price_per_sqm: float | None = None
    citation: str | None = None

    def _first_citation(item: dict[str, Any], snippet: str) -> str:
        return (
            str(item.get("url") or "").strip()
            or f"evidence[{item.get('source', '?')}]:{snippet[:120]}"
        )

    for item in evidence_items:
        snippet = str(item.get("snippet") or "")
        if not snippet:
            continue
        if price_per_sqm is None:
            pm = _PRICE_PER_SQM_REGEX.search(snippet)
            if pm:
                try:
                    price_per_sqm = float(pm.group("value").replace(",", ""))
                    citation = citation or _first_citation(item, snippet)
                except ValueError:
                    pass
        if area_sqm is None:
            am = _AREA_REGEX.search(snippet)
            if am:
                try:
                    value = float(am.group("value").replace(",", ""))
                    unit = am.group("unit").lower().replace("  ", " ")
                    mult = _AREA_UNIT_TO_SQM.get(unit)
                    if mult is not None:
                        area_sqm = value * mult
                        citation = citation or _first_citation(item, snippet)
                except ValueError:
                    pass
        if area_sqm is not None and price_per_sqm is not None:
            break
    return area_sqm, price_per_sqm, citation


class LandValuationSpecialist(SpecialistAgent):
    """A config-driven valuation specialist bound to one land asset class.

    The corpus pack for the asset class carries a ``valuation_factors`` block
    (typical ``price_per_sqm``, ``permitted_far``, representative ``area_sqm``,
    ``confidence_floor``) and a ``price_bounds`` block (``gdv_min`` / ``gdv_max``
    for the verdict's scalar clamp). Both are read through the base helpers,
    overridden below to look up the land block names.
    """

    def __init__(self, asset_class: str) -> None:
        self.optimizer_category = asset_class.strip().lower()
        self._policy = _policy_for(self.optimizer_category)

    # ── corpus block accessors (land block names) ────────────────────────────

    def _factor_block(self) -> dict[str, Any]:
        return self._load_corpus_block().get("valuation_factors") or {}

    def _constitutional_bound_block(self) -> dict[str, Any]:
        return self._load_corpus_block().get("price_bounds") or {}

    def _constitutional_clamp(self, value: float) -> tuple[float, list[str]]:
        """Clamp a GDV estimate to the asset class's ``price_bounds`` band
        (``gdv_min`` / ``gdv_max``). Returns ``(clamped, warnings)``."""
        block = self._constitutional_bound_block()
        warnings: list[str] = []
        clamped = float(value)
        lo = block.get("gdv_min")
        hi = block.get("gdv_max")
        if lo is not None and clamped < float(lo):
            warnings.append(f"specialist_clamp_floor: {clamped:.0f} → {float(lo):.0f}")
            clamped = float(lo)
        if hi is not None and clamped > float(hi):
            warnings.append(f"specialist_clamp_ceiling: {clamped:.0f} → {float(hi):.0f}")
            clamped = float(hi)
        return clamped, warnings

    # ── country-prior ladder (Spec 2, Tier-1 item 1) ─────────────────────────

    @staticmethod
    def _candidate_country(candidate: dict[str, Any]) -> str | None:
        """Best-effort ISO-2 country from the candidate listing. The land
        agent stamps ``country_iso2`` / ``country`` onto every listing."""
        raw = (
            str(candidate.get("country_iso2") or candidate.get("country") or "")
            .strip()
            .upper()
        )
        return raw[:2] or None

    def _resolve_country_factors(self, candidate: dict[str, Any]) -> ResolvedLandFactors:
        """Walk the country-prior ladder for this asset class's zoning key.

        Always returns a result (the ladder is total) tagged with the rung it
        resolved at, its confidence weight, and a provenance string."""
        return resolve_land_factors(
            country_iso2=self._candidate_country(candidate),
            zoning_key=self._policy.zoning_key,
        )

    # ── investment score (per-asset-class policy + country-tier aware) ───────

    def _investment_score(
        self,
        *,
        gdv: float,
        factors: dict[str, Any],
        tier: ValuationTier,
        candidate: dict[str, Any],
        country_confidence: float = 1.0,
    ) -> float:
        """Quality score in [0, 1] — the parcel's land-relevance score.

        Blends a tier-confidence prior, normalised GDV magnitude, and the
        per-asset-class value drivers (catalyst proximity, rezoning upside)
        read off the candidate, weighted by this asset class's policy. The
        country-prior confidence weight scales the whole score down when the
        land economics came from a weak ladder rung (region/global default)
        rather than a country pack. Deterministic + bounded."""
        policy = self._policy
        tier_prior = {
            ValuationTier.WEB_EVIDENCE_CITED: 0.85,
            ValuationTier.SCALED_ESTIMATE: float(factors.get("confidence_floor", 0.45)),
        }.get(tier, 0.30)
        hi = float(factors.get("gdv_reference", 0.0) or 0.0)
        magnitude = min(1.0, gdv / hi) if hi > 0 else 0.5

        catalyst = max(0.0, min(1.0, float(candidate.get("catalyst_proximity", 0.0) or 0.0)))
        rezoning = max(0.0, min(1.0, float(candidate.get("rezoning_probability", 0.0) or 0.0)))

        # Blend the components by the asset-class policy weights, renormalised.
        components = (
            (policy.tier_weight, tier_prior),
            (policy.magnitude_weight, magnitude),
            (policy.catalyst_weight, catalyst),
            (policy.rezoning_weight, rezoning),
        )
        total_w = sum(w for w, _ in components) or 1.0
        blended = sum(w * v for w, v in components) / total_w
        # Scale by how trustworthy the country land economics were.
        scaled = blended * max(0.30, min(1.0, float(country_confidence)))
        # P1.4 — per-country adaptive modifier: transparent markets get a
        # confidence bonus; opaque markets get a slight penalty.
        country_iso = str(candidate.get("country_iso2", "") or "").upper()
        modifier = _country_policy_modifier(country_iso if country_iso else None)
        scaled *= (1.0 + modifier.get("confidence_bonus", 0.0))
        return round(min(1.0, scaled), 3)

    def _explain_investment_score(
        self,
        *,
        gdv: float,
        factors: dict[str, Any],
        tier: ValuationTier,
        candidate: dict[str, Any],
        country_confidence: float = 1.0,
        final_score: float | None = None,
    ) -> str:
        """Generate a human-readable explanation of the investment score.

        Returns a feature-attribution string like:
        "Scored 72%: catalyst proximity (+15), zoning industrial (+20),
         slope <5% (+10), GDV magnitude (+12), flood risk medium (-8),
         country confidence 0.85 (+3) → overall 72/100"
        """
        parts: list[tuple[str, str, float]] = []  # (label, sign, contribution)
        policy = self._policy
        tier_prior = {
            ValuationTier.WEB_EVIDENCE_CITED: 0.85,
            ValuationTier.SCALED_ESTIMATE: float(factors.get("confidence_floor", 0.45)),
        }.get(tier, 0.30)

        # Tier contribution
        tier_label = {
            ValuationTier.WEB_EVIDENCE_CITED: "market-evidenced pricing",
            ValuationTier.SCALED_ESTIMATE: "benchmark-based estimate",
        }.get(tier, "limited pricing evidence")
        parts.append((f"data quality ({tier_label})",
                      "+" if tier_prior >= 0.5 else "±",
                      round(policy.tier_weight * tier_prior * 100, 1)))

        # GDV magnitude
        hi = float(factors.get("gdv_reference", 0.0) or 0.0)
        magnitude = min(1.0, gdv / hi) if hi > 0 else 0.5
        parts.append(("GDV magnitude",
                      "+" if magnitude >= 0.5 else "±",
                      round(policy.magnitude_weight * magnitude * 100, 1)))

        # Catalyst proximity
        catalyst = max(0.0, min(1.0, float(candidate.get("catalyst_proximity", 0.0) or 0.0)))
        if catalyst > 0:
            parts.append(("catalyst proximity",
                          "+" if catalyst >= 0.4 else "±",
                          round(policy.catalyst_weight * catalyst * 100, 1)))

        # Rezoning
        rezoning = max(0.0, min(1.0, float(candidate.get("rezoning_probability", 0.0) or 0.0)))
        if rezoning > 0:
            parts.append(("rezoning upside",
                          "+" if rezoning >= 0.4 else "±",
                          round(policy.rezoning_weight * rezoning * 100, 1)))

        # Terrain / flood risk
        slope = float(candidate.get("terrain_slope_pct", 0) or 0)
        flood = str(candidate.get("flood_risk_rating", "") or "").lower()
        if slope > 15:
            parts.append(("steep slope", "-", round(slope * 0.5, 1)))
        elif slope <= 5:
            parts.append(("flat terrain", "+", 5.0))
        if "high" in flood or "severe" in flood:
            parts.append(("flood risk", "-", 8.0))
        elif "low" in flood:
            parts.append(("low flood risk", "+", 3.0))

        # Country confidence
        modifier = _country_policy_modifier(
            str(candidate.get("country_iso2", "") or "").upper() or None
        )
        conf_bonus = modifier.get("confidence_bonus", 0.0)
        if abs(conf_bonus) > 0.01:
            parts.append(("market governance strength",
                          "+" if conf_bonus > 0 else "",
                          round(conf_bonus * 100, 1)))

        # Build explanation string
        total = sum(float(v) for _, _, v in parts)
        explanation = f"Scored {round(final_score * 100) if final_score else round(total)}%: "
        explanation += " | ".join(
            f"{label} ({sign}{abs(contrib):.0f})" if sign else f"{label} ({contrib:+.0f})"
            for label, sign, contrib in parts
        )
        return explanation

    # ── public surface ───────────────────────────────────────────────────────

    def estimate_land_value(
        self,
        candidate: dict[str, Any],
        *,
        evidence_items: list[dict[str, Any]] | None = None,
        llm_verdict: dict[str, Any] | None = None,
    ) -> LandValuationVerdict:
        factors = self._factor_block()

        # Resolve the country-prior ladder once up-front. It is total (always
        # returns a rung), and its tier/confidence/provenance are surfaced in
        # every verdict so the cockpit can show where the land economics came
        # from — a known country resolves at COUNTRY_PACK, an unseen one walks
        # down to REGION/SE-Asia/GLOBAL instead of a hard default.
        prior = self._resolve_country_factors(candidate)

        # P0.2 — blend learned valuation priors into the country-prior ladder.
        # When a (region, zoning) pair has accumulated observed comparables,
        # the Bayesian posterior price overrides the ladder's static estimate.
        try:
            from src.business_case.learned_valuation_priors import (
                LearnedPriorStore,
                blend_with_learned_prior,
                learned_priors_enabled,
            )

            if learned_priors_enabled():
                from src.config.settings import config as _cfg

                _store = LearnedPriorStore(
                    path=_cfg.Paths.BASE_DIR
                    / "data"
                    / "runtime"
                    / "learned_valuation_priors.json",
                )
                _region = self._candidate_country(candidate) or "ZZ"
                _zoning = self._policy.zoning_key
                _posterior = _store.get(_region, _zoning)
                if _posterior is not None and _posterior.n_observations > 0:
                    _blended_price, _provenance = blend_with_learned_prior(
                        ladder_price=prior.sale_price_per_sqm or 0.0,
                        posterior=_posterior,
                    )
                    prior = ResolvedLandFactors(
                        sale_price_per_sqm=_blended_price,
                        construction_cost_per_sqm=prior.construction_cost_per_sqm,
                        tier=prior.tier,
                        confidence_weight=round(
                            max(prior.confidence_weight, _posterior.confidence), 3
                        ),
                        country_iso2=prior.country_iso2,
                        zoning_key=prior.zoning_key,
                        currency=prior.currency,
                        provenance=f"{prior.provenance}; {_provenance}",
                        ladder=prior.ladder,
                    )
        except Exception:
            logger.debug(
                "Learned prior blend skipped for %s/%s",
                self._candidate_country(candidate),
                self._policy.zoning_key,
                exc_info=True,
            )

        prior_audit = prior.to_audit_dict()
        prior_price = prior.sale_price_per_sqm

        # ── Tier 1 — explicit land signals (cited evidence OR the candidate's
        # own extracted economics). Previously only evidence snippets were scanned
        # and the candidate's `area_sqm`/`price_per_sqm` (populated by the listing
        # deep-extractor) were ignored — so every parcel fell to the Tier-3
        # country-prior default (uniform GDV). Now real per-parcel economics
        # differentiate the valuation.
        area_sqm, price_per_sqm, citation = _scan_evidence_for_land_signals(evidence_items)
        if area_sqm is None:
            area_sqm = _coerce_positive(candidate.get("area_sqm"))
        if price_per_sqm is None:
            price_per_sqm = _coerce_positive(candidate.get("price_per_sqm"))
        if citation is None and (area_sqm is not None or price_per_sqm is not None):
            citation = candidate.get("listing_url") or candidate.get("source_platform")
        permitted_far = float(factors.get("permitted_far", 1.0) or 1.0)
        if area_sqm is not None or price_per_sqm is not None:
            eff_area = area_sqm if area_sqm is not None else float(
                factors.get("area_sqm", 10_000.0) or 10_000.0
            )
            # Price preference: cited price → country-pack price → corpus price
            # → region/SE-Asia/global ladder price.
            corpus_price = float(factors.get("price_per_sqm", 0.0) or 0.0)
            if price_per_sqm is not None:
                eff_price = price_per_sqm
            elif prior.tier is PriorTier.COUNTRY_PACK and prior_price and prior_price > 0:
                eff_price = float(prior_price)
            elif corpus_price > 0:
                eff_price = corpus_price
            else:
                eff_price = float(prior_price or 0.0)
            buildable_area = eff_area * permitted_far
            gdv = buildable_area * eff_price
            clamped, warnings = self._constitutional_clamp(gdv)
            # BUGFIX: country_conf was referenced in the Tier-1 reasoning string
            # (via _explain_investment_score) but only assigned in the Tier-3
            # branch → NameError whenever a cited land signal was present.
            country_conf = 1.0 if price_per_sqm is not None else prior.confidence_weight
            inv = self._investment_score(
                gdv=clamped,
                factors=factors,
                tier=ValuationTier.WEB_EVIDENCE_CITED,
                candidate=candidate,
                country_confidence=country_conf,
            )
            return LandValuationVerdict(
                estimated_gdv=clamped,
                tier=ValuationTier.WEB_EVIDENCE_CITED,
                confidence=0.85,
                citation=citation,
                method_detail=(
                    f"{self.optimizer_category}: cited land signal "
                    f"(area={eff_area:,.0f} m², price={eff_price:,.0f}/m², FAR={permitted_far:g}) "
                    f"→ GDV [price prior: {prior.tier.value}]"
                ),
                inputs={
                    "asset_class": self.optimizer_category,
                    "area_sqm": eff_area,
                    "price_per_sqm": eff_price,
                    "permitted_far": permitted_far,
                    "buildable_area_sqm": round(buildable_area, 1),
                    "gdv": round(clamped, 1),
                    "investment_score": inv,
                    "country_prior": prior_audit,
                },
                factor_block=factors,
                warnings=tuple(warnings),
                reasoning=(
                    f"{self.optimizer_category} valuation from cited evidence: "
                    f"{buildable_area:,.0f} m² buildable × {eff_price:,.0f}/m² "
                    f"≈ GDV {clamped:,.0f}. "
                    f"{self._explain_investment_score(gdv=clamped, factors=factors, tier=ValuationTier.WEB_EVIDENCE_CITED, candidate=candidate, country_confidence=country_conf, final_score=inv)} "
                    f"(pricing basis: {prior.provenance})."
                ),
            )

        # ── Tier 3 — scaled estimate via the country-prior ladder ─────────────
        # Price precedence (strongest first):
        #   1. country-pack land economics for this country+zoning
        #      (COUNTRY_PACK rung) — the country-specific ground truth.
        #   2. the asset-class corpus representative price (generic, global).
        #   3. region default (modelled regions) or the neutral global rung.
        # So a country with an approved pack is priced from that pack; any other
        # country walks the ladder to its region (if modelled) or the neutral
        # global rung — never another region's anchor — and the rung is always
        # surfaced in the verdict.
        corpus_price = float(factors.get("price_per_sqm", 0.0) or 0.0)
        area = float(factors.get("area_sqm", 0.0) or 0.0) or 10_000.0
        if prior.tier is PriorTier.COUNTRY_PACK and prior_price and prior_price > 0:
            price = float(prior_price)
            price_provenance = prior.provenance
            country_conf = prior.confidence_weight
            price_tier = prior.tier.value
        elif corpus_price > 0:
            price = corpus_price
            price_provenance = str(factors.get("source", "")) or "asset-class corpus valuation_factors"
            country_conf = 1.0
            price_tier = "corpus_valuation_factors"
        elif prior_price and prior_price > 0:
            price = float(prior_price)
            price_provenance = prior.provenance
            country_conf = prior.confidence_weight
            price_tier = prior.tier.value
        else:
            # Nothing to go on at any rung (should not happen — global default
            # always prices the canonical zonings — but stay safe).
            return LandValuationVerdict(
                estimated_gdv=None,
                tier=ValuationTier.NO_INFO_EXTRACTED,
                confidence=0.20,
                citation=None,
                method_detail=(
                    f"{self.optimizer_category}: no price at any prior rung "
                    f"(corpus + {prior.tier.value})"
                ),
                inputs={"asset_class": self.optimizer_category, "country_prior": prior_audit},
                factor_block=factors,
            )

        buildable_area = area * permitted_far
        gdv = buildable_area * price
        clamped, warnings = self._constitutional_clamp(gdv)
        inv = self._investment_score(
            gdv=clamped,
            factors=factors,
            tier=ValuationTier.SCALED_ESTIMATE,
            candidate=candidate,
            country_confidence=country_conf,
        )
        # Confidence floor blends the corpus floor with the ladder weight so a
        # global-default-priced estimate reads as lower-confidence than a
        # country-pack-priced one.
        base_floor = float(factors.get("confidence_floor", 0.45))
        confidence = round(min(base_floor, base_floor * country_conf + 0.05), 3) if country_conf < 1.0 else base_floor
        return LandValuationVerdict(
            estimated_gdv=clamped,
            tier=ValuationTier.SCALED_ESTIMATE,
            confidence=confidence,
            citation=price_provenance or None,
            method_detail=(
                f"{self.optimizer_category} scaled estimate: "
                f"{area:,.0f} m² × FAR {permitted_far:g} × {price:,.0f}/m² → GDV "
                f"[price prior: {price_tier}]"
            ),
            inputs={
                "asset_class": self.optimizer_category,
                "area_sqm": area,
                "price_per_sqm": price,
                "price_tier": price_tier,
                "permitted_far": permitted_far,
                "buildable_area_sqm": round(buildable_area, 1),
                "gdv": round(clamped, 1),
                "investment_score": inv,
                "country_prior": prior_audit,
            },
            factor_block=factors,
            warnings=tuple(warnings),
            reasoning=(
                f"{self.optimizer_category} representative parcel "
                f"({area:,.0f} m² × FAR {permitted_far:g}) at "
                f"{price:,.0f}/m² ≈ GDV {clamped:,.0f}. "
                f"{self._explain_investment_score(gdv=clamped, factors=factors, tier=ValuationTier.SCALED_ESTIMATE, candidate=candidate, country_confidence=country_conf, final_score=inv)} "
                f"(pricing basis: {price_provenance})."
            ),
        )


__all__ = ["LandValuationSpecialist", "_scan_evidence_for_land_signals"]
