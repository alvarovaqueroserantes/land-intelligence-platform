"""ModularInvestmentThesisAgent — the single-parcel "why here" reasoning layer.

Turns the platform's disconnected facts into ONE coherent investment thesis for
the business goal (sourcing land to build modular homes): it combines the
authoritative cadastre attributes, the deterministic modular-suitability
assessment, the pre-computed valuation, and the location/opportunity signals into
a short argument for *why* this parcel is (or isn't) a strong modular-home buy.

Governance: subclasses ``LandStageAgent`` to reuse the flag-gated catalog LLM
resolution (``_resolve_llm``) + token isolation. **Money is read-only** — the
financial figures are produced by the deterministic valuation specialist and are
cited as given; this agent never recomputes, invents, or alters any monetary
value (the platform's "no AI calculates money" invariant).
"""
from __future__ import annotations

from typing import Any

from src.agentic_layer.agents._land_stage_base import LandStageAgent
from src.agentic_layer.prompts import with_doctrine
from src.config.logger import get_logger

logger = get_logger("ModularThesis")

_ROLE = (
    "You are a senior real-estate investment analyst sourcing land for a company that builds "
    "MODULAR HOMES. Write a decision-grade investment thesis (3-5 sentences) explaining WHY this "
    "specific parcel is — or is not — a strong modular-home development opportunity, in the "
    "parcel's own market.\n"
    "Build ONE coherent argument (the 'why here'): lead with the verdict, support it with the two "
    "or three factors that most drive it (weaving together the cadastre facts, the modular-home "
    "suitability, the financials, and the location/opportunity signals), and name the single "
    "biggest risk or disqualifier. If the parcel is weak, say so plainly and why.\n"
    "The internal scoring notes are provided only to inform your judgement — interpret them into "
    "plain investor language; do NOT quote them, echo their internal labels, or cite raw "
    "score-component numbers."
)
_SYSTEM = with_doctrine(_ROLE, money=True)

_CLUSTER_ROLE = (
    "You are a senior real-estate investment analyst evaluating a CLUSTER of nearby parcels as a "
    "SINGLE modular-home development (a land assembly), in the parcels' own market. Write a "
    "decision-grade combined thesis (4-6 sentences) arguing the parcels TOGETHER as one "
    "opportunity — never as separate entries. Cover: the combined buildable scale (total area, "
    "rough modular-unit capacity), the adjacency/phasing advantage of developing them as one "
    "project, shared infrastructure and access, the aggregate financials, and the single biggest "
    "risk. Be concrete and honest.\n"
    "Interpret any internal scoring notes into plain investor language; do NOT quote them or echo "
    "internal labels."
)
_CLUSTER_SYSTEM = with_doctrine(_CLUSTER_ROLE, money=True)

#: money/scoring fields the thesis must treat as read-only (never mutated).
_READONLY_FIELDS = ("gdv", "investment_score", "total_asking_price", "price_per_sqm")


class ModularInvestmentThesisAgent(LandStageAgent):
    _agent_name = "modular_thesis"

    def __init__(self) -> None:
        super().__init__(rpm=30, daily_budget_usd=2.0)
        # Default medium tier so catalog governance routes it through the provider
        # layer (role=discovery_modular_thesis); legacy fallback otherwise.
        self._catalog_tier = "medium"

    def generate_thesis(self, candidate: dict[str, Any], *, llm: Any | None = None) -> str | None:
        """Return a modular-home investment thesis for ``candidate``, or None if no
        LLM is available. Never raises; never mutates a money/score field."""
        model = llm if llm is not None else self._resolve_llm(self._legacy_llm)
        if model is None:
            return None
        before = {k: candidate.get(k) for k in _READONLY_FIELDS}
        try:
            from langchain_core.messages import HumanMessage, SystemMessage

            system = self._with_role(_SYSTEM)
            user = _render_facts(candidate)
            resp = model.invoke([SystemMessage(content=system), HumanMessage(content=user)])
            text = getattr(resp, "content", None) or str(resp)
            thesis = str(text).strip()
        except Exception as exc:  # noqa: BLE001 — reasoning must never break discovery
            logger.info("Modular thesis generation failed: %s", exc)
            return None
        finally:
            # Invariant guard: the agent must not have altered any money/score field.
            for k, v in before.items():
                if candidate.get(k) != v:
                    candidate[k] = v  # defensively restore; LLM output is text-only
        return thesis or None

    def generate_cluster_thesis(self, cluster: Any, *, llm: Any | None = None) -> str | None:
        """Return a COMBINED modular-home investment thesis for a ParcelCluster —
        the parcels argued as one assembly. Combined GDV is summed deterministically
        (money read-only); the LLM only explains. None if no LLM. Never raises."""
        model = llm if llm is not None else self._resolve_llm(self._legacy_llm)
        if model is None:
            return None
        try:
            from langchain_core.messages import HumanMessage, SystemMessage

            system = self._with_role(_CLUSTER_SYSTEM)
            resp = model.invoke([SystemMessage(content=system), HumanMessage(content=_render_cluster_facts(cluster))])
            return (str(getattr(resp, "content", None) or resp)).strip() or None
        except Exception as exc:  # noqa: BLE001 — reasoning must never break the run
            logger.info("Cluster thesis generation failed: %s", exc)
            return None

    @staticmethod
    def _legacy_llm() -> Any | None:
        try:
            from src.agentic_layer.services.landintel_llm_clients import LandIntelLLMClientFactory

            return LandIntelLLMClientFactory.build_haiku_chat_llm(
                LandIntelLLMClientFactory.triage_config()
            )
        except Exception as exc:  # noqa: BLE001 — no LLM available → no thesis (degrade)
            logger.debug("Legacy thesis LLM unavailable: %s", exc)
            return None


def _render_facts(c: dict[str, Any]) -> str:
    """Render the deterministic inputs into a compact, labelled fact block. Only
    present fields are included; monetary values are passed through verbatim."""
    lines: list[str] = []

    def add(label: str, value: Any, suffix: str = "") -> None:
        if value not in (None, "", []):
            lines.append(f"- {label}: {value}{suffix}")

    lines.append("AUTHORITATIVE CADASTRE:")
    add("Cadastral reference", c.get("cadastral_reference"))
    add("Official land-use", c.get("land_use_official") or c.get("current_zoning_type"))
    add("Registered area", c.get("registered_area_sqm") or c.get("area_sqm"), " m²")
    add("Tenure", c.get("tenure_type") or c.get("title_type"))
    add("Legal status", c.get("legal_status"))
    add("Permitted FAR", c.get("permitted_far"))
    add("Registry", c.get("cadastre_source_authority"))
    add("Boundary on file", "yes" if c.get("parcel_boundary_geojson") else None)

    lines.append("MODULAR-HOME SUITABILITY (deterministic):")
    add("Suitability score", c.get("modular_suitability_score"))
    add("Suitable", c.get("modular_suitable"))
    for r in (c.get("modular_suitability_reasons") or [])[:6]:
        lines.append(f"  · {r}")

    lines.append("PRE-COMPUTED FINANCIALS (authoritative — do not change):")
    add("GDV (gross development value)", c.get("gdv"))
    add("Investment score (0-1, higher = stronger)", c.get("investment_score"))
    add("Asking price", c.get("total_asking_price"), f" {c.get('currency', '')}".rstrip())
    add("Internal scoring notes (interpret — do NOT quote or echo labels)", c.get("valuation_reasoning"))

    lines.append("LOCATION / OPPORTUNITY SIGNALS:")
    add("Terrain slope", c.get("terrain_slope_pct"), "%")
    add("Flood risk", c.get("flood_risk_rating"))
    add("Distance to motorway", c.get("distance_to_motorway_m"), " m")
    add("Rezoning probability", c.get("rezoning_probability"))
    add("Physical viability", c.get("nonlinear_viability") or c.get("viability"))
    add("Nearby / planned development", c.get("nearby_development_summary"))
    add("Listing", c.get("listing_url") or c.get("evidence_url"))

    return "PARCEL FACTS\n" + "\n".join(lines)


def _render_cluster_facts(cluster: Any) -> str:
    """Render a ParcelCluster into a combined-opportunity fact block. Combined GDV
    is the deterministic SUM of the member parcels' pre-computed GDVs."""
    parcels = list(getattr(cluster, "parcels", []) or [])
    combined_gdv = 0.0
    for p in parcels:
        try:
            combined_gdv += float(p.get("gdv") or 0.0)
        except (TypeError, ValueError):
            pass
    lines = [
        "PARCEL CLUSTER — combined modular-home development opportunity",
        f"- Parcels in cluster: {getattr(cluster, 'parcel_count', len(parcels))}",
        f"- Country: {getattr(cluster, 'country_iso2', None)}",
        f"- Total area (registered/listed): {round(float(getattr(cluster, 'total_area_sqm', 0.0)))} m²",
        f"- Average modular suitability: {round(float(getattr(cluster, 'avg_modular_suitability', 0.0)), 3)}",
        f"- Cluster span: {round(float(getattr(cluster, 'span_km', 0.0)), 2)} km",
        f"- Combined GDV (pre-computed sum — do not change): {round(combined_gdv, 2)}",
        "Member parcels (ref | area m² | suitability | zoning):",
    ]
    for p in parcels[:12]:
        ref = p.get("cadastral_reference") or p.get("lot_id") or "?"
        area = p.get("registered_area_sqm") or p.get("area_sqm") or "?"
        suit = p.get("modular_suitability_score") or "?"
        zoning = p.get("land_use_official") or p.get("current_zoning_type") or "?"
        lines.append(f"  · {ref} | {area} | {suit} | {zoning}")
    return "\n".join(lines)


__all__ = ["ModularInvestmentThesisAgent"]
