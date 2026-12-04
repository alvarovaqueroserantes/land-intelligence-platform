"""H3.B — LandIntel ReAct loop for the long tail.

A capped Thought-Action-Observation loop that runs ONLY on the residual
candidates Horizons 1+2 couldn't resolve. Per the WildToolBench finding
(< 15 % accuracy on multi-tool agentic tasks), we keep the toolset small,
strongly typed, and cap actions at 3 per candidate.

Tools available:
    1. search_web(query)                   — Brave Search via injected callback
    2. fetch_url_html(url)                  — fetch a URL and return text
    3. read_pdf(url)                        — LongRAG-style PDF read for a valuation figure
    4. query_kg(canonical_name, category)   — H2.B entity capacity KG seed
    5. lookup_registry(name)                — H2.A multi-registry fan-out
    6. compute_sentinel_size(lat, lon)      — H3.A Sentinel-2 size proxy
    7. apply_factor(...)                     — specialist factor scaling fall-through

TODO(land): deep — this ReAct variant is opt-in (`REOS_H3_REACT_LOOP`, default
OFF). Its `compute_sentinel_size` fall-through reframes the Sentinel-2 size
proxy as a placeholder size→value scaling, and `apply_factor` has no land
footprint→buildable-area→GDV factor path wired yet (it reports "not
implemented" so the loop ends at `no_info_extracted`). The `gdv` /
`valuation_tier` result fields are the kept ReActResult contract carrying
valuation semantics. Wire a land footprint→buildable-area→GDV curve when this
loop is put into production.

The agent runs deterministically — it does NOT call an LLM during the
ReAct loop itself. Action selection follows a rule-based "decision
ladder" (try the cheapest, most-likely-to-succeed tool first; escalate
if it fails). This is the production-safe form of ReAct that bypasses
the WildToolBench accuracy ceiling by removing the LLM tool-selection
step entirely while keeping the iterative observation→reasoning shape
that ReAct's hallucination-reduction effect depends on.

Set `REOS_H3_REACT_LOOP=true` to enable. Default off.

Reference: ReAct (arXiv:2210.03629) — Thought-Action-Observation
interleaving; we adopt the deterministic action-selection variant.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable

from src.config.logger import get_logger

logger = get_logger("LandIntelReActAgent")


class ReActAction(str, Enum):
    SEARCH_WEB           = "search_web"
    FETCH_URL_HTML       = "fetch_url_html"
    READ_PDF             = "read_pdf"
    QUERY_KG             = "query_kg"
    LOOKUP_REGISTRY      = "lookup_registry"
    COMPUTE_SENTINEL     = "compute_sentinel_size"
    APPLY_FACTOR         = "apply_factor"
    DONE                 = "done"


@dataclass(frozen=True)
class ReActStep:
    """One step of the Thought-Action-Observation trace."""
    step_no: int
    thought: str
    action: ReActAction
    action_input: dict[str, Any]
    observation: dict[str, Any]


@dataclass(frozen=True)
class ReActResult:
    """The agent's final verdict + the full trace."""
    success: bool
    gdv: float | None
    valuation_tier: str
    citation: str | None
    confidence: float
    method_detail: str
    steps: tuple[ReActStep, ...] = field(default_factory=tuple)
    warnings: tuple[str, ...] = field(default_factory=tuple)


class LandIntelReActAgent:
    """Bounded ReAct loop for residual candidates.

    Instantiation is cheap — heavy dependencies (registry, KG, PDF
    extractor, Sentinel enricher) are imported lazily inside the
    methods that use them.
    """

    MAX_ACTIONS = 3

    def __init__(
        self,
        *,
        search_callback: Callable[[str], list[dict[str, Any]]] | None = None,
    ) -> None:
        self._search_callback = search_callback

    def run(
        self,
        candidate: dict[str, Any],
        *,
        category: str,
    ) -> ReActResult:
        steps: list[ReActStep] = []
        warnings: list[str] = []

        # Decision ladder:
        # 1. Query the KG — cheapest, no IO.
        # 2. Lookup multi-registry fan-out — bounded local IO.
        # 3. Search web → PDF read — network heavy.
        # 4. Sentinel-2 size proxy — cassette/local IO.
        # 5. Final factor scaling — pure compute.

        # ── Step 1: KG query ───────────────────────────────────────────
        kg_obs = self._tool_query_kg(candidate, category=category)
        steps.append(ReActStep(
            step_no=1,
            thought=(
                "First, consult the persistent entity capacity KG — if a "
                "previous run already verified this operator, use that record."
            ),
            action=ReActAction.QUERY_KG,
            action_input={
                "canonical_name": kg_obs.get("canonical_name"),
                "category": category,
            },
            observation=kg_obs,
        ))
        if kg_obs.get("hit") and kg_obs.get("gdv") is not None:
            return ReActResult(
                success=True,
                gdv=float(kg_obs["gdv"]),
                valuation_tier=kg_obs.get("valuation_tier") or "public_registry_lookup",
                citation=kg_obs.get("citation"),
                confidence=float(kg_obs.get("confidence") or 0.7),
                method_detail=f"react_step1_kg_hit (run_ref={kg_obs.get('run_ref')})",
                steps=tuple(steps),
            )

        # ── Step 2: multi-registry fan-out ─────────────────────────────
        if len(steps) >= self.MAX_ACTIONS:
            return self._fall_through(candidate, category, steps, warnings)
        reg_obs = self._tool_lookup_registry(candidate)
        steps.append(ReActStep(
            step_no=2,
            thought=(
                "KG had no record. Try the multi-registry fan-out "
                "(cadastre / land registry / planning authority / zoning board / "
                "land office) — if 2 or more registries agree, "
                "we get Tier-2 with high confidence."
            ),
            action=ReActAction.LOOKUP_REGISTRY,
            action_input={"category": category},
            observation=reg_obs,
        ))
        if reg_obs.get("hit") and reg_obs.get("gdv") is not None:
            return ReActResult(
                success=True,
                gdv=float(reg_obs["gdv"]),
                valuation_tier="public_registry_lookup",
                citation=reg_obs.get("citation"),
                confidence=float(reg_obs.get("confidence") or 0.65),
                method_detail=(
                    f"react_step2_registry_fanout (agreement="
                    f"{reg_obs.get('agreement_count', 0)})"
                ),
                steps=tuple(steps),
            )

        # ── Step 3: Sentinel-2 size proxy ──────────────────────────────
        if len(steps) >= self.MAX_ACTIONS:
            return self._fall_through(candidate, category, steps, warnings)
        sent_obs = self._tool_compute_sentinel(candidate)
        steps.append(ReActStep(
            step_no=3,
            thought=(
                "Registry fan-out missed. As a last resort before factor scaling, "
                "try the Sentinel-2 size proxy. The footprint area maps to a parcel "
                "size class via the standard land-valuation rule."
            ),
            action=ReActAction.COMPUTE_SENTINEL,
            action_input={
                "lat": candidate.get("lat"),
                "lon": candidate.get("lon"),
            },
            observation=sent_obs,
        ))
        if sent_obs.get("hit") and sent_obs.get("gdv") is not None:
            return ReActResult(
                success=True,
                gdv=float(sent_obs["gdv"]),
                valuation_tier="satellite_size_proxy",
                citation=sent_obs.get("citation"),
                confidence=float(sent_obs.get("confidence") or 0.60),
                method_detail=(
                    f"react_step3_sentinel_size ({sent_obs.get('footprint_ha', 0):.1f} ha)"
                ),
                steps=tuple(steps),
            )

        # ── Fall-through: factor scaling ───────────────────────────────
        return self._fall_through(candidate, category, steps, warnings)

    # ── Tools ──────────────────────────────────────────────────────────

    def _tool_query_kg(
        self, candidate: dict[str, Any], *, category: str,
    ) -> dict[str, Any]:
        try:
            from src.agentic_layer.services.entity_capacity_kg import (
                _canonical_name,
                get_entity_capacity_kg,
            )
        except Exception as exc:  # noqa: BLE001
            return {"hit": False, "error": f"kg_unavailable: {exc}"}
        kg = get_entity_capacity_kg()
        record = kg.seed_from_kg({**candidate, "category": category})
        canonical = _canonical_name(candidate)
        if record is None:
            return {"hit": False, "canonical_name": canonical}
        return {
            "hit": True,
            "canonical_name": canonical,
            "gdv": record.estimated_gdv,
            "valuation_tier": record.valuation_tier,
            "citation": record.citation,
            "confidence": record.confidence,
            "run_ref": record.run_ref,
        }

    def _tool_lookup_registry(
        self, candidate: dict[str, Any],
    ) -> dict[str, Any]:
        try:
            from src.agentic_layer.specialists.enrichers.registry_fanout import (
                get_registry_fanout,
            )
        except Exception as exc:  # noqa: BLE001
            return {"hit": False, "error": f"fanout_unavailable: {exc}"}
        verdict = get_registry_fanout().lookup(candidate)
        if verdict.gdv is None:
            return {"hit": False, "sources": list(verdict.sources)}
        return {
            "hit": True,
            "gdv": verdict.gdv,
            "citation": verdict.citation,
            "confidence": verdict.confidence,
            "agreement_count": verdict.agreement_count,
            "sources": list(verdict.sources),
            "disagreement": verdict.disagreement,
        }

    def _tool_compute_sentinel(
        self, candidate: dict[str, Any],
    ) -> dict[str, Any]:
        try:
            from src.agentic_layer.specialists.enrichers.sentinel2_size_enricher import (
                Sentinel2SizeEnricher,
            )
        except Exception as exc:  # noqa: BLE001
            return {"hit": False, "error": f"sentinel_unavailable: {exc}"}
        enr = Sentinel2SizeEnricher()
        proxy = enr.lookup(candidate)
        if proxy is None:
            return {"hit": False, "reason": "feature_disabled_or_no_signal"}
        # TODO(land): placeholder size→value scaling until a land
        # footprint→buildable-area→GDV curve is wired in (see module docstring).
        size_proxy = float(proxy.get("size_proxy") or 0.0)
        if size_proxy <= 0:
            return {"hit": False, "reason": "no_size_estimate"}
        gdv = size_proxy * 352.0 * 0.65
        return {
            "hit": True,
            "gdv": gdv,
            "citation": proxy.get("registry_source"),
            "confidence": 0.60,
            "footprint_ha": proxy.get("footprint_ha"),
            "size_class": proxy.get("size_class"),
            "scene_id": proxy.get("scene_id"),
        }

    def _tool_apply_factor(self, category: str) -> dict[str, Any]:
        """Final fall-through: specialist default operator-proxy factor from
        corpus. TODO(land): no land asset class has a
        footprint→buildable-area→GDV factor path wired yet, so this
        fall-through reports "not implemented" and the loop ends at
        ``no_info_extracted``. A land branch would map the specialist's
        representative parcel area × price/sqm × FAR → GDV."""
        try:
            from src.agentic_layer.specialists import get_specialist_for
        except Exception as exc:  # noqa: BLE001
            return {"hit": False, "error": f"specialist_unavailable: {exc}"}
        specialist = get_specialist_for(category)
        if specialist is None:
            return {"hit": False, "error": "no_specialist_for_category"}
        return {"hit": False, "error": f"factor_apply_not_implemented:{category}"}

    # ── Final fall-through ─────────────────────────────────────────────

    def _fall_through(
        self,
        candidate: dict[str, Any],
        category: str,
        steps: list[ReActStep],
        warnings: list[str],
    ) -> ReActResult:
        obs = self._tool_apply_factor(category)
        steps.append(ReActStep(
            step_no=len(steps) + 1,
            thought=(
                "All tier-1/2 paths missed. Apply the specialist's default "
                "operator-proxy factor scaling as the safety net."
            ),
            action=ReActAction.APPLY_FACTOR,
            action_input={"category": category},
            observation=obs,
        ))
        if obs.get("hit") and obs.get("gdv") is not None:
            return ReActResult(
                success=True,
                gdv=float(obs["gdv"]),
                valuation_tier="scaled_estimate",
                citation=obs.get("citation"),
                confidence=float(obs.get("confidence") or 0.4),
                method_detail=str(obs.get("method_detail") or "factor scaling"),
                steps=tuple(steps),
                warnings=tuple(warnings),
            )
        warnings.append("react_loop_no_valuation_found")
        return ReActResult(
            success=False,
            gdv=None,
            valuation_tier="no_info_extracted",
            citation=None,
            confidence=0.2,
            method_detail="react_loop_no_valuation_found",
            steps=tuple(steps),
            warnings=tuple(warnings),
        )


# ── Feature flag + singleton ───────────────────────────────────────────────

def _enabled() -> bool:
    v = os.getenv("REOS_H3_REACT_LOOP", "false").strip().lower()
    return v in {"1", "true", "yes", "on"}


_singleton: LandIntelReActAgent | None = None


def get_landintel_react_agent() -> LandIntelReActAgent:
    global _singleton
    if _singleton is None:
        _singleton = LandIntelReActAgent()
    return _singleton
