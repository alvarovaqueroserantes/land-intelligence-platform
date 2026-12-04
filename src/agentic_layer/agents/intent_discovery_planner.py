"""IntentDiscoveryPlanner — replaces keyword search with NL intent queries.

Instead of: "industrial land for sale <country>"
Generates: "Find industrial land parcels >5,000 m² within 10 km of the main port,
           zoned manufacturing, below the local market price/m², with highway access"
— phrased in the target country's own language, currency, and land terminology.

The LLM generates nuanced, context-aware search intents based on the swarm
cell's coordinates, asset class, country, and discovered catalysts. These
intents produce more relevant web-search results than keyword templates.

Each intent is scored against results: how well does each web result match
the original intent? This filters out generic/low-quality listings.
"""
from __future__ import annotations

import json
import re
from typing import Any

from src.agentic_layer.agents._land_stage_base import LandStageAgent
from src.agentic_layer.prompts import with_doctrine
from src.config.logger import get_logger

logger = get_logger("IntentDiscoveryPlanner")

_INTENT_ROLE = """\
You are a senior land-acquisition search strategist for Platform LandIntel. Your job: generate
precise, intent-based search queries for discovering land parcels that match specific investment
criteria — in the target country's own market.

CONTEXT: searching for {asset_class} in {country_label} near ({lat}, {lon}).
Known catalysts nearby: {catalysts}

GENERATE 3-4 search intents. Each intent should be a natural-language description of what land
parcel to find, including:
- Asset class and desired characteristics
- Preferred location context (near city / port / highway / industrial zone / growth corridor)
- Size preference if known for this asset class
- Any zoning or infrastructure requirements
- Price range if market data is available

LOCALISE to {country_label}: phrase queries in the country's own language(s) and use its own
currency, land/title terminology, tenure system, and zoning framework. Infer these from the
country itself — never import another country's currency, title types, or ownership rules.

For each intent, also generate:
1. A concise search query (for the web search providers)
2. A scoring rubric: the keywords/signals that indicate a strong match

Return ONLY a JSON array (no explanation):
[{{"intent": "...", "query": "...", "scoring_rubric": ["...", "..."]}}]"""

INTENT_SYSTEM = with_doctrine(_INTENT_ROLE)


class IntentDiscoveryPlanner(LandStageAgent):
    """Generates NL intent-based search queries instead of keyword templates.

    Runs BEFORE MarketSweep in the DAG (or replaces its query generation).
    Each intent carries a scoring rubric so results can be ranked by
    relevance, not just by search engine position.
    """

    _agent_name = "intent_discovery_planner"

    def __init__(self) -> None:
        super().__init__(rpm=20, daily_budget_usd=1.0)

    async def execute(self, state: dict[str, Any]) -> dict[str, Any]:
        """Generate intent-based search queries for this cell.

        Reads: country_iso2, asset_class, predictive_anchors/catalysts,
               region_label, latitude, longitude from state.
        Returns: intents[] with queries + scoring rubrics."""
        country_iso2 = str(state.get("country_iso2", "") or "").upper()
        asset_class = str(state.get("asset_class", "industrial_land"))
        catalysts = state.get("predictive_anchors", []) or []
        lat = state.get("latitude") or state.get("default_latitude") or 0.0
        lon = state.get("longitude") or state.get("default_longitude") or 0.0

        country_label = state.get("country_name") or _country_label(country_iso2)
        catalyst_names = ", ".join(
            c.get("project_name", c.get("name", "?"))[:60]
            for c in catalysts[:3]
        ) if catalysts else "none discovered yet"

        llm = self._build_llm()
        if llm is None:
            return {"discovery_intents": [], "agent_reports": self._report(
                status="ok", summary="No LLM for intent generation — skipping.")}

        system = INTENT_SYSTEM.format(
            asset_class=asset_class.replace("_", " "),
            country_label=country_label,
            lat=lat, lon=lon,
            catalysts=catalyst_names,
        )
        user = (
            f"Cell: {state.get('region_label', '')}\n"
            f"Country: {country_label}\n"
            f"Asset class: {asset_class}\n"
            f"Nearby catalysts: {catalyst_names}\n\n"
            f"Generate 3-4 intent-based search queries for this cell."
        )

        try:
            import asyncio

            from langchain_core.messages import HumanMessage, SystemMessage

            def _call() -> str:
                resp = llm.invoke([
                    SystemMessage(content=system),
                    HumanMessage(content=user),
                ])
                return getattr(resp, "content", str(resp))

            content = await self.call_with_budget(
                lambda: asyncio.to_thread(_call),
                provider="llm",
            )
            intents = self._parse_intents(content)
        except Exception as exc:
            logger.warning("IntentDiscoveryPlanner LLM error: %s", exc)
            intents = []

        if not intents:
            # Fallback: generate basic intents from templates
            intents = self._fallback_intents(asset_class, country_label, lat, lon)

        state["discovery_intents"] = intents
        return {
            "discovery_intents": intents,
            "agent_reports": self._report(
                status="ok",
                summary=f"Generated {len(intents)} intent-based queries.",
                data={"intents": [i.get("query", "") for i in intents]},
            ),
        }

    @staticmethod
    def _fallback_intents(
        asset_class: str, country_label: str, lat: float, lon: float
    ) -> list[dict[str, Any]]:
        """Generate basic intents without LLM."""
        ac = asset_class.replace("_", " ")
        return [
            {
                "intent": f"Find {ac} land parcels for sale in {country_label}",
                "query": f"{ac} land for sale {country_label}",
                "scoring_rubric": ["property listing", "land", "for sale"],
            },
            {
                "intent": f"Locate development-ready {ac} plots near infrastructure",
                "query": f"{ac} development plot {country_label}",
                "scoring_rubric": ["development", "plot", "infrastructure"],
            },
        ]

    @staticmethod
    def _parse_intents(raw: str) -> list[dict[str, Any]]:
        text = (raw or "").strip()
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
        try:
            parsed = json.loads(text)
            if isinstance(parsed, list):
                return [i for i in parsed if isinstance(i, dict)]
        except json.JSONDecodeError:
            match = re.search(r"\[.*\]", text, re.DOTALL)
            if match:
                try:
                    return json.loads(match.group())
                except json.JSONDecodeError:
                    pass
        return []

    @staticmethod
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


def _country_label(iso2: str) -> str:
    """Human-readable country name for any ISO-2 (global map), else the code.

    Reuses the platform's comprehensive ISO→name table (lazy import to stay
    light) so the planner is not limited to a hardcoded regional subset."""
    if not iso2:
        return "the target country"
    try:
        from src.agentic_layer.services.global_country_bootstrap import _COUNTRY_NAMES
        return _COUNTRY_NAMES.get(iso2.upper(), iso2.upper())
    except Exception:  # noqa: BLE001 — name lookup is best-effort
        return iso2.upper()


__all__ = ["IntentDiscoveryPlanner"]
