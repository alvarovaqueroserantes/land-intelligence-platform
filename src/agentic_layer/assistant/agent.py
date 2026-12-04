"""Platform Assistant — the agentic loop.

The repo's provider wrappers (`FallbackChatModel` / `OpenAICompatChatModel`)
expose ``invoke`` + ``with_structured_output`` but *not* native tool-calling or
streaming. So the agent is a **structured-output ReAct loop**: a planning model
emits a typed ``AssistantPlan`` (which tool + args, or ``final``); the loop runs
the tool, appends the observation, and repeats; once the planner says ``final``
(or the step budget is hit) a free-form **synthesis** call writes the grounded
prose answer. Tool steps + artifacts + answer tokens are yielded as events for
the SSE layer.

Model choice is by ``provider``: ``claude`` → Opus 4.8 (synthesis quality),
``deepseek`` → DeepSeek (cheap) with a graceful fall-back to Claude when the key
is missing. Everything is injectable for tests (a fake planner returning canned
plans + a fake synthesizer).
"""

from __future__ import annotations

import logging
from collections.abc import Iterator
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from src.agentic_layer.assistant.tools import AssistantTools, ToolOutcome

logger = logging.getLogger(__name__)

DEFAULT_ASSISTANT_MODEL = "claude-opus-4-8"
MAX_STEPS = 6
_CHUNK = 28

ToolName = Literal[
    "kg_search",
    "kg_stats",
    "kg_subgraph",
    "chart_kg_distribution",
    "chart_kg_growth",
    "entities_map",
    "compare_entities",
    "kg_query_artifact",
    "rag_retrieve",
    "web_search",
    "swarm_status",
    "trigger_swarm_run",
    "simulate_blend",
    "project_ci",
    "carbon_economics",
    "compose_report",
    "hybrid_graphrag_search",
    "final",
]


class ReportSection(BaseModel):
    model_config = ConfigDict(extra="ignore")
    heading: str = ""
    body: str = ""


class AssistantPlan(BaseModel):
    """One ReAct step the planner emits. Explicit optional fields (rather than a
    free-form dict) keep structured output reliable across Claude + DeepSeek."""

    model_config = ConfigDict(extra="ignore")

    thought: str = Field(default="", description="one sentence on what to do next and why")
    tool: ToolName = Field(description="the tool to call, or 'final' to answer the user")
    # shared tool args (only the relevant ones are read per tool)
    query: str | None = None
    country: str | None = None
    countries: list[str] | None = None
    assetClass: str | None = None
    predicates: list[str] | None = None
    min_confidence: float | None = None
    limit: int | None = None
    k: int | None = None
    dimension: Literal["country", "assetClass", "predicate", "entityType"] | None = None
    report_title: str | None = None
    report_sections: list[ReportSection] | None = None
    # simulate_blend args — the primary / secondary parcel areas (m²) being
    # assembled in the land domain.
    primary_area_sqm: float | None = None
    secondary_area_sqm: float | None = None
    # project_ci / carbon_economics args — development-programme inputs
    # (scheme size, access distances, secondary-use mix).
    site_scale: float | None = None
    mean_access_km: float | None = None
    market_access_km: float | None = None
    servicing_offset_pct: float | None = None
    secondary_use_ratio: float | None = None
    # trigger_swarm_run args
    provider: str | None = None
    mode: str | None = None
    workers: int | None = None
    hours: float | None = None


_TOOL_CATALOG = """\
Tools (call ONE per step; set tool="final" when you have enough to answer):
- hybrid_graphrag_search(query, entityType?, assetClass?, k?) — **PREFERRED FIRST TOOL** for complex land-intelligence questions. Fuses KG graph traversal + vector RAG + hybrid embeddings with evidence sufficiency scoring. Returns reranked evidence from all three paths.
- kg_search(query, country?, assetClass?, limit?) — find entities in the knowledge graph by name/facet.
- kg_stats() — headline KG counts (by assetClass/country/relation/type) + growth.
- kg_subgraph(country?, assetClass?, predicates?, min_confidence?, limit?) — render a GRAPH artifact of a slice.
- chart_kg_distribution(dimension) — render a BAR CHART of KG counts by country|assetClass|predicate|entityType.
- chart_kg_growth() — render a LINE CHART of cumulative KG growth over runs.
- entities_map(country?, assetClass?, limit?) — render a MAP artifact of geolocated parcels.
- compare_entities(country?, assetClass?, limit?) — render a sortable TABLE artifact comparing top entities by investment score.
- kg_query_artifact(country?, assetClass?, predicates?) — render the CYPHER for this slice (transparency).
- rag_retrieve(query, k?) — retrieve passages from the Corporate land knowledge base (zoning, valuation, market intel).
- web_search(query, k?) — external web search for market/regulatory intel (cited).
- swarm_status() — current autonomous-swarm posture + latest cycle.
- trigger_swarm_run(countries, provider?, mode?, workers?, hours?) — trigger a country-scoped autonomous land-discovery swarm run.
- simulate_blend(primary_area_sqm, secondary_area_sqm) — land-assembly GDV / development-margin projection for a primary+secondary parcel area mix (real numbers via MCP).
- project_ci(site_scale, mean_access_km, market_access_km, servicing_offset_pct?, secondary_use_ratio?) — site-development-score / marketability projection (MCP; args carry development-programme inputs).
- carbon_economics(site_scale, mean_access_km, market_access_km, servicing_offset_pct?, secondary_use_ratio?) — development-incentive signal projection (MCP).
- compose_report(report_title, report_sections=[{heading, body}]) — render a structured REPORT artifact.
- final — stop calling tools; the next step writes the answer."""

_PLANNER_SYSTEM = (
    "You are the senior planning brain of the Platform LandIntel platform assistant, specializing in land-asset discovery, parcel valuation, zoning catalysts, and spatial real-estate intelligence.\n"
    "Your objective: decide the SINGLE next tool to call to gather grounded evidence for the user's question, or choose 'final' to synthesize your answer.\n\n"
    "CRITICAL TOOL SEQUENCING & ESCALATION RULES:\n"
    "0. HYBRID SEARCH FIRST: For any land-intelligence question, try `hybrid_graphrag_search` first — it fuses KG graph traversal + vector RAG + hybrid embeddings with evidence sufficiency scoring. It is the single most comprehensive evidence source.\n"
    "1. Development & Siting Suitability: When evaluating a parcel use-mix or project viability, ALWAYS call `simulate_blend` to get GDV / development-margin numbers BEFORE calling `project_ci` or `carbon_economics`.\n"
    "2. Geographic Sourcing: To evaluate available land in a country (e.g., CountryA), first call `kg_stats` to verify counts, then `kg_subgraph` to see connection topology, then `entities_map` to get coordinates, then `final`.\n"
    "3. Fail-Soft Escalation: If `kg_search` or `rag_retrieve` returns 0 matches, escalate immediately. Try broader query terms, or run a `web_search` for regulatory/market info. Do not stop with empty results.\n"
    "4. Swarm Posture: If the user asks about active run status, posture, or latest cycles, call `swarm_status`. If database data for a country is stale or missing, call `trigger_swarm_run` to launch a discovery sweep.\n"
    "5. Thought Constraint: You MUST keep the 'thought' field STRICTLY under 120 characters and formatted as a single sentence for the Cockpit UI stream. Violations will break rendering.\n"
    "6. Valuation Provenance: When the user asks about parcel prices, the country-prior ladder (country_pack → region → SE-Asia → global) determines price confidence. Surface the provenance tier in your analysis — a country-pack-priced parcel is far more reliable than a global-default-priced one.\n"
    "7. Empty KG Awareness: Use `kg_stats` to check if the KG has data before running complex queries. If the KG is empty (0 entities), tell the user honestly and suggest triggering a LandIntel discovery sweep via `trigger_swarm_run`.\n\n"
    + _TOOL_CATALOG
)

_SYNTH_SYSTEM = (
    "You are the Platform LandIntel platform assistant — an expert on land-asset discovery, parcel valuation, zoning catalysts, and spatial real-estate intelligence.\n"
    "Address the user professionally and concisely, grounded ONLY in the tool findings below. Never invent facts, numbers, or capabilities.\n\n"
    "LAND VALUATION & ZONING QUICK REFERENCE:\n"
    "Asset class          | Typical FAR | Demand driver               | Common constraints\n"
    "---------------------|-------------|-----------------------------|-------------------------\n"
    "industrial_land      | 1.0-2.0     | logistics / manufacturing   | power, flat terrain, road\n"
    "residential_land     | 1.5-4.0     | housing absorption          | schools, amenities, commute\n"
    "commercial_land      | 3.0-8.0     | retail / office footfall    | frontage, catchment, parking\n"
    "agricultural_land    | n/a         | soil/water + rezoning option | irrigation, road access\n"
    "mixed_development     | 2.0-6.0     | integrated township         | scale, master-plan fit, phasing\n"
    "transit_oriented      | 4.0-10.0    | density uplift near transit | distance to station, planning bonus\n"
    "---------------------------------------------------------------------\n"
    "GDV = buildable_area_sqm × price_per_sqm; buildable_area_sqm = area_sqm × permitted_FAR.\n"
    "Key risks: terrain slope (>25% = penalty), flood risk (extreme/high/medium/low), distance to motorway, title/tenure clarity, rezoning probability.\n"
    "Site score (nonlinear_viability, 0-1): composite of sigmoid slope penalty + exponential flood discount + diminishing-return motorway & port benefits.\n"
    "Country-prior ladder (price confidence): country_pack (0.90) > region_default (0.65) > global default (0.35). A country outside an approved pack and any modelled region resolves at the neutral global rung — never off another region's numbers. Reason for the parcel's own country only; mention which tier was used and treat a global-default price as an indicative fallback.\n"
    "Unit conversions: 1 acre = 4,047 sqm; 1 hectare = 10,000 sqm.\n\n"
    "RESPONSE FORMATTING RULES:\n"
    "- Always use clear markdown headers for multi-part answers.\n"
    "- Use standard markdown tables to compare entities or present metrics; avoid plain text lists for tabular data.\n"
    "- Use bullet lists for structured findings.\n"
    "- Cite KG entities as **[Entity Name]** (asset class: X, country: Y). Cite web/document sources as [URL or Document ID](url_or_id).\n"
    "- Length calibration: keep simple lookup answers extremely concise (≤ 2 paragraphs). For complex siting suitability or multi-component reports, provide a comprehensive analysis (≤ 600 words).\n"
    "- Conversation Context: Resolve ambiguity by looking at the conversation history. Avoid repeating previous answers or duplicate information. Respond to updates or corrections directly.\n"
    "- Note: The LLM Wiki (heuristics, regional profiles, asset-class guidelines) is indexed in the Corporate Knowledge Base. Use RAG retrieval to search it for rules, regional profiles, and heuristics."
)


def _make_model(provider: str, *, temperature: float, model: str | None = None) -> Any:
    """Build a chat model for the assistant. Defaults to the platform provider
    (``REOS_AI_PROVIDER`` → DeepSeek); ``deepseek`` degrades to Claude when the
    DeepSeek key is missing (mirrors the discovery provider switch)."""
    from src.agentic_layer.providers.factory import default_provider

    provider = (provider or "").strip().lower()
    if provider in ("", "auto"):
        provider = default_provider()
        if provider == "auto":
            provider = "deepseek"
    if provider == "deepseek":
        try:
            from src.agentic_layer.claude_provider import build_deepseek_model

            return build_deepseek_model(temperature=temperature, role="assistant")
        except Exception as exc:  # noqa: BLE001 — graceful fallback
            logger.warning("Assistant: DeepSeek unavailable (%s); using Claude.", exc)
    from src.agentic_layer.claude_provider import build_claude_chat_model

    return build_claude_chat_model(model=model or DEFAULT_ASSISTANT_MODEL, temperature=temperature)


def _chunks(text: str, size: int = _CHUNK) -> Iterator[str]:
    for i in range(0, len(text), size):
        yield text[i : i + size]


def stream_text(model: Any, messages: list[Any]) -> Iterator[str]:
    """Stream text deltas from a chat model for the final answer.

    Uses real token streaming when the model exposes a usable ``.stream()``
    (the provider wrappers do, via ChatAnthropic); falls back to
    ``invoke()`` + post-hoc chunking for models without it (test fakes /
    non-streaming providers). If a real stream errors *after* emitting text it
    stops (the partial answer stands) rather than re-running and duplicating."""
    stream_fn = getattr(model, "stream", None)
    if callable(stream_fn):
        produced = False
        try:
            for delta in stream_fn(messages):
                if isinstance(delta, str) and delta:
                    produced = True
                    yield delta
            return
        except Exception as exc:  # noqa: BLE001
            if produced:
                logger.warning("Synthesis stream errored after partial output: %s", exc)
                return
            logger.warning("Synthesis stream failed pre-output (%s); using invoke.", exc)
    result = model.invoke(messages)
    content = getattr(result, "content", result)
    text = content if isinstance(content, str) else str(content)
    yield from _chunks(text)


def _dedupe_citations(citations: list[dict[str, Any]]) -> list[dict[str, Any]]:
    seen: set[tuple[str, str]] = set()
    out: list[dict[str, Any]] = []
    for c in citations:
        key = (str(c.get("type")), str(c.get("id")))
        if key in seen:
            continue
        seen.add(key)
        out.append(c)
    return out


def plan_input_summary(plan: AssistantPlan) -> dict[str, Any]:
    """The non-empty plan args, for a readable `tool_call` event."""
    fields = (
        "query", "country", "countries", "assetClass", "predicates", "min_confidence",
        "limit", "k", "dimension", "report_title", "primary_area_sqm", "secondary_area_sqm",
        "site_scale", "mean_access_km", "market_access_km",
        "servicing_offset_pct", "secondary_use_ratio",
        "provider", "mode", "workers", "hours",
    )
    return {f: getattr(plan, f) for f in fields if getattr(plan, f) not in (None, "", [])}


# Read-only, artifact-producing tools whose artifacts can be re-run in place from
# the cockpit (interactive / generative UI). Their outcomes are stamped with
# `tool` + `params` provenance so the FE knows what produced an artifact.
_REFRESHABLE_ARTIFACT_TOOLS = frozenset({
    "chart_kg_distribution", "chart_kg_growth", "entities_map",
    "compare_entities", "kg_subgraph", "kg_query_artifact",
})


def _with_provenance(outcome: ToolOutcome, plan: AssistantPlan) -> ToolOutcome:
    """Stamp a refreshable artifact with `{tool, params}` so the cockpit can
    offer "refresh in place" controls. No-op when there's no dict artifact."""
    artifact = outcome.get("artifact")
    if isinstance(artifact, dict):
        artifact["tool"] = plan.tool
        artifact["params"] = plan_input_summary(plan)
    return outcome


def execute_plan(tools: AssistantTools, plan: AssistantPlan) -> ToolOutcome:
    """Dispatch one plan step to its tool. Shared by the single-agent loop and
    the multi-agent specialists so the tool wiring lives in exactly one place."""
    t = plan.tool
    if t == "kg_search":
        return tools.kg_search(
            query=plan.query or "", country=plan.country, asset_class=plan.assetClass,
            limit=plan.limit or 20,
        )
    if t == "kg_stats":
        return tools.kg_stats()
    if t == "kg_subgraph":
        return _with_provenance(tools.kg_subgraph(
            country=plan.country, asset_class=plan.assetClass, predicates=plan.predicates,
            min_confidence=plan.min_confidence, limit=plan.limit,
        ), plan)
    if t == "chart_kg_distribution":
        return _with_provenance(tools.chart_kg_distribution(dimension=plan.dimension or "country"), plan)
    if t == "chart_kg_growth":
        return _with_provenance(tools.chart_kg_growth(), plan)
    if t == "entities_map":
        return _with_provenance(
            tools.entities_map(country=plan.country, asset_class=plan.assetClass, limit=plan.limit), plan
        )
    if t == "compare_entities":
        return _with_provenance(
            tools.compare_entities(country=plan.country, asset_class=plan.assetClass, limit=plan.limit), plan
        )
    if t == "kg_query_artifact":
        return _with_provenance(tools.kg_query_artifact(
            country=plan.country, asset_class=plan.assetClass, predicates=plan.predicates
        ), plan)
    if t == "rag_retrieve":
        return tools.rag_retrieve(query=plan.query or "", k=plan.k or 5)
    if t == "web_search":
        return tools.web_search(query=plan.query or "", k=plan.k or 5)
    if t == "swarm_status":
        return tools.swarm_status()
    if t == "trigger_swarm_run":
        return tools.trigger_swarm_run(
            countries=plan.countries,
            provider=plan.provider or "deepseek",
            mode=plan.mode or "live",
            workers=plan.workers or 1,
            hours=plan.hours or 12.0,
        )
    if t == "simulate_blend":
        return tools.simulate_blend(
            primary_area_sqm=plan.primary_area_sqm, secondary_area_sqm=plan.secondary_area_sqm
        )
    if t == "project_ci":
        return tools.project_ci(
            site_scale=plan.site_scale,
            mean_access_km=plan.mean_access_km,
            market_access_km=plan.market_access_km,
            servicing_offset_pct=plan.servicing_offset_pct,
            secondary_use_ratio=plan.secondary_use_ratio,
        )
    if t == "carbon_economics":
        return tools.carbon_economics(
            site_scale=plan.site_scale,
            mean_access_km=plan.mean_access_km,
            market_access_km=plan.market_access_km,
            servicing_offset_pct=plan.servicing_offset_pct,
            secondary_use_ratio=plan.secondary_use_ratio,
        )
    if t == "compose_report":
        return tools.compose_report(
            title=plan.report_title or "Report",
            sections=[s.model_dump() for s in (plan.report_sections or [])],
        )
    if t == "hybrid_graphrag_search":
        return tools.hybrid_graphrag_search(
            query=plan.query or "",
            entity_type=plan.assetClass,  # reuse assetClass field for entity_type filter
            asset_class=plan.assetClass,
            top_k=plan.k or plan.limit or 5,
        )
    return {"observation": f"Unknown tool {t!r}.", "artifact": None, "citations": []}


def _use_native_tools() -> bool:
    """Drive the assistant turn via the provider layer's native tool-use loop
    (`run_agent`) instead of the structured-output `AssistantPlan` loop.

    Phase 1D (agent-backbone); default OFF ⇒ the structured loop (unchanged). Only
    engaged when the built provider also reports ``supports_tools``."""
    import os

    return os.getenv("REOS_ASSISTANT_NATIVE_TOOLS", "0").strip().lower() in {
        "1", "true", "yes", "on", "enabled",
    }


# Native tool schemas for the AssistantTools methods — the same tools the
# structured `AssistantPlan` loop dispatches, declared as JSON-Schema so the model
# can call them natively. All args are optional (the tools validate/default).
_STR = {"type": "string"}
_INT = {"type": "integer"}
_NUM = {"type": "number"}
_STR_ARR = {"type": "array", "items": {"type": "string"}}
_NATIVE_TOOL_SCHEMAS: dict[str, tuple[str, dict[str, Any]]] = {
    "hybrid_graphrag_search": (
        "PREFERRED FIRST TOOL — fuse KG traversal + vector RAG + hybrid embeddings for land-intelligence questions.",
        {"query": _STR, "assetClass": _STR, "k": _INT},
    ),
    "kg_search": (
        "Find entities in the knowledge graph by name/facet.",
        {"query": _STR, "country": _STR, "assetClass": _STR, "limit": _INT},
    ),
    "kg_stats": ("Headline KG counts (by assetClass/country/relation/type) + growth.", {}),
    "kg_subgraph": (
        "Render a GRAPH artifact of a KG slice.",
        {"country": _STR, "assetClass": _STR, "predicates": _STR_ARR, "min_confidence": _NUM, "limit": _INT},
    ),
    "chart_kg_distribution": (
        "Render a BAR CHART of KG counts by a dimension.",
        {"dimension": {"type": "string", "enum": ["country", "assetClass", "predicate", "entityType"]}},
    ),
    "chart_kg_growth": ("Render a LINE CHART of cumulative KG growth over runs.", {}),
    "entities_map": (
        "Render a MAP artifact of geolocated parcels.",
        {"country": _STR, "assetClass": _STR, "limit": _INT},
    ),
    "compare_entities": (
        "Render a sortable TABLE comparing top entities by investment score.",
        {"country": _STR, "assetClass": _STR, "limit": _INT},
    ),
    "kg_query_artifact": (
        "Render the Cypher for a KG slice (transparency).",
        {"country": _STR, "assetClass": _STR, "predicates": _STR_ARR},
    ),
    "rag_retrieve": (
        "Retrieve passages from the Corporate land knowledge base.",
        {"query": _STR, "k": _INT},
    ),
    "web_search": ("External web search for market/regulatory intel (cited).", {"query": _STR, "k": _INT}),
    "swarm_status": ("Current autonomous-swarm posture + latest cycle.", {}),
    "trigger_swarm_run": (
        "Trigger a country-scoped autonomous land-discovery swarm run.",
        {"countries": _STR_ARR, "provider": _STR, "mode": _STR, "workers": _INT, "hours": _NUM},
    ),
    "simulate_blend": (
        "Land-assembly GDV / development-margin projection for a primary+secondary parcel-area mix.",
        {"primary_area_sqm": _NUM, "secondary_area_sqm": _NUM},
    ),
    "project_ci": (
        "Site-development-score / marketability projection.",
        {
            "site_scale": _NUM, "mean_access_km": _NUM, "market_access_km": _NUM,
            "servicing_offset_pct": _NUM, "secondary_use_ratio": _NUM,
        },
    ),
    "carbon_economics": (
        "Development-incentive signal projection.",
        {
            "site_scale": _NUM, "mean_access_km": _NUM, "market_access_km": _NUM,
            "servicing_offset_pct": _NUM, "secondary_use_ratio": _NUM,
        },
    ),
    "compose_report": (
        "Render a structured REPORT artifact.",
        {
            "report_title": _STR,
            "report_sections": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {"heading": _STR, "body": _STR},
                },
            },
        },
    ),
}
_ASSISTANT_TOOL_NAMES: frozenset[str] = frozenset(_NATIVE_TOOL_SCHEMAS)

_NATIVE_SYSTEM = (
    "You are the senior analyst brain of the Platform LandIntel platform assistant, specializing in "
    "land-asset discovery, parcel valuation, zoning catalysts, and spatial real-estate intelligence.\n"
    "Use the available tools to gather grounded evidence for the user's question. You may call several "
    "tools; once you have enough, STOP calling tools — the platform then synthesizes the final grounded "
    "answer from your findings. Never invent facts, numbers, or capabilities.\n\n"
    "TOOL SEQUENCING & ESCALATION:\n"
    "- HYBRID SEARCH FIRST: for any land-intelligence question, try `hybrid_graphrag_search` first.\n"
    "- Development & siting: call `simulate_blend` for GDV / development-margin BEFORE `project_ci` or `carbon_economics`.\n"
    "- Geographic sourcing: `kg_stats` → `kg_subgraph` → `entities_map` to evaluate a country's available land.\n"
    "- Fail-soft escalation: if a search returns nothing, broaden the query or try `web_search`; don't stop empty.\n"
    "- Swarm posture: use `swarm_status` for run status; `trigger_swarm_run` when a country's data is stale/missing.\n"
    "- Empty KG: check `kg_stats` before complex queries; if the KG is empty, say so and suggest `trigger_swarm_run`."
)


class PlatformAssistant:
    """Grounded, tool-calling conversational agent. Yields event dicts:
    ``thought`` · ``tool_call`` · ``tool_result`` · ``artifact`` · ``token`` ·
    ``citations`` · ``done`` · ``error``.

    Phase 1D: when ``REOS_ASSISTANT_NATIVE_TOOLS=1`` and the built provider
    supports native tool-use, the turn is driven by the provider layer's
    ``run_agent`` loop; otherwise the structured-output `AssistantPlan` loop runs
    (the default / fallback). Both emit the same SSE event surface."""

    def __init__(
        self,
        *,
        provider: str = "auto",
        model: str | None = None,
        tools: AssistantTools | None = None,
        planner: Any | None = None,
        synthesizer: Any | None = None,
        native_provider: Any | None = None,
        max_steps: int = MAX_STEPS,
    ) -> None:
        self.provider = provider
        self._model = model
        self.tools = tools or AssistantTools()
        self._planner = planner
        self._synth = synthesizer
        self._native_prov = native_provider
        self.max_steps = max_steps

    # ── model accessors (lazy) ───────────────────────────────────────────
    def _planner_model(self) -> Any:
        if self._planner is None:
            self._planner = _make_model(self.provider, temperature=0.0, model=self._model)
        return self._planner

    def _synth_model(self) -> Any:
        if self._synth is None:
            self._synth = _make_model(self.provider, temperature=0.3, model=self._model)
        return self._synth

    # ── helpers ───────────────────────────────────────────────────────────
    @staticmethod
    def _conversation_text(messages: list[dict[str, Any]]) -> str:
        lines = []
        for m in messages:
            role = str(m.get("role") or "user").upper()
            content = str(m.get("content") or "").strip()
            if content:
                lines.append(f"{role}: {content}")
        return "\n".join(lines)

    def _execute(self, plan: AssistantPlan) -> ToolOutcome:
        return execute_plan(self.tools, plan)

    @staticmethod
    def _input_summary(plan: AssistantPlan) -> dict[str, Any]:
        return plan_input_summary(plan)

    def _plan(self, messages: list[dict[str, Any]], scratchpad: list[str]) -> AssistantPlan:
        from langchain_core.messages import HumanMessage, SystemMessage

        findings = "\n\n".join(scratchpad) if scratchpad else "(no findings yet)"
        human = (
            f"Conversation so far:\n{self._conversation_text(messages)}\n\n"
            f"Findings gathered so far:\n{findings}\n\n"
            "Choose the next tool, or 'final' if you can now answer."
        )
        planner = self._planner_model().with_structured_output(AssistantPlan)
        return planner.invoke([SystemMessage(content=_PLANNER_SYSTEM), HumanMessage(content=human)])

    def _synth_messages(self, messages: list[dict[str, Any]], scratchpad: list[str]) -> list[Any]:
        from langchain_core.messages import HumanMessage

        from src.agentic_layer.claude_provider import cached_system_message

        findings = "\n\n".join(scratchpad) if scratchpad else "(no tool findings — answer from the conversation)"
        human = (
            f"Findings from tools:\n{findings}\n\n"
            f"Conversation:\n{self._conversation_text(messages)}\n\n"
            "Write the answer now."
        )
        # The synthesis tier defaults to Claude (Opus 4.8) — opt its system prompt
        # into Anthropic prompt caching. `cached_system_message` self-gates on the
        # per-model cache floor (returns a plain string below it), so it is a no-op
        # on the DeepSeek provider path and only adds a cache breakpoint on Claude.
        return [cached_system_message(_SYNTH_SYSTEM), HumanMessage(content=human)]

    def _synthesize(self, messages: list[dict[str, Any]], scratchpad: list[str]) -> str:
        """Non-streaming synthesis (joins the streamed deltas) — kept for callers
        that want the whole answer string."""
        return "".join(stream_text(self._synth_model(), self._synth_messages(messages, scratchpad)))

    # ── native tool-use (Phase 1D; flag-gated) ────────────────────────────
    def _native_provider(self) -> Any | None:
        """The unified-provider-layer `AIProvider` for the native tool-use loop
        (or an injected one for tests). ``None`` ⇒ fall back to the structured loop."""
        if self._native_prov is not None:
            return self._native_prov
        try:
            from src.agentic_layer.providers.factory import build_provider

            self._native_prov = build_provider(role="assistant", temperature=0.0)
        except Exception as exc:  # noqa: BLE001 — no key / provider → structured loop
            logger.warning("Assistant native provider unavailable (%s); using structured loop.", exc)
            self._native_prov = None
        return self._native_prov

    def _native_toolspecs(self) -> list[Any]:
        """`ToolSpec`s for the AssistantTools methods + any MCP tools (best-effort)."""
        from src.agentic_layer.providers.tooling import ToolSpec

        specs: list[Any] = [
            ToolSpec(
                name=name,
                description=desc,
                input_schema={"type": "object", "properties": props},
            )
            for name, (desc, props) in _NATIVE_TOOL_SCHEMAS.items()
        ]
        seen = {s.name for s in specs}
        try:
            from src.agentic_layer.assistant.mcp_host import get_mcp_host

            for t in get_mcp_host().list_tools():
                name = str(t.get("name") or "")
                if not name or name in seen:
                    continue
                schema = t.get("inputSchema") or {"type": "object", "properties": {}}
                specs.append(ToolSpec(name=name, description=str(t.get("description") or ""), input_schema=schema))
                seen.add(name)
        except Exception as exc:  # noqa: BLE001 — MCP discovery is best-effort
            logger.debug("Native tool-use: MCP tool discovery skipped (%s).", exc)
        return specs

    def _native_execute(self, call: Any) -> ToolOutcome:
        """Map a neutral `ToolCall` to the existing Python tool (via `execute_plan`)
        or an MCP call, returning a `ToolOutcome`."""
        name = str(getattr(call, "name", "") or "")
        args = dict(getattr(call, "arguments", {}) or {})
        if name in _ASSISTANT_TOOL_NAMES:
            try:
                plan = AssistantPlan(tool=name, **args)  # type: ignore[arg-type]
            except Exception:  # noqa: BLE001 — bad/typed args → run with defaults
                plan = AssistantPlan(tool=name)  # type: ignore[arg-type]
            return execute_plan(self.tools, plan)
        from src.agentic_layer.assistant.mcp_host import get_mcp_host

        res = get_mcp_host().call_tool(name, args)
        if res.get("ok"):
            return {"observation": f"{name}({args}) → {res['result']}", "artifact": None, "citations": []}
        return {"observation": f"{name} unavailable: {res.get('error')}", "artifact": None, "citations": []}

    def _stream_native(self, messages: list[dict[str, Any]], provider: Any) -> Iterator[dict[str, Any]]:
        """Drive the turn with the provider layer's native tool-use `run_agent`
        loop, bridging its async dispatch to this sync SSE generator via a queue.
        Preserves the same event surface as the structured loop."""
        import queue as _queue
        import threading

        from src.agentic_layer.providers.tooling import ToolResult, UserMsg

        q: _queue.Queue[Any] = _queue.Queue()
        sentinel = object()
        citations: list[dict[str, Any]] = []
        scratchpad: list[str] = []
        toolspecs = self._native_toolspecs()

        def _dispatch(call: Any) -> Any:
            # `call.id` correlates parallel same-name native tool calls with their
            # results (the FE folds by id first, name-match as the fallback).
            call_id = getattr(call, "id", None)
            q.put({"type": "tool_call", "tool": call.name, "input": dict(call.arguments or {}), "id": call_id})
            outcome = self._native_execute(call)
            obs = str(outcome.get("observation") or "")
            q.put({"type": "tool_result", "tool": call.name, "summary": obs.split("\n", 1)[0], "id": call_id})
            if outcome.get("artifact"):
                q.put({"type": "artifact", "artifact": outcome["artifact"]})
            citations.extend(outcome.get("citations") or [])
            scratchpad.append(f"[{call.name}] {obs}")
            return ToolResult(call_id=call.id, content=obs)

        def _worker() -> None:
            import asyncio

            from src.agentic_layer.providers.agent_loop import run_agent

            try:
                transcript = [UserMsg(content=self._conversation_text(messages))]
                asyncio.run(
                    run_agent(
                        provider,
                        system=_NATIVE_SYSTEM,
                        transcript=transcript,
                        tools=toolspecs,
                        dispatch=_dispatch,
                        max_steps=self.max_steps,
                    )
                )
                for delta in stream_text(self._synth_model(), self._synth_messages(messages, scratchpad)):
                    q.put({"type": "token", "text": delta})
                if citations:
                    q.put({"type": "citations", "citations": _dedupe_citations(citations)})
            except Exception as exc:  # noqa: BLE001 — never leak a 500 mid-stream
                logger.exception("Assistant native tool loop failed")
                q.put({"type": "error", "message": str(exc)})
            finally:
                q.put({"type": "done"})
                q.put(sentinel)

        thread = threading.Thread(target=_worker, daemon=True)
        thread.start()
        while True:
            ev = q.get()
            if ev is sentinel:
                break
            yield ev
        thread.join()

    # ── main loop ─────────────────────────────────────────────────────────
    def stream(self, messages: list[dict[str, Any]]) -> Iterator[dict[str, Any]]:
        if not messages or not any(str(m.get("content") or "").strip() for m in messages):
            yield {"type": "error", "message": "Empty message."}
            yield {"type": "done"}
            return

        if _use_native_tools():
            provider = self._native_provider()
            if provider is not None and getattr(provider, "supports_tools", False):
                yield from self._stream_native(messages, provider)
                return

        scratchpad: list[str] = []
        citations: list[dict[str, Any]] = []
        try:
            for _ in range(self.max_steps):
                try:
                    plan = self._plan(messages, scratchpad)
                except Exception as exc:  # noqa: BLE001 — degrade to direct synthesis
                    logger.warning("Assistant planner failed (%s); answering directly.", exc)
                    break
                if plan.thought:
                    yield {"type": "thought", "text": plan.thought}
                if plan.tool == "final":
                    break
                yield {"type": "tool_call", "tool": plan.tool, "input": self._input_summary(plan)}
                outcome = self._execute(plan)
                first_line = outcome["observation"].split("\n", 1)[0]
                yield {"type": "tool_result", "tool": plan.tool, "summary": first_line}
                if outcome["artifact"]:
                    yield {"type": "artifact", "artifact": outcome["artifact"]}
                citations.extend(outcome["citations"])
                scratchpad.append(f"[{plan.tool}] {outcome['observation']}")

            for delta in stream_text(self._synth_model(), self._synth_messages(messages, scratchpad)):
                yield {"type": "token", "text": delta}
            if citations:
                yield {"type": "citations", "citations": _dedupe_citations(citations)}
            yield {"type": "done"}
        except Exception as exc:  # noqa: BLE001 — never leak a 500 mid-stream
            logger.exception("Assistant stream failed")
            yield {"type": "error", "message": str(exc)}
            yield {"type": "done"}


__all__ = ["PlatformAssistant", "AssistantPlan", "ReportSection"]
