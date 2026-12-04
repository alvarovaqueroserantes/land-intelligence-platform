"""Conversational specialists for the multi-agent orchestrator.

Each specialist is a focused ReAct *worker*: it runs a short structured-output
tool loop over a **restricted** toolset, streams its tool steps + artifacts, and
returns its observations — but it does NOT write the final prose (the
orchestrator's synthesis owns that, grounded in every specialist's findings).

Workers reuse the single-agent machinery (`AssistantPlan`, `execute_plan`,
`plan_input_summary`, `AssistantTools`) so the tool wiring lives in one place.
Model tier per specialist via `build_specialist_model`: `reason` → DeepSeek (the
cheap high-reasoning tier, graceful Claude fallback), `premium` → Claude Opus.
"""

from __future__ import annotations

import logging
from collections.abc import Iterator
from dataclasses import dataclass
from typing import Any

from src.agentic_layer.assistant.agent import (
    AssistantPlan,
    execute_plan,
    plan_input_summary,
)
from src.agentic_layer.assistant.tools import AssistantTools

logger = logging.getLogger(__name__)

SPECIALIST_MAX_STEPS = 3


def _catalog_governs_assistant() -> bool:
    from src.runtime.backbone_flags import backbone_flag_enabled

    return backbone_flag_enabled("REOS_CATALOG_GOVERNS_ASSISTANT")


def _catalog_specialist(name: str) -> Any | None:
    """The resolved catalog definition for an orchestrator specialist, or None
    (flag OFF / not catalogued). Fail-soft — never breaks a chat turn."""
    if not _catalog_governs_assistant():
        return None
    try:
        from src.agentic_layer.assistant.swarm.registry import resolved_definition

        return resolved_definition(name)
    except Exception:  # noqa: BLE001
        return None


def build_specialist_model(tier: str, provider: str, *, temperature: float = 0.0) -> tuple[Any, str]:
    """Map an assistant tier to a concrete model `(model, label)` via the central
    model-tier table (`assistant/model_tiers.py`):

    - `premium`/`planner` → planner tier (Claude Opus 4.8 — reliable structured routing),
    - `synthesis` → synthesis tier (Claude Fable 5 — the most capable writer),
    - `reason` → reason tier (DeepSeek V4 Pro).

    The `provider` toggle overrides: `claude` keeps the worker (`reason`) tier on
    Claude Sonnet; `deepseek` forces every tier onto DeepSeek (V4 Pro)."""
    provider = (provider or "auto").strip().lower()
    from src.agentic_layer.assistant.model_tiers import build_tier_model

    # `deepseek` forces every tier onto the DeepSeek worker model; otherwise the
    # configured tiers are authoritative (planner=Opus, reason=DeepSeek V4 Pro,
    # synthesis=Fable 5). The provider toggle must NOT silently downgrade workers —
    # the best models are the default. To run all-Claude workers, set
    # REOS_ASSISTANT_REASON_MODEL=claude-sonnet-4-6.
    if provider == "deepseek":
        tm = build_tier_model("reason", temperature=temperature)
        return tm.model, tm.label
    mapped = {"premium": "planner", "planner": "planner", "synthesis": "synthesis"}.get(tier, "reason")
    tm = build_tier_model(mapped, temperature=temperature)
    return tm.model, tm.label


@dataclass(frozen=True)
class Specialist:
    name: str
    label: str
    persona: str
    tools: tuple[str, ...]
    tier: str  # "reason" | "premium"


SPECIALISTS: dict[str, Specialist] = {
    "kg_analyst": Specialist(
        name="kg_analyst",
        label="KG Analyst",
        persona=(
            "You are the KG Analyst. You search, traverse and visualise the cross-run "
            "knowledge graph (entities, relationships, clusters). Use kg_search/kg_stats to "
            "ground facts; emit a graph/chart/map/table or the Cypher when it clarifies."
        ),
        tools=(
            "kg_search", "kg_stats", "kg_subgraph", "chart_kg_distribution",
            "chart_kg_growth", "entities_map", "kg_query_artifact",
        ),
        tier="reason",
    ),
    "research": Specialist(
        name="research",
        label="Research & RAG",
        persona=(
            "You are the Research analyst. Gather external + internal intelligence: "
            "web_search for market/regulatory data and rag_retrieve for the Corporate "
            "knowledge base. Always prefer cited evidence over assumption."
        ),
        tools=("web_search", "rag_retrieve"),
        tier="reason",
    ),
    "financial": Specialist(
        name="financial",
        label="Financial & Simulation",
        persona=(
            "You are the Financial analyst for Platform LandIntel. Answer quantitatively using the platform's "
            "real data: compare_entities for parcel comparison tables, kg_stats for portfolio "
            "shape, simulate_blend for GDV / development-margin projection, swarm_status for "
            "discovery posture, and web_search for market/cost intel. Be precise; never "
            "invent figures."
        ),
        tools=(
            "compare_entities", "kg_stats", "kg_search", "simulate_blend",
            "swarm_status", "chart_kg_distribution", "web_search",
        ),
        tier="reason",
    ),
    "report": Specialist(
        name="report",
        label="Report & Viz writer",
        persona=(
            "You are the Report writer. Compose investment memos / multi-section reports and "
            "the visual artifacts (charts, maps, tables) to support them. Produce a "
            "compose_report artifact plus the most relevant chart/map/table."
        ),
        tools=(
            "compose_report", "compare_entities", "chart_kg_distribution",
            "chart_kg_growth", "entities_map", "kg_search",
        ),
        tier="premium",
    ),
}


class SpecialistAgent:
    """A focused ReAct worker for one `Specialist`. `stream()` yields the usual
    event dicts (thought / tool_call / tool_result / artifact) plus a terminal
    private ``_specialist_done`` carrying its observations/artifacts/citations for
    the orchestrator (which strips it from the SSE stream)."""

    def __init__(
        self,
        spec: Specialist,
        *,
        provider: str = "auto",
        tools: AssistantTools | None = None,
        planner: Any | None = None,
        max_steps: int = SPECIALIST_MAX_STEPS,
    ) -> None:
        self.spec = spec
        self.provider = provider
        self.tools = tools or AssistantTools()
        self._planner = planner
        self._label: str | None = "injected" if planner is not None else None
        self.max_steps = max_steps

    def _planner_model(self) -> Any:
        if self._planner is None:
            tier = self.spec.tier
            # Flag-gated catalog tier governance: map the definition's canonical
            # tier back to the specialist tier vocabulary (high → premium, else
            # reason), preserving the `provider` toggle. Flag OFF → spec.tier.
            defn = _catalog_specialist(self.spec.name)
            if defn is not None:
                tier = "premium" if defn.tier == "high" else "reason"
            self._planner, self._label = build_specialist_model(tier, self.provider, temperature=0.0)
        return self._planner

    @property
    def model_label(self) -> str:
        if self._label is None:
            self._planner_model()
        return self._label or self.spec.tier

    def _plan(
        self, messages: list[dict[str, Any]], instruction: str, observations: list[str]
    ) -> AssistantPlan:
        from langchain_core.messages import HumanMessage, SystemMessage

        tool_list = ", ".join(self.spec.tools)
        # Flag-gated catalog prompt governance: a full override replaces the
        # persona, an additive `role` is prepended. Flag OFF → spec.persona.
        persona = self.spec.persona
        defn = _catalog_specialist(self.spec.name)
        if defn is not None:
            if defn.system_prompt is not None:
                persona = defn.system_prompt
            if defn.role:
                persona = f"{defn.role}\n\n{persona}"
        system = (
            f"{persona}\n\nYou may ONLY use these tools: {tool_list}. "
            "Call ONE tool per step to gather grounded evidence for your assigned sub-task, "
            "or set tool='final' when you have gathered enough. Keep 'thought' to one sentence."
        )
        from src.agentic_layer.assistant.agent import PlatformAssistant

        convo = PlatformAssistant._conversation_text(messages)
        findings = "\n\n".join(observations) if observations else "(nothing yet)"
        human = (
            f"Conversation:\n{convo}\n\nYour sub-task: {instruction}\n\n"
            f"What you've gathered so far:\n{findings}\n\nChoose the next tool or 'final'."
        )
        planner = self._planner_model().with_structured_output(AssistantPlan)
        return planner.invoke([SystemMessage(content=system), HumanMessage(content=human)])

    def stream(self, messages: list[dict[str, Any]], instruction: str) -> Iterator[dict[str, Any]]:
        observations: list[str] = []
        artifacts: list[dict[str, Any]] = []
        citations: list[dict[str, Any]] = []
        for _ in range(self.max_steps):
            try:
                plan = self._plan(messages, instruction, observations)
            except Exception as exc:  # noqa: BLE001 — end this specialist gracefully
                logger.warning("Specialist %s planner failed: %s", self.spec.name, exc)
                break
            if plan.thought:
                yield {"type": "thought", "text": plan.thought}
            # Respect the allow-list: an off-list tool ends the specialist.
            if plan.tool == "final" or plan.tool not in self.spec.tools:
                break
            yield {"type": "tool_call", "tool": plan.tool, "input": plan_input_summary(plan)}
            outcome = execute_plan(self.tools, plan)
            yield {
                "type": "tool_result",
                "tool": plan.tool,
                "summary": outcome["observation"].split("\n", 1)[0],
            }
            if outcome["artifact"]:
                artifacts.append(outcome["artifact"])
                yield {"type": "artifact", "artifact": outcome["artifact"]}
            citations.extend(outcome["citations"])
            observations.append(f"[{plan.tool}] {outcome['observation']}")
        yield {
            "type": "_specialist_done",
            "observations": observations,
            "artifacts": artifacts,
            "citations": citations,
        }


__all__ = ["Specialist", "SpecialistAgent", "SPECIALISTS", "build_specialist_model"]
