"""Multi-agent conversation orchestrator (Supervisor → specialists → synthesis).

A supervisor (Claude Opus, structured-output) reads the conversation + the
findings gathered so far and routes each round to ONE specialist
(`kg_analyst` / `research` / `financial` / `report`) with a sub-instruction,
reflecting between rounds; when it decides `final`, a premium synthesis writes
the grounded answer from every specialist's observations. The supervisor's
choices and each specialist's tool steps + artifacts stream to the cockpit, with
`agent_start` / `agent_end` events bracketing each specialist (carrying a model
badge), so the multi-agent reasoning is visible.

Grounded in the orchestrator-led / plan-then-execute literature; reuses the
single-agent machinery (tools, plan execution, synthesis) so behaviour stays
consistent. Degrades to the single-agent `PlatformAssistant` if the supervisor
is unavailable — the chat never breaks.
"""

from __future__ import annotations

import logging
from collections.abc import Iterator
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from src.agentic_layer.assistant.agent import (
    PlatformAssistant,
    _dedupe_citations,
    stream_text,
)
from src.agentic_layer.assistant.specialists import (
    SPECIALISTS,
    SpecialistAgent,
    build_specialist_model,
)
from src.agentic_layer.assistant.tools import AssistantTools

logger = logging.getLogger(__name__)

MAX_ROUNDS = 4
AgentName = Literal["kg_analyst", "research", "financial", "report", "final"]


class SupervisorDecision(BaseModel):
    """One routing step: which specialist runs next (or `final` to answer)."""

    model_config = ConfigDict(extra="ignore")

    thought: str = Field(default="", description="one sentence on the routing choice")
    next_agent: AgentName = Field(description="the specialist to run next, or 'final'")
    instruction: str = Field(default="", description="the sub-task for that specialist")


def _supervisor_catalog() -> str:
    return "\n".join(f"- {s.name}: {s.label} — {s.persona.split('.')[0]}." for s in SPECIALISTS.values())


def _build_supervisor_system() -> str:
    from src.agentic_layer.assistant.skills import supervisor_skill_hint

    return (
        "You are the orchestrator of the Platform LandIntel assistant. Route the user's "
        "question to the SINGLE best specialist each round, giving a focused sub-instruction; "
        "reflect on what's been gathered and route again if more is needed, or choose 'final' "
        "once the findings can answer the question. Don't re-run a specialist that already "
        "answered its part.\n\nSpecialists:\n" + _supervisor_catalog()
        + "\n\nRecognised skills (follow the playbook's specialist sequence when the user asks "
        "for one):\n" + supervisor_skill_hint()
    )


_SUPERVISOR_SYSTEM = _build_supervisor_system()

_SYNTH_SYSTEM = (
    "You are the Platform LandIntel platform assistant. Compose the final answer for "
    "the user, professionally and concisely, grounded ONLY in the specialists' findings "
    "below. Cite entities and sources by name. Refer to any chart/graph/map/table/report "
    "artifacts that were produced. Never invent facts, numbers, or capabilities."
)


class ConversationOrchestrator:
    """Supervisor + specialist sub-agents. `stream()` yields the SSE event dicts
    (incl. `agent_start`/`agent_end`); everything is injectable for tests."""

    def __init__(
        self,
        *,
        provider: str = "auto",
        tools: AssistantTools | None = None,
        supervisor: Any | None = None,
        synthesizer: Any | None = None,
        specialist_agents: dict[str, SpecialistAgent] | None = None,
        max_rounds: int = MAX_ROUNDS,
    ) -> None:
        self.provider = provider
        self.tools = tools or AssistantTools()
        self._supervisor = supervisor
        self._synth = synthesizer
        self._specialists = specialist_agents
        self.max_rounds = max_rounds

    def _supervisor_model(self) -> Any:
        if self._supervisor is None:
            self._supervisor, _ = build_specialist_model("premium", self.provider, temperature=0.0)
        return self._supervisor

    def _synth_model(self) -> Any:
        if self._synth is None:
            # Synthesis tier = the most capable writer (Claude Fable 5 by default).
            self._synth, _ = build_specialist_model("synthesis", self.provider, temperature=0.3)
        return self._synth

    def _specialist(self, name: str) -> SpecialistAgent:
        if self._specialists and name in self._specialists:
            return self._specialists[name]
        return SpecialistAgent(SPECIALISTS[name], provider=self.provider, tools=self.tools)

    def _decide(self, messages: list[dict[str, Any]], scratchpad: list[str]) -> SupervisorDecision:
        from langchain_core.messages import HumanMessage, SystemMessage

        convo = PlatformAssistant._conversation_text(messages)
        findings = "\n\n".join(scratchpad) if scratchpad else "(no specialist has run yet)"
        human = (
            f"Conversation:\n{convo}\n\nFindings gathered so far:\n{findings}\n\n"
            "Pick the next specialist + a one-line sub-instruction, or 'final' to answer now."
        )
        supervisor = self._supervisor_model().with_structured_output(SupervisorDecision)
        return supervisor.invoke([SystemMessage(content=_SUPERVISOR_SYSTEM), HumanMessage(content=human)])

    def _synth_messages(self, messages: list[dict[str, Any]], scratchpad: list[str]) -> list[Any]:
        from langchain_core.messages import HumanMessage, SystemMessage

        convo = PlatformAssistant._conversation_text(messages)
        findings = "\n\n".join(scratchpad) if scratchpad else "(no findings — answer from the conversation)"
        human = f"Specialist findings:\n{findings}\n\nConversation:\n{convo}\n\nWrite the answer now."
        return [SystemMessage(content=_SYNTH_SYSTEM), HumanMessage(content=human)]

    def _synthesize(self, messages: list[dict[str, Any]], scratchpad: list[str]) -> str:
        return "".join(stream_text(self._synth_model(), self._synth_messages(messages, scratchpad)))

    def stream(self, messages: list[dict[str, Any]]) -> Iterator[dict[str, Any]]:
        if not messages or not any(str(m.get("content") or "").strip() for m in messages):
            yield {"type": "error", "message": "Empty message."}
            yield {"type": "done"}
            return

        last_user = next(
            (str(m.get("content")) for m in reversed(messages) if m.get("role") == "user"), ""
        )
        scratchpad: list[str] = []
        citations: list[dict[str, Any]] = []
        try:
            first_round = True
            for _ in range(self.max_rounds):
                try:
                    decision = self._decide(messages, scratchpad)
                except Exception as exc:  # noqa: BLE001
                    if first_round:
                        # Supervisor unavailable → fall back to the proven single agent.
                        logger.warning("Supervisor failed (%s); degrading to single agent.", exc)
                        yield from PlatformAssistant(provider=self.provider, tools=self.tools).stream(messages)
                        return
                    break
                first_round = False
                if decision.thought:
                    yield {"type": "thought", "text": decision.thought}
                if decision.next_agent == "final" or decision.next_agent not in SPECIALISTS:
                    break
                spec = SPECIALISTS[decision.next_agent]
                agent = self._specialist(decision.next_agent)
                yield {
                    "type": "agent_start",
                    "agent": spec.name,
                    "label": spec.label,
                    "model": agent.model_label,
                }
                for ev in agent.stream(messages, decision.instruction or last_user):
                    if ev.get("type") == "_specialist_done":
                        scratchpad.extend(ev.get("observations") or [])
                        citations.extend(ev.get("citations") or [])
                    else:
                        yield ev
                yield {"type": "agent_end", "agent": spec.name}

            for delta in stream_text(self._synth_model(), self._synth_messages(messages, scratchpad)):
                yield {"type": "token", "text": delta}
            if citations:
                yield {"type": "citations", "citations": _dedupe_citations(citations)}
            yield {"type": "done"}
        except Exception as exc:  # noqa: BLE001 — never leak a 500 mid-stream
            logger.exception("Orchestrator stream failed")
            yield {"type": "error", "message": str(exc)}
            yield {"type": "done"}


__all__ = ["ConversationOrchestrator", "SupervisorDecision"]
