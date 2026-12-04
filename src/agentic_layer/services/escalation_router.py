"""W12 — LLM escalation router (Haiku → Sonnet only when confidence is low).

the operator's comment #12: "How can we use all available Claude tokens and
avoid expensive tokens via APIs?"

Strategy: for every candidate qualification call, try a cheap model
(Claude Haiku) first. If the result is confident enough (score ≥
threshold), keep it. If not, escalate to the expensive model (Claude
Sonnet) with the Haiku output as additional context (cache-eligible).

Expected savings: Haiku is ~20 % of Sonnet's cost; when ~80 % of calls
pass Haiku-only, the total LLM spend drops ~65–70 %.

Public surface
==============
``EscalationRouter(triage_client, expensive_client, threshold=0.6).qualify(payload, system_message, user_text)``
    Returns a typed ``EscalationResult`` carrying the verdict + which
    tier produced it.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Iterable, Protocol


class _LLMClient(Protocol):
    """Minimal protocol the router needs — any client with .invoke([msgs])."""

    def invoke(self, messages: list[Any]) -> Any: ...


@dataclass(frozen=True)
class EscalationResult:
    verdict: Any                        # whatever the LLM returned (BaseModel, dict, etc.)
    tier_used: str                      # "haiku" | "sonnet" | "haiku_only" (forced)
    triage_attempted: bool
    escalation_triggered: bool
    reason: str
    haiku_confidence: float | None = None
    haiku_warnings_count: int = 0


def _extract_confidence(verdict: Any) -> float | None:
    """Pull a confidence score 0–1 out of a verdict object."""
    if verdict is None:
        return None
    if hasattr(verdict, "confidence_score"):
        try:
            return float(verdict.confidence_score)
        except (TypeError, ValueError):
            return None
    if isinstance(verdict, dict):
        for key in ("confidence_score", "confidence"):
            if key in verdict:
                try:
                    return float(verdict[key])
                except (TypeError, ValueError):
                    return None
    return None


def _extract_warnings(verdict: Any) -> list[str]:
    """Pull qualification_warning(s) out of a verdict object."""
    if verdict is None:
        return []
    raw: Iterable[Any] = []
    if hasattr(verdict, "qualification_warning"):
        raw = getattr(verdict, "qualification_warning") or []
    elif isinstance(verdict, dict):
        raw = verdict.get("qualification_warning") or []
    if isinstance(raw, str):
        raw = [raw]
    return [str(x) for x in raw if x]


class EscalationRouter:
    """Two-stage LLM router with confidence-based escalation.

    Args:
        triage_client: cheap LLM (e.g. Haiku) for first pass.
        expensive_client: precise LLM (e.g. Sonnet) for escalation.
        confidence_threshold: escalate when Haiku verdict's
            ``confidence_score < threshold`` (default 0.6).
        warning_threshold: escalate when Haiku emits ≥ this many
            ``qualification_warning`` entries (default 2).
        mode: ``"auto"`` (default) | ``"haiku_only"`` | ``"sonnet_only"``.
    """

    def __init__(
        self,
        triage_client: _LLMClient | None,
        expensive_client: _LLMClient,
        *,
        confidence_threshold: float = 0.60,
        warning_threshold: int = 2,
        mode: str = "auto",
    ):
        self.triage_client = triage_client
        self.expensive_client = expensive_client
        self.confidence_threshold = float(confidence_threshold)
        self.warning_threshold = int(warning_threshold)
        self.mode = mode if mode in {"auto", "haiku_only", "sonnet_only"} else "auto"

    def qualify(
        self,
        messages: list[Any],
        *,
        haiku_context_formatter: Callable[[Any], Any] | None = None,
    ) -> EscalationResult:
        """Route a qualification request through the appropriate tier."""
        # Forced modes
        if self.mode == "sonnet_only" or self.triage_client is None:
            verdict = self.expensive_client.invoke(messages)
            return EscalationResult(
                verdict=verdict,
                tier_used="sonnet",
                triage_attempted=False,
                escalation_triggered=False,
                reason="forced_sonnet" if self.mode == "sonnet_only" else "no_triage_client",
                haiku_confidence=None,
            )
        if self.mode == "haiku_only":
            verdict = self.triage_client.invoke(messages)
            return EscalationResult(
                verdict=verdict,
                tier_used="haiku_only",
                triage_attempted=True,
                escalation_triggered=False,
                reason="forced_haiku",
                haiku_confidence=_extract_confidence(verdict),
                haiku_warnings_count=len(_extract_warnings(verdict)),
            )

        # auto: try Haiku, then maybe escalate
        triage_verdict = self.triage_client.invoke(messages)
        confidence = _extract_confidence(triage_verdict)
        warnings = _extract_warnings(triage_verdict)
        below_threshold = (
            confidence is not None and confidence < self.confidence_threshold
        )
        too_many_warnings = len(warnings) >= self.warning_threshold

        if not below_threshold and not too_many_warnings:
            return EscalationResult(
                verdict=triage_verdict,
                tier_used="haiku",
                triage_attempted=True,
                escalation_triggered=False,
                reason="haiku_confident",
                haiku_confidence=confidence,
                haiku_warnings_count=len(warnings),
            )

        # Escalate to expensive client, passing Haiku verdict as context
        escalated_messages = list(messages)
        if haiku_context_formatter is not None:
            extra = haiku_context_formatter(triage_verdict)
            if extra is not None:
                escalated_messages.append(extra)
        verdict = self.expensive_client.invoke(escalated_messages)
        return EscalationResult(
            verdict=verdict,
            tier_used="sonnet",
            triage_attempted=True,
            escalation_triggered=True,
            reason=(
                "low_confidence" if below_threshold else "many_warnings"
            ),
            haiku_confidence=confidence,
            haiku_warnings_count=len(warnings),
        )
