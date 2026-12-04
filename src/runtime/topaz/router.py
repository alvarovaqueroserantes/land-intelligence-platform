"""Cost-aware model routing for agentic calls."""
from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from src.config.settings import utc_now_iso


def _env_flag_enabled(name: str) -> bool:
    value = os.getenv(name, "").strip().strip('"').strip("'").lower()
    return value in {"1", "true", "yes", "on", "enabled"}


@dataclass(frozen=True)
class LlmDecision:
    profile: str
    role: str
    model: str | None
    fallback_model: str | None
    routing_mode: str
    reason: str
    risk_tier: str = "standard"
    estimated_cost_usd: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "profile": self.profile,
            "role": self.role,
            "model": self.model,
            "fallbackModel": self.fallback_model,
            "routingMode": self.routing_mode,
            "reason": self.reason,
            "riskTier": self.risk_tier,
            "estimatedCostUsd": self.estimated_cost_usd,
            "createdAt": utc_now_iso(),
        }


class TopazRouter:
    PROFILE_TO_ROLE = {
        "cheap_extract": "structured",
        "fast_classify": "reasoning",
        "structured_audit": "structured",
        "reasoning": "reasoning",
        "debate": "debate",
        "narrative": "narrative",
        "frontier_math": "debate",
        "vision": "reasoning",
        "supervisor": "supervisor",
    }

    def __init__(self, *, audit_path: Path | None = None):
        self.routing_mode = os.getenv("REOS_LLM_ROUTING_MODE", "balanced").strip().lower()
        self.audit_path = audit_path or Path("data") / "runtime" / "topaz" / "llm_calls.jsonl"

    def route(self, profile: str, *, requested_role: str | None = None, model_override: str | None = None) -> LlmDecision:
        normalized = profile.strip().lower() or "reasoning"
        role = requested_role or self.PROFILE_TO_ROLE.get(normalized, "reasoning")
        model = model_override or self._model_for(role, normalized)
        decision = LlmDecision(
            profile=normalized,
            role=role,
            model=model,
            fallback_model=os.getenv("REOS_OPENAI_MODEL", "gpt-4o-mini")
            if _env_flag_enabled("REOS_LLM_FALLBACK_ENABLED")
            else None,
            routing_mode=self.routing_mode,
            reason=f"Topaz selected {role} for profile {normalized} in {self.routing_mode} mode.",
            risk_tier="high" if normalized in {"frontier_math", "debate"} else "standard",
        )
        self.record(decision)
        return decision

    def _model_for(self, role: str, profile: str) -> str | None:
        if profile in {"cheap_extract", "fast_classify"} and self.routing_mode == "cost_saver":
            return os.getenv("REOS_CLAUDE_FAST_MODEL", os.getenv("REOS_CLAUDE_REASONING_MODEL"))
        env_by_role = {
            "reasoning": "REOS_CLAUDE_REASONING_MODEL",
            "structured": "REOS_CLAUDE_REASONING_MODEL",
            "debate": "REOS_CLAUDE_DEBATE_MODEL",
            "narrative": "REOS_CLAUDE_NARRATIVE_MODEL",
            "supervisor": "REOS_CLAUDE_SUPERVISOR_MODEL",
        }
        return os.getenv(env_by_role.get(role, "REOS_CLAUDE_MODEL")) or os.getenv("REOS_CLAUDE_MODEL")

    def record(self, decision: LlmDecision) -> None:
        try:
            self.audit_path.parent.mkdir(parents=True, exist_ok=True)
            with self.audit_path.open("a", encoding="utf-8") as file_obj:
                file_obj.write(json.dumps(decision.to_dict(), ensure_ascii=True) + "\n")
        except OSError:
            pass
