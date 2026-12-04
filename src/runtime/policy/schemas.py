"""Policy decision schemas."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

from src.config.settings import utc_now_iso

PolicyDecisionValue = Literal["allow", "warn", "deny"]


@dataclass(frozen=True)
class PolicyDecision:
    decision: PolicyDecisionValue
    policy: str
    severity: str
    reason: str
    run_ref: str | None = None
    payload: dict[str, Any] = field(default_factory=dict)
    created_at: str = field(default_factory=utc_now_iso)

    def to_dict(self) -> dict[str, Any]:
        return {
            "decision": self.decision,
            "policy": self.policy,
            "severity": self.severity,
            "reason": self.reason,
            "runRef": self.run_ref,
            "payload": self.payload,
            "createdAt": self.created_at,
        }

