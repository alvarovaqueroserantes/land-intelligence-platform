"""Interactive-artifact refresh (`POST /api/v1/assistant/artifact`).

Backs generative-UI: when the operator tweaks an artifact's controls in the
cockpit (change a chart dimension, a map's country filter, a subgraph slice), the
FE re-invokes the **read-only** visual tool that produced it and swaps in the new
artifact — without a full chat turn. Only side-effect-free visualisation tools
are reachable here; anything else is refused.
"""

from __future__ import annotations

from typing import Any

from src.agentic_layer.assistant.agent import AssistantPlan, execute_plan
from src.agentic_layer.assistant.tools import AssistantTools

# Read-only, artifact-producing tools only (no run/portfolio/KG mutation).
_REFRESHABLE = {
    "chart_kg_distribution",
    "chart_kg_growth",
    "entities_map",
    "compare_entities",
    "kg_subgraph",
    "kg_query_artifact",
}

_PLAN_FIELDS = (
    "query", "country", "assetClass", "predicates", "min_confidence", "limit", "k", "dimension",
)


def refresh_artifact(tool: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
    """Re-run a visual tool with new params; return its artifact. Fail-soft."""
    if tool not in _REFRESHABLE:
        return {"ok": False, "error": f"{tool!r} is not a refreshable artifact tool."}
    params = params or {}
    try:
        plan = AssistantPlan(tool=tool, **{k: params[k] for k in _PLAN_FIELDS if k in params})
        outcome = execute_plan(AssistantTools(), plan)
        return {
            "ok": True,
            "artifact": outcome.get("artifact"),
            "summary": outcome.get("observation", "").split("\n", 1)[0],
        }
    except Exception as exc:  # noqa: BLE001
        return {"ok": False, "error": str(exc)}


def refreshable_tools() -> list[str]:
    return sorted(_REFRESHABLE)


__all__ = ["refresh_artifact", "refreshable_tools"]
