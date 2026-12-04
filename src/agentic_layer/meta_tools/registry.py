"""Registry for deterministic AWO meta-tools."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable


@dataclass(frozen=True)
class MetaToolSpec:
    name: str
    description: str
    permissions: tuple[str, ...] = ()
    estimated_cost_usd: float = 0.0
    produced_artifacts: tuple[str, ...] = ()


class MetaToolRegistry:
    def __init__(self) -> None:
        self._tools: dict[str, tuple[MetaToolSpec, Callable[[dict[str, Any]], dict[str, Any]]]] = {}

    def register(self, spec: MetaToolSpec, handler: Callable[[dict[str, Any]], dict[str, Any]]) -> None:
        self._tools[spec.name] = (spec, handler)

    def run(self, name: str, payload: dict[str, Any]) -> dict[str, Any]:
        if name not in self._tools:
            raise KeyError(f"Unknown meta-tool: {name}")
        spec, handler = self._tools[name]
        result = handler(payload)
        return {"tool": spec.name, "result": result, "producedArtifacts": list(spec.produced_artifacts)}

    def describe(self) -> list[dict[str, Any]]:
        return [
            {
                "name": spec.name,
                "description": spec.description,
                "permissions": list(spec.permissions),
                "estimatedCostUsd": spec.estimated_cost_usd,
                "producedArtifacts": list(spec.produced_artifacts),
            }
            for spec, _handler in self._tools.values()
        ]

