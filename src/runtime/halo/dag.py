"""Small DAG model used to describe the target pipeline topology."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Iterable

from src.runtime.halo.resource_model import ResourceRequirement


@dataclass(frozen=True)
class HaloNode:
    node_id: str
    label: str
    dependencies: tuple[str, ...] = ()
    resource: ResourceRequirement = field(default_factory=ResourceRequirement)
    payload: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "nodeId": self.node_id,
            "label": self.label,
            "dependencies": list(self.dependencies),
            "resource": {
                "class": self.resource.resource_class,
                "estimatedSeconds": self.resource.estimated_seconds,
                "maxParallelism": self.resource.max_parallelism,
            },
            "payload": self.payload,
        }


class HaloDAG:
    def __init__(self, nodes: Iterable[HaloNode]):
        self.nodes = {node.node_id: node for node in nodes}
        self._validate()

    def _validate(self) -> None:
        for node in self.nodes.values():
            missing = [dep for dep in node.dependencies if dep not in self.nodes]
            if missing:
                raise ValueError(f"Node {node.node_id} has unknown dependencies: {missing}")

    def ready_nodes(self, completed: set[str]) -> list[HaloNode]:
        return [
            node
            for node in self.nodes.values()
            if node.node_id not in completed and all(dep in completed for dep in node.dependencies)
        ]

    def topological_order(self) -> list[HaloNode]:
        completed: set[str] = set()
        ordered: list[HaloNode] = []
        while len(completed) < len(self.nodes):
            ready = [node for node in self.ready_nodes(completed) if node.node_id not in {item.node_id for item in ordered}]
            if not ready:
                raise ValueError("DAG contains a cycle or unsatisfied dependencies.")
            for node in ready:
                completed.add(node.node_id)
                ordered.append(node)
        return ordered

    def to_manifest(self) -> dict[str, Any]:
        return {
            "nodes": [node.to_dict() for node in self.topological_order()],
            "nodeCount": len(self.nodes),
        }

