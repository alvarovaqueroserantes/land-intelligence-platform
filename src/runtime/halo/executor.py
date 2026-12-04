"""Minimal executor shell for Halo DAGs."""
from __future__ import annotations

from typing import Callable

from src.runtime.halo.dag import HaloDAG, HaloNode


def execute_dag(dag: HaloDAG, executor: Callable[[HaloNode], None]) -> list[str]:
    completed: list[str] = []
    for node in dag.topological_order():
        executor(node)
        completed.append(node.node_id)
    return completed

