"""LangGraph-based V5 Cognitive Board orchestration layer for the Platform backend."""

from typing import Any

__all__ = ["load_workflow", "run_agentic_workflow"]


def load_workflow(*args: Any, **kwargs: Any):
    from src.agentic_layer.graph.workflow import load_workflow as _load_workflow

    return _load_workflow(*args, **kwargs)


def run_agentic_workflow(*args: Any, **kwargs: Any):
    from src.agentic_layer.graph.workflow import run_agentic_workflow as _run_agentic_workflow

    return _run_agentic_workflow(*args, **kwargs)
