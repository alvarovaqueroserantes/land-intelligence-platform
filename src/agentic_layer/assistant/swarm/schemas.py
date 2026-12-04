"""Schemas for the hierarchical swarm.

The **Planner Master** emits a `WorkflowSelection` (which workflows to engage). Each
**Sub-Planner** emits a `WorkflowPlan` (ordered steps, one agent per step, each
tagged with complexity). The orchestrator merges those into a single ordered list
of `PlanStep`s and executes them step by step.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

Complexity = Literal["normal", "high"]


class WorkflowChoice(BaseModel):
    model_config = ConfigDict(extra="ignore")

    workflow: str = Field(description="the workflow name to engage")
    rationale: str = Field(default="", description="one phrase on why this workflow is needed")


class WorkflowSelection(BaseModel):
    """Planner Master output: the strategy + which workflow(s) to engage (1..N)."""

    model_config = ConfigDict(extra="ignore")

    strategy: str = Field(default="", description="one sentence: the overall plan to answer the user")
    workflows: list[WorkflowChoice] = Field(default_factory=list)


class StepSpec(BaseModel):
    """One step a Sub-Planner emits — exactly one agent + a self-contained objective."""

    model_config = ConfigDict(extra="ignore")

    agent: str = Field(description="the agent (within this workflow) to run this step")
    objective: str = Field(description="the self-contained objective for this step")
    complexity: Complexity = Field(default="normal", description="'high' only for steps needing the strongest model")


class WorkflowPlan(BaseModel):
    """Sub-Planner output: the ordered steps for its workflow."""

    model_config = ConfigDict(extra="ignore")

    steps: list[StepSpec] = Field(default_factory=list)


@dataclass
class PlanStep:
    """A merged, executable step (runtime structure, not LLM-facing)."""

    id: str
    workflow: str
    agent: str
    objective: str
    complexity: str = "normal"


__all__ = [
    "Complexity", "WorkflowChoice", "WorkflowSelection",
    "StepSpec", "WorkflowPlan", "PlanStep",
]
