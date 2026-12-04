"""Resource model for Halo DAG nodes."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

ResourceClass = Literal["cpu", "gpu", "io", "llm"]


@dataclass(frozen=True)
class ResourceRequirement:
    resource_class: ResourceClass = "cpu"
    estimated_seconds: float | None = None
    max_parallelism: int = 1

