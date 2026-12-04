"""Gradient profile aggregator (Roadmap 1.3 — Step 11).

Translates per-edge elevation data (already computed by
`SpatialTensorProjector` in `tensor_projector.py`) into a compact
summary block that the master plan emits at
`business_case_context.gradient_profile`.

This is the *visibility* half of Step 11 — the physics already runs;
this module surfaces it so operators can answer:

  • "What is the p90 gradient along the pipeline route I just optimised?"
  • "Did this region's terrain materially shift the cost surface, or was
    the energy_multiplier essentially 1 everywhere?"
  • "Which alpha coefficients were applied in this run?" (reproducibility)

The summary shape is intentionally additive — when no metric graph is
available (deterministic-fallback runs), the block is OMITTED rather
than emitted with zeros.

Reference: docs-vault:docs/08-knowledge/wtb/improvement-plan/2026-05-18_research-roadmap.md §1.3
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any

import networkx as nx

from src.config.settings import config

logger = logging.getLogger(__name__)


# Documented percentiles for the per-edge grade distribution. Mean + p50
# + p90 + max is what an operator needs to characterise the terrain at a
# glance; we expose them all so downstream consumers (Decision Room,
# Investment Memo) don't need to recompute.
_DOCUMENTED_PERCENTILES = (50.0, 90.0)


@dataclass(frozen=True)
class GradeStatistics:
    """Per-edge gradient summary in percentage points."""

    n_edges: int
    mean_pct: float
    p50_pct: float
    p90_pct: float
    max_pct: float
    min_pct: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "n_edges": self.n_edges,
            "mean_pct": round(self.mean_pct, 4),
            "p50_pct": round(self.p50_pct, 4),
            "p90_pct": round(self.p90_pct, 4),
            "max_pct": round(self.max_pct, 4),
            "min_pct": round(self.min_pct, 4),
        }


@dataclass
class GradientProfile:
    """Roadmap 1.3 summary written to `business_case_context.gradient_profile`.

    Attributes
    ----------
    graph_grade_pct : GradeStatistics | None
        Distribution of |grade_pct| across every edge in the metric graph.
        None when the graph carried no usable edges.
    pipeline_grade_pct : GradeStatistics | None
        Distribution along the pipeline route specifically (hub → energy
        gateway). None when no pipeline routing was computed.
    elevation_source : str
        "real" | "synthetic" | "mixed" | "unknown" — matches the existing
        `accelerator.elevation_data_source` field in topological insights.
    alpha_uphill : float
        The `config.Topology.ELEVATION_PENALTY_ALPHA_UP` value that was
        applied during the most recent metric-graph build.
    alpha_downhill : float
        Same for downhill.
    energy_multiplier_clamp : tuple[float, float]
        The `[min, max]` clamp applied to the per-edge multiplier.
    multiplier_summary : GradeStatistics | None
        Distribution of the applied `energy_multiplier` (NOT the grade) —
        lets operators see the actual *cost impact* of the terrain.
    notes : str
        Free-text note explaining any degradation (e.g. "no metric graph
        available"). Empty when the profile is complete.
    """

    graph_grade_pct: GradeStatistics | None = None
    pipeline_grade_pct: GradeStatistics | None = None
    elevation_source: str = "unknown"
    alpha_uphill: float = 0.0
    alpha_downhill: float = 0.0
    energy_multiplier_clamp: tuple[float, float] = (0.0, 0.0)
    multiplier_summary: GradeStatistics | None = None
    notes: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "graph_grade_pct": self.graph_grade_pct.to_dict() if self.graph_grade_pct else None,
            "pipeline_grade_pct": (
                self.pipeline_grade_pct.to_dict() if self.pipeline_grade_pct else None
            ),
            "multiplier_summary": (
                self.multiplier_summary.to_dict() if self.multiplier_summary else None
            ),
            "elevation_source": self.elevation_source,
            "alpha_uphill": round(self.alpha_uphill, 4),
            "alpha_downhill": round(self.alpha_downhill, 4),
            "energy_multiplier_clamp": [
                round(self.energy_multiplier_clamp[0], 4),
                round(self.energy_multiplier_clamp[1], 4),
            ],
            "notes": self.notes,
        }


def _statistics_from_values(values: list[float]) -> GradeStatistics | None:
    """Compute the documented percentile summary, returning None on empty input."""
    if not values:
        return None
    # Sort once for deterministic percentile picks.
    sorted_values = sorted(values)
    n = len(sorted_values)

    def _percentile(p: float) -> float:
        if n == 1:
            return sorted_values[0]
        # Linear interpolation; matches numpy's default percentile method.
        idx = (p / 100.0) * (n - 1)
        low = int(idx)
        high = min(low + 1, n - 1)
        frac = idx - low
        return sorted_values[low] * (1.0 - frac) + sorted_values[high] * frac

    mean = sum(sorted_values) / n
    return GradeStatistics(
        n_edges=n,
        mean_pct=float(mean),
        p50_pct=float(_percentile(50.0)),
        p90_pct=float(_percentile(90.0)),
        max_pct=float(sorted_values[-1]),
        min_pct=float(sorted_values[0]),
    )


def _resolve_elevation_source(metric_graph: nx.MultiDiGraph) -> str:
    """Best-effort read of the elevation source. Mirrors the `filtration_engine`
    convention: "real" when at least one node has a real SRTM elevation tag,
    "synthetic" otherwise.

    The metric graph itself does not carry the elevation-source tag (that
    lives on the raw graph and on a meta file). We surface "unknown" when
    we can't determine it — the master plan caller can override.
    """
    raw = metric_graph.graph.get("elevation_data_source")
    if isinstance(raw, str) and raw:
        return raw
    sources = metric_graph.graph.get("elevation_sources")
    if isinstance(sources, dict) and sources:
        # When the graph carries a counter, prefer the highest-count source.
        try:
            return max(sources.items(), key=lambda kv: kv[1])[0]
        except (TypeError, ValueError):
            pass
    return "unknown"


def _collect_graph_grade(metric_graph: nx.MultiDiGraph) -> tuple[list[float], list[float]]:
    """Walk every edge and collect (|grade_pct|, energy_multiplier) pairs."""
    grades: list[float] = []
    multipliers: list[float] = []
    for _u, _v, data in metric_graph.edges(data=True):
        grade = data.get("grade_pct")
        mult = data.get("energy_multiplier")
        if grade is not None:
            try:
                grades.append(abs(float(grade)))
            except (TypeError, ValueError):
                continue
        if mult is not None:
            try:
                multipliers.append(float(mult))
            except (TypeError, ValueError):
                continue
    return grades, multipliers


def _collect_pipeline_grade(
    metric_graph: nx.MultiDiGraph,
    pipeline_routing: dict[str, Any] | None,
) -> list[float]:
    """If the pipeline routing block exposes an ordered node sequence,
    sum the |grade_pct| along the consecutive edges. The expected key is
    `route_node_sequence` (a list of metric-graph node IDs); when missing
    we fall back to None — the master plan caller can decide whether to
    omit the field."""
    if not isinstance(pipeline_routing, dict):
        return []
    sequence = pipeline_routing.get("route_node_sequence")
    if not isinstance(sequence, list) or len(sequence) < 2:
        return []
    grades: list[float] = []
    for u, v in zip(sequence[:-1], sequence[1:]):
        edge_data = metric_graph.get_edge_data(u, v) or {}
        # MultiDiGraph: edge_data is a dict-of-dicts (key → attrs); the
        # documented contract emits one edge per consecutive pair.
        for _key, attrs in edge_data.items():
            grade = attrs.get("grade_pct")
            if grade is not None:
                try:
                    grades.append(abs(float(grade)))
                except (TypeError, ValueError):
                    continue
    return grades


def compute_gradient_profile(
    metric_graph: nx.MultiDiGraph | None,
    *,
    pipeline_routing: dict[str, Any] | None = None,
    elevation_source_override: str | None = None,
) -> GradientProfile:
    """Build a `GradientProfile` from a metric graph.

    Parameters
    ----------
    metric_graph : nx.MultiDiGraph | None
        The output of `SpatialTensorProjector.execute()`. Each edge must
        carry `grade_pct` and `energy_multiplier` attributes (set by the
        post-Step-11 projector). If None, the profile is returned in its
        "no data" form with a populated `notes` field.
    pipeline_routing : dict | None
        The `business_case_context.pipeline_routing` block. When it
        carries a `route_node_sequence` list, per-edge grades along the
        actual hub→gateway route are aggregated into
        `pipeline_grade_pct`.
    elevation_source_override : str | None
        Caller may force the `elevation_source` value (the
        `topology_quality_review.json` audit emits the authoritative
        signal — pass it here to keep the master plan consistent).

    Returns
    -------
    GradientProfile
        Always returned; calling `to_dict()` yields the JSON block that
        the master plan embeds at `business_case_context.gradient_profile`.
    """
    profile = GradientProfile(
        alpha_uphill=float(config.Topology.ELEVATION_PENALTY_ALPHA_UP),
        alpha_downhill=float(config.Topology.ELEVATION_PENALTY_ALPHA_DOWN),
        energy_multiplier_clamp=(
            float(config.Topology.ENERGY_MULTIPLIER_MIN),
            float(config.Topology.ENERGY_MULTIPLIER_MAX),
        ),
    )

    if metric_graph is None:
        profile.notes = "no metric graph available"
        return profile

    grades, multipliers = _collect_graph_grade(metric_graph)
    profile.graph_grade_pct = _statistics_from_values(grades)
    profile.multiplier_summary = _statistics_from_values(multipliers)

    pipeline_grades = _collect_pipeline_grade(metric_graph, pipeline_routing)
    profile.pipeline_grade_pct = _statistics_from_values(pipeline_grades)

    if elevation_source_override:
        profile.elevation_source = elevation_source_override
    else:
        profile.elevation_source = _resolve_elevation_source(metric_graph)

    if profile.graph_grade_pct is None:
        profile.notes = "metric graph has no edges with grade_pct"
    return profile


__all__ = (
    "GradeStatistics",
    "GradientProfile",
    "_statistics_from_values",
    "compute_gradient_profile",
)
