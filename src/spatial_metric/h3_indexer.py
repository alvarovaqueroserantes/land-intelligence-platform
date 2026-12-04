"""H3 Hierarchical Spatial Indexing (Roadmap 1.1 — Step 10).

Clusters raw OSM nodes into Uber H3 hexagonal cells at multiple
resolutions. The hierarchy enables:

  • Multi-resolution analysis: coarse screening at res-6 (avg edge ≈ 3.7km),
    fine-grained at res-9 (avg edge ≈ 174m).
  • 10–50× node count reduction at res-6 vs raw OSMnx, unlocking
    macro-regional analysis (all-of-CountryD rather than one province).
  • Portable inter-analysis comparisons across geographies — two
    different runs can be compared at the same H3 resolution regardless
    of OSM node density.

This module is **additive**: nodes gain `h3_r6/h3_r7/h3_r9` attributes;
no existing flow changes. ALNS / GNN opt in via the `REOS_USE_H3_SCREENING=1`
env var, which the indexer surfaces via `screening_enabled()`.

The h3 dependency is lazy-imported so test paths that monkeypatch out the
real library still work. Production environments install `h3>=4.0.0`
(now in `requirements.txt`).

Reference: docs-vault:docs/08-knowledge/wtb/improvement-plan/2026-05-18_research-roadmap.md §1.1
"""
from __future__ import annotations

import logging
import os
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from typing import Any

import networkx as nx

logger = logging.getLogger(__name__)


# ── Defaults ────────────────────────────────────────────────────────────────

DEFAULT_RESOLUTIONS: tuple[int, ...] = (6, 7, 9)
DEFAULT_SCREENING_RESOLUTION: int = 6
H3_NODE_ATTRIBUTE_PREFIX: str = "h3_r"
H3_GRAPH_ATTRIBUTE: str = "h3_resolutions"


def _h3_import() -> Any | None:
    """Lazy import — returns None when h3 is unavailable.

    The indexer never raises on missing h3; the helper records the
    failure in the graph metadata so consumers can see the degradation.
    """
    try:
        import h3  # type: ignore[import-not-found]
        return h3
    except ImportError:
        return None


def _parse_resolutions(raw: str) -> tuple[int, ...]:
    """Parse a CSV like `"6,7,9"` into a sorted unique tuple of ints.

    Invalid tokens are silently dropped. Empty input returns the default.
    """
    if not raw or not raw.strip():
        return DEFAULT_RESOLUTIONS
    parts: list[int] = []
    for tok in raw.split(","):
        tok = tok.strip()
        if not tok:
            continue
        try:
            value = int(tok)
        except ValueError:
            continue
        if 0 <= value <= 15:  # valid H3 resolution range
            parts.append(value)
    if not parts:
        return DEFAULT_RESOLUTIONS
    return tuple(sorted(set(parts)))


def resolve_h3_resolutions() -> tuple[int, ...]:
    """Read `REOS_H3_RESOLUTIONS` (CSV, default "6,7,9")."""
    return _parse_resolutions(os.getenv("REOS_H3_RESOLUTIONS", ""))


def resolve_screening_resolution() -> int:
    """Read `REOS_H3_SCREENING_RESOLUTION` (default 6, clamped to [0, 15])."""
    raw = os.getenv("REOS_H3_SCREENING_RESOLUTION")
    if not raw:
        return DEFAULT_SCREENING_RESOLUTION
    try:
        value = int(raw)
    except (TypeError, ValueError):
        return DEFAULT_SCREENING_RESOLUTION
    return max(0, min(15, value))


def screening_enabled() -> bool:
    """Read `REOS_USE_H3_SCREENING` — truthy values enable the opt-in path.

    Returns False by default; the H3 attach pass still runs, only the
    runtime screening (ALNS / GNN substitution) is gated on this flag.
    """
    raw = os.getenv("REOS_USE_H3_SCREENING", "0").strip().lower()
    return raw in {"1", "true", "yes", "on"}


# ── Config + main indexer ──────────────────────────────────────────────────


@dataclass(frozen=True)
class H3IndexerConfig:
    """Configuration for an `H3Indexer` instance.

    `resolutions` is the set of H3 levels to compute per node;
    `screening_resolution` is the level used by `build_screening_graph`
    and by the optional ALNS/GNN screening path.
    """

    resolutions: tuple[int, ...] = DEFAULT_RESOLUTIONS
    screening_resolution: int = DEFAULT_SCREENING_RESOLUTION

    def attribute_name(self, resolution: int) -> str:
        return f"{H3_NODE_ATTRIBUTE_PREFIX}{resolution}"

    @classmethod
    def from_env(cls) -> "H3IndexerConfig":
        return cls(
            resolutions=resolve_h3_resolutions(),
            screening_resolution=resolve_screening_resolution(),
        )


@dataclass
class H3AttachResult:
    """Outcome of `attach_to_nodes()` — used as run-level telemetry."""

    nodes_seen: int = 0
    nodes_indexed: int = 0
    nodes_skipped_missing_coords: int = 0
    resolutions: tuple[int, ...] = ()
    h3_available: bool = False
    cell_counts: dict[int, int] = field(default_factory=dict)
    degradation: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "nodes_seen": self.nodes_seen,
            "nodes_indexed": self.nodes_indexed,
            "nodes_skipped_missing_coords": self.nodes_skipped_missing_coords,
            "resolutions": list(self.resolutions),
            "h3_available": self.h3_available,
            "cell_counts": {str(k): v for k, v in self.cell_counts.items()},
            "degradation": self.degradation,
        }


class H3Indexer:
    """Multi-resolution H3 attachment + screening-graph builder.

    The indexer is purely *additive* over `networkx.MultiDiGraph` instances
    — it attaches `h3_r<level>` attributes to each node and records a
    graph-level summary under `graph.graph["h3_resolutions"]`.
    """

    def __init__(self, *, config: H3IndexerConfig | None = None) -> None:
        self._config = config or H3IndexerConfig.from_env()

    @property
    def config(self) -> H3IndexerConfig:
        return self._config

    # ── Core helpers ──────────────────────────────────────────────────

    def cell_key(self, lat: float, lon: float, resolution: int) -> str | None:
        """Return the H3 cell ID for a (lat, lon) at the given resolution.

        Returns None when h3 is unavailable OR the coordinates are
        non-finite. The h3 library accepts any (lat, lon) but we still
        guard against NaN / Inf so downstream code can rely on the cell
        ID being a real, hashable token.
        """
        h3 = _h3_import()
        if h3 is None:
            return None
        try:
            lat_f = float(lat)
            lon_f = float(lon)
        except (TypeError, ValueError):
            return None
        if not (lat_f == lat_f and lon_f == lon_f):  # NaN guard
            return None
        if lat_f != lat_f or lon_f != lon_f or abs(lat_f) > 90 or abs(lon_f) > 180:
            return None
        try:
            return str(h3.latlng_to_cell(lat_f, lon_f, int(resolution)))
        except Exception as exc:  # noqa: BLE001 — defensive
            logger.debug("H3 latlng_to_cell failed for (%.4f,%.4f,r%d): %s",
                         lat_f, lon_f, resolution, exc)
            return None

    def parent_of(self, cell: str, target_resolution: int) -> str | None:
        """Return the parent cell at `target_resolution`, or None on error."""
        h3 = _h3_import()
        if h3 is None or not cell:
            return None
        try:
            return str(h3.cell_to_parent(cell, int(target_resolution)))
        except Exception as exc:  # noqa: BLE001
            logger.debug("H3 cell_to_parent failed for %s → r%d: %s",
                         cell, target_resolution, exc)
            return None

    # ── Attach to graph ───────────────────────────────────────────────

    def attach_to_nodes(self, graph: nx.MultiDiGraph) -> H3AttachResult:
        """Walk every node in `graph` and attach an `h3_r<N>` attribute per
        resolution in the config.

        The pass is idempotent — repeated calls overwrite the same
        attributes; existing attribute values are not coerced into the
        cell-counts telemetry to avoid double-counting.

        Nodes missing `x`/`y` (lon/lat) attributes are counted but skipped.
        """
        h3 = _h3_import()
        result = H3AttachResult(
            resolutions=tuple(self._config.resolutions),
            h3_available=h3 is not None,
        )
        if h3 is None:
            result.degradation = (
                "h3 library unavailable — install `h3>=4.0.0` to enable hierarchical "
                "spatial indexing. Skipping attachment."
            )
            graph.graph[H3_GRAPH_ATTRIBUTE] = result.to_dict()
            return result

        # Per-resolution cell counters (tracked across all attached nodes)
        counters: dict[int, Counter[str]] = {res: Counter() for res in self._config.resolutions}

        # Compute the finest resolution from (lat, lon), then derive coarser
        # resolutions via `cell_to_parent`. H3 hexagons don't perfectly nest
        # at cell boundaries — two cells at adjacent resolutions can resolve
        # different cells for the same point when each is computed
        # independently from coordinates. Parent-uplift guarantees the
        # hierarchy invariant (parent(r_fine) → r_coarse always equals the
        # coarse cell that the screening graph uses), which is the contract
        # callers actually need.
        finest_resolution = max(self._config.resolutions)
        coarser_resolutions = sorted(
            r for r in self._config.resolutions if r != finest_resolution
        )

        for _node_id, attrs in graph.nodes(data=True):
            result.nodes_seen += 1
            lat = attrs.get("y")
            lon = attrs.get("x")
            if lat is None or lon is None:
                result.nodes_skipped_missing_coords += 1
                continue
            finest_cell = self.cell_key(lat, lon, finest_resolution)
            if finest_cell is None:
                continue
            attrs[self._config.attribute_name(finest_resolution)] = finest_cell
            counters[finest_resolution][finest_cell] += 1
            attached_any = True
            for resolution in coarser_resolutions:
                parent_cell = self.parent_of(finest_cell, resolution)
                if parent_cell is None:
                    # Fall back to direct lookup so we still record something.
                    parent_cell = self.cell_key(lat, lon, resolution)
                if parent_cell is None:
                    continue
                attrs[self._config.attribute_name(resolution)] = parent_cell
                counters[resolution][parent_cell] += 1
            if attached_any:
                result.nodes_indexed += 1

        result.cell_counts = {res: len(counter) for res, counter in counters.items()}

        graph.graph[H3_GRAPH_ATTRIBUTE] = result.to_dict()
        return result

    # ── Screening graph ───────────────────────────────────────────────

    def build_screening_graph(
        self,
        graph: nx.MultiDiGraph,
        *,
        resolution: int | None = None,
    ) -> nx.MultiDiGraph:
        """Build a coarse "screening" graph collapsing each H3 cell into a
        single super-node.

        - Super-nodes: one per distinct H3 cell at `resolution` (default
          from config). The super-node id is the cell string itself.
        - Each super-node carries:
            • `lat`/`lon`: centroid of all original nodes that mapped to
              the cell (simple arithmetic mean)
            • `member_count`: number of original nodes in the cell
            • `h3_resolution`: the resolution used
        - Edges: an edge between two cells exists iff at least one edge
          in the original graph crossed those cells. Multi-edges between
          the same pair are collapsed; their `length` attributes are
          summed.

        Returns a new `MultiDiGraph`; the input is never mutated.

        Roadmap 1.1 — this is the MSSP backbone for macro-regional
        analysis. The expected reduction is 10–50× node count vs raw
        OSMnx at resolution 6 in dense road regions.
        """
        target_res = int(resolution) if resolution is not None else self._config.screening_resolution
        attr_name = f"{H3_NODE_ATTRIBUTE_PREFIX}{target_res}"

        # Group original nodes by cell.
        cell_members: dict[str, list[Any]] = defaultdict(list)
        cell_coords: dict[str, list[tuple[float, float]]] = defaultdict(list)
        node_cell_map: dict[Any, str] = {}
        for node_id, attrs in graph.nodes(data=True):
            cell = attrs.get(attr_name)
            if not cell:
                # Compute on-the-fly for nodes that weren't pre-attached.
                lat = attrs.get("y")
                lon = attrs.get("x")
                if lat is None or lon is None:
                    continue
                cell = self.cell_key(lat, lon, target_res)
                if cell is None:
                    continue
            cell_members[cell].append(node_id)
            node_cell_map[node_id] = cell
            try:
                cell_coords[cell].append((float(attrs.get("y")), float(attrs.get("x"))))
            except (TypeError, ValueError):
                pass

        # Build the screening graph.
        screening = nx.MultiDiGraph()
        screening.graph["h3_resolution"] = target_res
        screening.graph["h3_screening"] = True
        for cell, members in cell_members.items():
            coords = cell_coords.get(cell, [])
            if coords:
                lat_c = sum(c[0] for c in coords) / len(coords)
                lon_c = sum(c[1] for c in coords) / len(coords)
            else:
                lat_c = lon_c = None
            screening.add_node(
                cell,
                y=lat_c,
                x=lon_c,
                member_count=len(members),
                h3_resolution=target_res,
            )

        # Collapse cross-cell edges. Track per-pair length sums.
        edge_length_acc: dict[tuple[str, str], float] = defaultdict(float)
        edge_count_acc: dict[tuple[str, str], int] = defaultdict(int)
        for u, v, edge_attrs in graph.edges(data=True):
            cu = node_cell_map.get(u)
            cv = node_cell_map.get(v)
            if not cu or not cv or cu == cv:
                continue  # intra-cell edges collapse into the super-node
            length = 0.0
            try:
                length = float(edge_attrs.get("length", 0.0) or 0.0)
            except (TypeError, ValueError):
                length = 0.0
            edge_length_acc[(cu, cv)] += length
            edge_count_acc[(cu, cv)] += 1

        for (cu, cv), total_length in edge_length_acc.items():
            screening.add_edge(
                cu, cv,
                length=float(total_length),
                edge_count=int(edge_count_acc[(cu, cv)]),
            )

        return screening

    def screening_node_count(
        self,
        graph: nx.MultiDiGraph,
        *,
        resolution: int | None = None,
    ) -> int:
        """Cheap helper — count distinct cells without materialising the screening graph.

        Useful for telemetry: report the screening reduction ratio without
        paying the cost of building the screening graph.
        """
        target_res = int(resolution) if resolution is not None else self._config.screening_resolution
        attr_name = f"{H3_NODE_ATTRIBUTE_PREFIX}{target_res}"
        seen: set[str] = set()
        for _node_id, attrs in graph.nodes(data=True):
            cell = attrs.get(attr_name)
            if cell:
                seen.add(cell)
                continue
            lat = attrs.get("y")
            lon = attrs.get("x")
            if lat is None or lon is None:
                continue
            cell = self.cell_key(lat, lon, target_res)
            if cell:
                seen.add(cell)
        return len(seen)


# ── Public convenience ─────────────────────────────────────────────────────


def attach_h3_indices(graph: nx.MultiDiGraph) -> H3AttachResult:
    """Default config + attach. Returns the telemetry result.

    The graph picks up an `h3_resolutions` graph-level attribute carrying
    the H3AttachResult dict, so downstream serializers (graphml writer,
    tensor projector) can detect that H3 indexing happened and at which
    resolutions.
    """
    indexer = H3Indexer()
    return indexer.attach_to_nodes(graph)


__all__ = (
    "DEFAULT_RESOLUTIONS",
    "DEFAULT_SCREENING_RESOLUTION",
    "H3_GRAPH_ATTRIBUTE",
    "H3_NODE_ATTRIBUTE_PREFIX",
    "H3AttachResult",
    "H3Indexer",
    "H3IndexerConfig",
    "_parse_resolutions",
    "attach_h3_indices",
    "resolve_h3_resolutions",
    "resolve_screening_resolution",
    "screening_enabled",
)
