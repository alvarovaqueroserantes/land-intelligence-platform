"""Region Planner (M3) — owns one region's desks and runs them concurrently.

In the swarm tree, the Swarm Master (the conductor) fans out across regions and
each Region Planner fans out across that region's asset-class desks. A planner
holds the region's `WatchlistCell`s and a `desk_runner` callable (the conductor's
per-desk runner, which already wraps each desk with its own error handling), and
runs them under an `asyncio.Semaphore` bounded by `desk_concurrency`.

Desks are synchronous + IO-bound (network discovery, KG reads), so they run in a
thread pool via `asyncio.to_thread` — real parallelism without rewriting the
desks as coroutines. The conductor sets the ambient LLM telemetry region context;
`asyncio.to_thread` copies the calling context into the worker thread, so spend
is attributed to the right region.

Reference: docs/technical/swarm-multiagent-architecture.md (Region Planner layer).
"""

from __future__ import annotations

import asyncio
from collections.abc import Callable

from src.runtime.swarm.schemas import DeskCycleReport, WatchlistCell

DeskRunner = Callable[[WatchlistCell], DeskCycleReport]


class RegionPlanner:
    """Runs every desk for one region, bounded by `desk_concurrency`."""

    def __init__(
        self,
        *,
        region_label: str,
        cells: list[WatchlistCell],
        desk_runner: DeskRunner,
        desk_concurrency: int = 1,
    ) -> None:
        self.region_label = region_label
        self._cells = list(cells)
        self._desk_runner = desk_runner
        self._desk_concurrency = max(1, int(desk_concurrency))

    @property
    def cell_count(self) -> int:
        return len(self._cells)

    async def run(self) -> list[DeskCycleReport]:
        """Run this region's desks concurrently; preserve cell order in the
        returned reports. The `desk_runner` is expected to handle its own
        exceptions (returning an error report), so `gather` never raises."""
        if not self._cells:
            return []
        sem = asyncio.Semaphore(self._desk_concurrency)

        async def _one(cell: WatchlistCell) -> DeskCycleReport:
            async with sem:
                return await asyncio.to_thread(self._desk_runner, cell)

        return list(await asyncio.gather(*[_one(cell) for cell in self._cells]))
