"""RegistryBuilder — Phase 5 facade + Phase 9 (G-15) streaming.

Phase-5 facade over the registry-payload assembly + write path. The
`build_maps_candidate_registry()` orchestration on `LandIntelAgent` still
owns the assembly loop; this module publishes the typed surface so:

  • Phase 9 (G-15) — async streaming registry writes plug in here. Real
                     implementation as of Phase 9: `StreamingWriter` lives
                     inside this facade. **Fourth Phase-5b migration.**
  • Phase 13 (G-24) — schema_version validators wrap the write here.
  • Phase 6 (G-14) — the health surface consumes the per-run telemetry.

Reference: docs-vault:docs/08-knowledge/wtb/improvement-plan/2026-05-09_sitescout-improvement-plan.md §8 G-09 / G-15.
"""
from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

from src.agentic_layer.land_intel_agent import LANDINTEL_REGISTRY_SCHEMA_VERSION
from src.agentic_layer.services.streaming_writer import (
    StreamingWriter,
    candidate_events,
    is_finalized,
    read_ndjson_events,
)

logger = logging.getLogger(__name__)


class RegistryBuilder:
    """Phase-5 typed facade over the staged candidate registry path.

    Phase 9 lands the streaming sidecar implementation inside this facade.
    The canonical `04_agentic/maps_candidate_registry.json` continues to be
    written atomically at sweep completion (Cognitive Circuit Breaker still
    gates ALNS on its `status: "completed"` sentinel); the NDJSON sidecar
    is purely additive for the Decision Room's live view.
    """

    SCHEMA_VERSION: str = LANDINTEL_REGISTRY_SCHEMA_VERSION
    STREAMING_FILENAME: str = "maps_candidate_registry.ndjson"

    def __init__(self, *, agent: Any) -> None:
        self._agent = agent
        # Phase 9 — at most one StreamingWriter per agent at a time. The
        # agent calls `open_stream()` at the start of a sweep and
        # `finalize_stream()` at the end; sweep_multi_anchor opens its own
        # writer per anchor.
        self._streaming_writer: StreamingWriter | None = None

    # ------------------------------------------------------------------
    # Build (delegating)
    # ------------------------------------------------------------------

    def build(
        self,
        *,
        run_dir: Path | str,
        run_ref: str,
        anchor_lat: float,
        anchor_lon: float,
        radius_km: float = 60.0,
        queries: list[str] | None = None,
        discovery_plan: dict[str, Any] | None = None,
        subregions: list[str] | None = None,
        inventory_path: Path | None = None,
        allow_inventory_fallback: bool = True,
        allow_llm_scoring: bool | None = None,
        tier_schedule_km: list[float] | tuple[float, ...] | None = None,
        tier_k_per_category: int | None = None,
        tier_epsilon_marginal: float | None = None,
    ) -> dict[str, Any]:
        """End-to-end build of `04_agentic/maps_candidate_registry.json`.

        Phase 5: this is a typed re-export of
        `LandIntelAgent.build_maps_candidate_registry()`. Phase-N+ moves the
        assembly logic here behind the same signature.
        """
        return self._agent.build_maps_candidate_registry(
            run_dir=Path(run_dir),
            run_ref=run_ref,
            anchor_lat=anchor_lat,
            anchor_lon=anchor_lon,
            radius_km=radius_km,
            queries=queries,
            discovery_plan=discovery_plan,
            subregions=subregions,
            inventory_path=inventory_path,
            allow_inventory_fallback=allow_inventory_fallback,
            allow_llm_scoring=allow_llm_scoring,
            tier_schedule_km=tier_schedule_km,
            tier_k_per_category=tier_k_per_category,
            tier_epsilon_marginal=tier_epsilon_marginal,
        )

    # ------------------------------------------------------------------
    # Read helpers (used by streaming reads + Decision Room)
    # ------------------------------------------------------------------

    @staticmethod
    def read_registry(path: Path | str) -> dict[str, Any]:
        """Defensive read of `maps_candidate_registry.json` — never raises on a
        partial / corrupt file (that's what the Cognitive Circuit Breaker is for)."""
        registry_path = Path(path)
        if not registry_path.exists():
            return {}
        try:
            return json.loads(registry_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            return {"status": "failed", "error": "REGISTRY_PARSE_FAILED"}

    @staticmethod
    def is_failed(registry: dict[str, Any]) -> bool:
        """Phase-0 contract: `status == "failed"` OR `cognitive_failure: True`."""
        return bool(registry.get("cognitive_failure")) or registry.get("status") == "failed"

    @staticmethod
    def schema_version_of(registry: dict[str, Any]) -> str | None:
        """Read the registry's emitted schema_version (Phase-1 contract)."""
        return registry.get("schema_version")

    # ------------------------------------------------------------------
    # Phase 9 (G-15) — streaming registry sidecar
    # ------------------------------------------------------------------

    def streaming_path_for(self, run_dir: Path | str) -> Path:
        """Resolve the NDJSON sidecar path for a given run directory."""
        return Path(run_dir) / "04_agentic" / self.STREAMING_FILENAME

    def open_stream(self, *, run_dir: Path | str, run_ref: str) -> StreamingWriter:
        """Open a fresh `StreamingWriter` for this sweep. Closes any prior
        writer first (defensive — sweep restart shouldn't keep a stale handle)."""
        if self._streaming_writer is not None and not self._streaming_writer.closed:
            try:
                self._streaming_writer.finalize(status="aborted")
            except Exception:
                pass
        self._streaming_writer = StreamingWriter(
            path=self.streaming_path_for(run_dir),
            run_ref=run_ref,
        )
        return self._streaming_writer

    def stream_candidate(self, candidate: dict[str, Any]) -> None:
        """Append one candidate to the live NDJSON sidecar. No-op if no
        stream is open (defensive; the agent always opens before streaming)."""
        if self._streaming_writer is None or self._streaming_writer.closed:
            return
        self._streaming_writer.append_candidate(candidate)

    def finalize_stream(self, *, status: str = "completed") -> int:
        """Emit the terminal event and close the writer. Returns the total
        candidate count streamed."""
        if self._streaming_writer is None:
            return 0
        count = self._streaming_writer.count
        self._streaming_writer.finalize(status=status)
        # Hold the reference so the agent can compute the streaming_artifact
        # path even after finalize.
        return count

    @property
    def current_stream(self) -> StreamingWriter | None:
        return self._streaming_writer

    # ------------------------------------------------------------------
    # Read helpers — used by the SSE endpoint and tests
    # ------------------------------------------------------------------

    @staticmethod
    def read_stream_events(run_dir: Path | str) -> list[dict[str, Any]]:
        """Return every event from the NDJSON sidecar, in append order."""
        return read_ndjson_events(Path(run_dir) / "04_agentic" / RegistryBuilder.STREAMING_FILENAME)

    @staticmethod
    def stream_is_finalized(run_dir: Path | str) -> bool:
        """True iff the sidecar has emitted a terminal `stream_finalized` event."""
        return is_finalized(Path(run_dir) / "04_agentic" / RegistryBuilder.STREAMING_FILENAME)

    @staticmethod
    def stream_candidate_events(run_dir: Path | str) -> list[dict[str, Any]]:
        """Return only the `event == "candidate"` records (in order)."""
        return candidate_events(Path(run_dir) / "04_agentic" / RegistryBuilder.STREAMING_FILENAME)
