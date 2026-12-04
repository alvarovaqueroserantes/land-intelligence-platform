"""Phase 1+ helper services for the LandIntel agent.

These start as helpers in Phase 1 (G-01, G-02). Phase 5 (G-09 / TD-006) promotes
them into full service classes behind Pydantic-typed interfaces and reduces
`land_intel_agent.py` to a thin orchestrator.
"""
from __future__ import annotations
