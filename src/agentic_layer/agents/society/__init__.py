"""LandIntel Agent Society — HiGraAgent-inspired multi-agent protocol.

A society of specialised agents (Scout, Auditor, Librarian, Valuer,
Strategist) that communicate via a shared ``SocietyBoard`` using
structured ``SocietyMessage`` envelopes.

Flag-gated: ``REOS_AGENT_SOCIETY_ENABLED=0`` (default off).
"""

from src.agentic_layer.agents.society.protocol import SocietyBoard, SocietyMessage
from src.agentic_layer.agents.society.roles import (
    ScoutAgent,
    AuditorAgent,
    LibrarianAgent,
    ValuerAgent,
    StrategistAgent,
)

__all__ = [
    "SocietyBoard",
    "SocietyMessage",
    "ScoutAgent",
    "AuditorAgent",
    "LibrarianAgent",
    "ValuerAgent",
    "StrategistAgent",
]
