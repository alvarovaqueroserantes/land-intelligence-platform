"""Caller-owned-commit write-services used by the change-set backends."""

from src.agentic_layer.changeset.services.candidate_service import (
    CandidateWriteService,
    candidate_id,
)
from src.agentic_layer.changeset.services.kg_entity_service import (
    ABSENT,
    KgEntityWriteService,
)

__all__ = ["CandidateWriteService", "candidate_id", "KgEntityWriteService", "ABSENT"]
