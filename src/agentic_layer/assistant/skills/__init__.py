"""Skills — named, composable capability bundles for the Agent Platform."""

from src.agentic_layer.assistant.skills.registry import (
    SKILLS,
    Skill,
    skill_catalog,
    supervisor_skill_hint,
)

__all__ = ["SKILLS", "Skill", "skill_catalog", "supervisor_skill_hint"]
