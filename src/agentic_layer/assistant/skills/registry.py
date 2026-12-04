"""Skill registry — named, composable capability bundles.

A *skill* is a higher-order capability the assistant advertises and the
supervisor reasons about when routing: a named playbook over the specialists +
their tools (e.g. ``investment_memo`` = research → financial → report). Skills
are **declarative** here: each names the specialists it sequences and the tools
it leans on, so (a) the supervisor's routing prompt is skill-aware, and (b) the
Inspector / API can show the platform's capabilities. The specialists + tools
they reference already execute the work; skills give it a vocabulary.
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class Skill:
    name: str
    label: str
    description: str
    specialists: tuple[str, ...]  # ordered specialists this skill sequences
    tools: tuple[str, ...] = field(default_factory=tuple)


SKILLS: dict[str, Skill] = {
    "investment_memo": Skill(
        name="investment_memo",
        label="Investment memo",
        description=(
            "Compose a grounded investment memo for a parcel / asset class / country: gather "
            "external + KG evidence, quantify the economics, then write a multi-section "
            "report with supporting visuals."
        ),
        specialists=("research", "financial", "report"),
        tools=("rag_retrieve", "web_search", "compare_entities", "simulate_blend", "compose_report"),
    ),
    "compare_sites": Skill(
        name="compare_sites",
        label="Compare sites",
        description=(
            "Rank candidate sites side-by-side for a country/asset class — a sortable table "
            "plus the distribution chart, grounded in the cross-run knowledge graph."
        ),
        specialists=("kg_analyst", "financial"),
        tools=("kg_search", "compare_entities", "chart_kg_distribution"),
    ),
    "market_brief": Skill(
        name="market_brief",
        label="Market brief",
        description=(
            "External market + regulatory brief for a country/asset class: cited web evidence "
            "and Corporate-KB passages distilled into a short briefing."
        ),
        specialists=("research",),
        tools=("web_search", "rag_retrieve"),
    ),
    "due_diligence": Skill(
        name="due_diligence",
        label="Due diligence",
        description=(
            "Multi-angle due-diligence summary across KG facts, market evidence and "
            "economics, surfaced as a structured report."
        ),
        specialists=("kg_analyst", "research", "financial", "report"),
        tools=("kg_search", "kg_subgraph", "web_search", "compare_entities", "compose_report"),
    ),
}


def skill_catalog() -> list[dict[str, object]]:
    """Serialisable skill list for the API / Inspector."""
    return [
        {
            "name": s.name,
            "label": s.label,
            "description": s.description,
            "specialists": list(s.specialists),
            "tools": list(s.tools),
        }
        for s in SKILLS.values()
    ]


def supervisor_skill_hint() -> str:
    """One-line-per-skill hint injected into the supervisor's routing prompt so it
    routes along a recognised playbook when the user asks for one."""
    return "\n".join(f"- {s.name}: {s.description.split(':')[0]} (→ {' → '.join(s.specialists)})." for s in SKILLS.values())


__all__ = ["Skill", "SKILLS", "skill_catalog", "supervisor_skill_hint"]
