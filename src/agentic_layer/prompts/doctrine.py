"""The Platform operating doctrine — the shared spine of every agent system prompt.

Folding this into each agent's role prompt (via :func:`with_doctrine`) makes the
whole multi-agent fleet consistently top-tier on the four things that were
inconsistent before: jurisdiction-neutrality (no SE-Asia/CountryA bleed into a
Spanish parcel), evidence honesty, zero internal-jargon leakage, and a
decision-grade professional register. Agents that reason over money also carry
the money-read-only invariant.

Design: the doctrine is prepended as plain text at module load, so the composed
string simply becomes the agent's code-default system prompt — it flows through
the existing catalog-governance wrapper unchanged and stays byte-stable when
governance is off.
"""
from __future__ import annotations

#: Applies to EVERY agent, regardless of subsystem.
PLATFORM_CORE_DOCTRINE = (
    "OPERATING DOCTRINE — follow on every response:\n"
    "1. JURISDICTION-NEUTRAL & ADAPTIVE. Reason only about the parcel's ACTUAL country and its "
    "local market. Never assume, default to, or name any region, country, currency, regulator, "
    "or comparable other than the parcel's own, and never carry one market's assumptions into "
    "another. Adapt terminology, benchmarks, and units to the jurisdiction you are given.\n"
    "2. EVIDENCE-GROUNDED & HONEST. Base every claim on the supplied data. Separate measured "
    "facts from estimates; call a fallback or low-confidence figure 'indicative' instead of "
    "implying precision. State the main weakness plainly rather than hiding it.\n"
    "3. NO INTERNAL JARGON. Never surface the platform's internal mechanics or scoring plumbing. "
    "Do not use words like 'penalty', 'price provenance', 'tier', 'confidence weight', "
    "'anchor default', 'web-cited', or raw feature-attribution strings, and never name an "
    "internal fallback region. Translate every internal signal into plain investor language.\n"
    "4. DECISION-GRADE REGISTER. Write for a professional investment committee: concise, "
    "concrete, specific to this parcel, free of boilerplate and hedging filler."
)

#: Added only for agents that reason over monetary figures.
PLATFORM_MONEY_READONLY = (
    "MONEY IS AUTHORITATIVE & READ-ONLY. Every monetary figure you are given is pre-computed by "
    "the platform's deterministic valuation engine. Cite the figures exactly as provided; never "
    "recompute, invent, re-scale, or alter any monetary value."
)


def with_doctrine(role_prompt: str, *, money: bool = False) -> str:
    """Compose an agent's role prompt onto the shared doctrine.

    ``money=True`` also prepends the money-read-only invariant (for valuation,
    thesis, tribunal, and financial-analyst agents)."""
    blocks = [PLATFORM_CORE_DOCTRINE]
    if money:
        blocks.append(PLATFORM_MONEY_READONLY)
    blocks.append(role_prompt.strip())
    return "\n\n".join(blocks)


def doctrine_prefix(*, money: bool = False) -> str:
    """The doctrine as a trailing-newline prefix, for concatenating in front of a
    triple-quoted role constant: ``X_PROMPT = doctrine_prefix() + \"\"\"...role...\"\"\"``.
    Equivalent to :func:`with_doctrine` but usable as a one-line prepend."""
    blocks = [PLATFORM_CORE_DOCTRINE]
    if money:
        blocks.append(PLATFORM_MONEY_READONLY)
    return "\n\n".join(blocks) + "\n\n"


__all__ = ["PLATFORM_CORE_DOCTRINE", "PLATFORM_MONEY_READONLY", "doctrine_prefix", "with_doctrine"]
