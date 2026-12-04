"""Spec 9 Tier-2 / Tier-3 P0 — RLAIF-style Wiki → Discovery prompt injection.

The Consolidation Daemon writes structured Markdown into the LLM Wiki
(``data/runtime/swarm/llm_wiki/``) — heuristics, regional profiles, and
asset-class verticals — but **nothing reads them back into the discovery
pipeline**. This module closes that loop.

``WikiPrincipleInjector`` extracts structured principles from Wiki Markdown
sections and injects them as prompt prefixes into the discovery agents
(CatalystScout, MarketSweep, LandValuationSpecialist). Each principle
carries a confidence weight; the injector applies Bayesian updating so
principles that led to successful discoveries gain weight over time.

Design:
  * **Read-only** over the Wiki — it never modifies Wiki files. That stays
    the Consolidation Daemon's job.
  * **Fail-soft** — a missing/corrupt Wiki section yields an empty prefix;
    the agent runs identically to the pre-injection behaviour.
  * **Zero-cost** — no LLM calls, no API keys; pure text extraction from
    Markdown files that already exist on disk.
"""
from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

# ── Principle extraction from Markdown ─────────────────────────────────────


@dataclass(frozen=True)
class WikiPrinciple:
    """One extracted heuristic from a Wiki section."""

    category: str  # "catalyst_scout", "market_sweep", "valuation", "geo_audit"
    statement: str  # the actionable heuristic
    confidence: float  # 0-1
    evidence_ref: str = ""  # which Wiki section it came from
    last_updated: str = ""  # ISO date from the Wiki file mtime
    principle_id: str = ""  # deterministic hash for confidence tracking

    def __post_init__(self):
        if not self.principle_id:
            import hashlib

            h = hashlib.sha256(
                f"{self.category}::{self.statement}".encode()
            ).hexdigest()[:12]
            object.__setattr__(self, "principle_id", h)


@dataclass
class PrincipleConfidenceStore:
    """Tiny JSON-backed store for principle confidence weights.

    Persisted at ``data/runtime/swarm/wiki_principle_weights.json`` so
    confidence survives restarts. The Consolidation Daemon updates principles
    on its overnight cycle; the injector reads them at agent-creation time."""

    path: Path
    _data: dict[str, dict[str, Any]] = field(default_factory=dict)

    def __post_init__(self):
        if self.path.exists():
            try:
                self._data = json.loads(self.path.read_text(encoding="utf-8"))
            except Exception:
                self._data = {}

    def get_weight(self, principle_id: str) -> float:
        entry = self._data.get(principle_id, {})
        return max(0.10, min(1.0, float(entry.get("weight", 0.50))))

    def update(self, principle_id: str, was_useful: bool):
        """Bayesian-like update: useful → boost; not useful → decay."""
        current = self._data.get(principle_id, {}).get("weight", 0.50)
        if was_useful:
            new_w = min(1.0, current + 0.10)
        else:
            new_w = max(0.10, current - 0.05)
        self._data[principle_id] = {
            "weight": round(new_w, 3),
            "updated_at": datetime.now(UTC).isoformat(),
        }
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.path.write_text(json.dumps(self._data, indent=2), encoding="utf-8")
        except OSError:
            pass


# ── Wiki section reader (defensive) ─────────────────────────────────────────


def _wiki_dir() -> Path:
    """Best-effort wiki directory from the swarm runtime path."""
    try:
        from src.runtime.swarm.config import SwarmConfig

        return SwarmConfig.from_env().runtime_dir / "llm_wiki"
    except Exception:
        from src.config.settings import config as _cfg

        return _cfg.Paths.BASE_DIR / "data" / "runtime" / "swarm" / "llm_wiki"


def _read_wiki_file(section: str, name: str) -> str | None:
    """Read a Wiki section's Markdown content. Returns ``None`` on any failure."""
    path = _wiki_dir() / section / f"{name}.md"
    if not path.is_file():
        return None
    try:
        return path.read_text(encoding="utf-8")
    except Exception as exc:
        logger.debug("Wiki read failed for %s/%s: %s", section, name, exc)
        return None


# ── Heuristic extraction (regex, no LLM) ────────────────────────────────────

# Matches lines like:
#   "## Industrial Land near <region>: infrastructure projects → 2.3× uplift"
#   "- [confidence=0.78] Parcels > 2ha in <district> sell 18% below district avg"
_PRINCIPLE_LINE = re.compile(
    r"^\s*(?:##\s+|###\s+|-\s+\[confidence=(0?\.\d+)\]\s+|-\s+)"
    r"(?P<statement>.+?)(?:\s*→\s*|:\s*)(?P<rest>.*)$",
    re.MULTILINE,
)


def extract_principles(
    markdown: str,
    *,
    category: str = "catalyst_scout",
    evidence_ref: str = "",
) -> list[WikiPrinciple]:
    """Extract structured principles from a Wiki Markdown section.

    Heuristic extraction (zero LLM cost): looks for level-2/3 headings and
    confidence-tagged bullet points in the Markdown body. Each extracted
    line becomes a ``WikiPrinciple`` with the section's file mtime as
    ``last_updated``."""
    principles: list[WikiPrinciple] = []
    if not markdown.strip():
        return principles
    for match in _PRINCIPLE_LINE.finditer(markdown):
        stmt = (match.group("statement") or "").strip()
        rest = (match.group("rest") or "").strip()
        if not stmt:
            continue
        full = f"{stmt}: {rest}" if rest else stmt
        # Try to extract a confidence float from the confidence group
        conf_str = match.group(1) if match.lastindex and match.group(1) else None
        conf = 0.50
        if conf_str:
            try:
                conf = float(conf_str)
            except ValueError:
                pass
        principles.append(
            WikiPrinciple(
                category=category,
                statement=full[:300],
                confidence=min(1.0, max(0.10, conf)),
                evidence_ref=evidence_ref,
            )
        )
    # Also extract any bullet-point line that looks like a finding.
    for line in markdown.splitlines():
        stripped = line.strip()
        if not stripped.startswith("- ") and not stripped.startswith("* "):
            continue
        body = stripped[2:].strip()
        if len(body) < 20 or len(body) > 300:
            continue
        # Skip lines already captured by the regex above.
        if any(p.statement.startswith(body[:30]) for p in principles):
            continue
        principles.append(
            WikiPrinciple(
                category=category,
                statement=body,
                confidence=0.40,
                evidence_ref=evidence_ref,
            )
        )
    return principles


# ── Principle-to-category routing ───────────────────────────────────────────

# Which Wiki sections feed which agent categories.
_SECTION_TO_CATEGORY: dict[str, str] = {
    "root/heuristics": "catalyst_scout",
    "regions": "market_sweep",
    "asset_classes": "valuation",
}

# Map agent names to Wiki section paths. ``{country}`` / ``{asset_class}`` are
# placeholders resolved at injection time from the actual run (see
# ``_principles_for_agent``); a section whose placeholder can't be resolved is
# skipped — never defaulted to a specific region or asset class.
_COUNTRY_PLACEHOLDER = "{country}"
_ASSET_PLACEHOLDER = "{asset_class}"
_AGENT_SECTIONS: dict[str, list[tuple[str, str]]] = {
    "catalyst_scout": [("root", "heuristics")],
    "market_sweep": [
        ("root", "heuristics"),
        ("regions", _COUNTRY_PLACEHOLDER),
    ],
    "valuation": [
        ("root", "heuristics"),
        ("asset_classes", _ASSET_PLACEHOLDER),
    ],
}


# ── Public injector ─────────────────────────────────────────────────────────


class WikiPrincipleInjector:
    """Reads the LLM Wiki and injects learned principles into agent prompts.

    Usage:
        injector = WikiPrincipleInjector()
        prefix = injector.inject_into_prompt(
            agent="catalyst_scout",
            country="MY",
            asset_class="industrial_land",
        )
        system_prompt = prefix + BASE_SYSTEM_PROMPT
    """

    def __init__(self) -> None:
        self._store = PrincipleConfidenceStore(
            path=_wiki_dir().parent / "wiki_principle_weights.json"
        )
        self._cache: dict[str, list[WikiPrinciple]] = {}

    # ── readers ─────────────────────────────────────────────────────────

    def _load_section(self, section: str, name: str, category: str) -> list[WikiPrinciple]:
        cache_key = f"{section}/{name}::{category}"
        if cache_key in self._cache:
            return self._cache[cache_key]
        md = _read_wiki_file(section, name)
        if not md:
            return []
        principles = extract_principles(
            md,
            category=category,
            evidence_ref=f"llm_wiki/{section}/{name}",
        )
        self._cache[cache_key] = principles
        return principles

    def _principles_for_agent(
        self,
        agent: str,
        country: str | None = None,
        asset_class: str | None = None,
    ) -> list[WikiPrinciple]:
        """Collect all relevant principles for an agent."""
        entries = _AGENT_SECTIONS.get(agent, [("root", "heuristics")])
        all_p: list[WikiPrinciple] = []
        for section, name in entries:
            # Resolve region/asset-class placeholders from the actual run; if the
            # placeholder can't be resolved, skip the section (never default to a
            # specific region or asset class).
            if name == _COUNTRY_PLACEHOLDER:
                if not country:
                    continue
                resolved_name = country.upper()
            elif name == _ASSET_PLACEHOLDER:
                if not asset_class:
                    continue
                resolved_name = asset_class
            else:
                resolved_name = name
            category = _SECTION_TO_CATEGORY.get(section, "catalyst_scout")
            all_p.extend(self._load_section(section, resolved_name, category))
        # Sort by confidence (descending), limit to 8 most relevant
        all_p.sort(key=lambda p: p.confidence, reverse=True)
        return all_p[:8]

    # ── prompt builder ────────────────────────────────────────────────────

    def inject_into_prompt(
        self,
        agent: str = "catalyst_scout",
        country: str = "MY",
        asset_class: str = "",
    ) -> str:
        """Build a principle prefix for an agent's system prompt.

        Returns a string like::

            ## Learned Principles (from prior LandIntel runs)

            1. [confidence=0.78] Infrastructure projects near a major
               highway correlate with a 2.3× price uplift within
               18 months.

            2. [confidence=0.65] Industrial parcels > 2ha in outlying
               districts sell 18% below the district average.

        When no principles exist yet (cold start), returns an empty string."""
        principles = self._principles_for_agent(agent, country, asset_class)
        if not principles:
            return ""

        lines = [
            "## Learned Principles (from prior LandIntel runs)",
            "Apply these heuristics when relevant; each carries a confidence weight.",
            "",
        ]
        for i, p in enumerate(principles, 1):
            w = self._store.get_weight(p.principle_id)
            lines.append(
                f"{i}. [confidence={w:.2f}] {p.statement}"
            )
        lines.append("")
        return "\n".join(lines)

    # ── feedback loop ─────────────────────────────────────────────────────

    def record_outcome(
        self,
        principle_id: str,
        was_useful: bool,
    ) -> None:
        """Called by the conductor after a discovery cycle to update confidence."""
        self._store.update(principle_id, was_useful)


__all__ = [
    "WikiPrincipleInjector",
    "WikiPrinciple",
    "PrincipleConfidenceStore",
    "extract_principles",
]
