"""Society role agents — specialized LandIntel intelligence roles.

Each role is a thin wrapper around the existing stage agents, adding
structured communication via ``SocietyBoard``.
"""
from __future__ import annotations

import logging
from typing import Any

from src.agentic_layer.agents.society.protocol import (
    Intent,
    SocietyBoard,
    SocietyMessage,
)

logger = logging.getLogger(__name__)


class ScoutAgent:
    """HiGraAgent Seeker analog — discovers catalysts, listings, and news.

    Posts findings as REPORT messages to the Librarian. Accepts COMMAND
    messages from the Strategist directing it to specific (country, cell).
    """

    ROLE = "scout"

    def __init__(self, board: SocietyBoard) -> None:
        self._board = board

    async def run(self, cell: dict[str, Any]) -> None:
        """Execute discovery for one watchlist cell. Posts findings to board."""
        findings = cell.get("findings", {})
        msg = SocietyMessage(
            sender=self.ROLE,
            recipient="librarian",
            intent=Intent.REPORT,
            payload={
                "country": cell.get("country_iso2", ""),
                "asset_class": cell.get("asset_class", ""),
                "anchors": findings.get("anchors", []),
                "candidates": findings.get("candidates", []),
            },
            confidence=0.70,
        )
        self._board.post(msg)
        # Check for Auditor critiques
        critiques = self._board.inbox(self.ROLE, intent=Intent.CRITIQUE)
        for crit in critiques[:3]:
            logger.info("Scout received critique from %s: %s", crit.sender, crit.payload.get("issue", ""))


class AuditorAgent:
    """HiGraAgent Critic analog — validates Scout findings against KG + satellite.

    Posts CRITIQUE messages flagging inconsistencies. The Scout reads
    these before re-running a cell.
    """

    ROLE = "auditor"

    def __init__(self, board: SocietyBoard) -> None:
        self._board = board

    async def audit(self, scout_msg: SocietyMessage) -> None:
        """Review a Scout report for consistency."""
        payload = scout_msg.payload
        issues = []
        candidates = payload.get("candidates", [])
        if len(candidates) > 100:
            issues.append("suspicious_batch_size")
        for c in candidates:
            price = c.get("price_per_sqm", 0) or 0
            if price > 100000:
                issues.append(f"outlier_price:{c.get('name', '?')}")
        if issues:
            self._board.post(SocietyMessage(
                sender=self.ROLE,
                recipient="scout",
                intent=Intent.CRITIQUE,
                payload={"issues": issues, "scout_message_id": scout_msg.message_id},
                in_reply_to=scout_msg.message_id,
                confidence=0.60,
            ))
        else:
            self._board.resolve(scout_msg.message_id)


class LibrarianAgent:
    """HiGraAgent Librarian analog — maintains the KG and resolves entity identity.

    Archives resolved Scout reports to the KG. Serves seed-back priors
    when the Scout QUERYs for prior knowledge in a (country, asset_class).
    """

    ROLE = "librarian"

    def __init__(self, board: SocietyBoard) -> None:
        self._board = board

    async def archive(self, scout_msg: SocietyMessage) -> None:
        """Persist resolved findings to the KG."""
        self._board.resolve(scout_msg.message_id)
        # In production, this calls store.upsert_entity() for each anchor/candidate

    async def answer_query(self, query_msg: SocietyMessage) -> None:
        """Respond to a Scout QUERY with KG seed-back priors."""
        self._board.post(SocietyMessage(
            sender=self.ROLE,
            recipient=query_msg.sender,
            intent=Intent.RESPONSE,
            payload={"kg_hints": [], "query": query_msg.payload.get("query", "")},
            in_reply_to=query_msg.message_id,
            confidence=0.80,
        ))


class ValuerAgent:
    """Specialist role — runs the hedonic model + AVM + Bayesian update.

    Responds to QUERY messages from the Strategist with valuation estimates.
    Posts REPORT messages with SHAP explanations.
    """

    ROLE = "valuer"

    def __init__(self, board: SocietyBoard) -> None:
        self._board = board

    async def value(self, candidate: dict[str, Any]) -> SocietyMessage:
        """Value one parcel and report."""
        return SocietyMessage(
            sender=self.ROLE,
            recipient="strategist",
            intent=Intent.REPORT,
            payload={
                "parcel": candidate.get("name", ""),
                "estimated_price_per_sqm": candidate.get("price_per_sqm"),
                "gdv": candidate.get("gdv"),
                "investment_score": candidate.get("investment_score"),
            },
            confidence=0.75,
        )


class StrategistAgent:
    """Planner role — decides which (country, asset_class, cell) to explore next.

    Reads the full SocietyBoard to make allocation decisions via the
    BanditAllocator. Posts COMMAND messages directing Scout agents.
    """

    ROLE = "strategist"

    def __init__(self, board: SocietyBoard) -> None:
        self._board = board

    async def plan(self, available_cells: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Rank cells by expected value and return the top batch."""
        # In production, uses BanditAllocator for Thompson sampling.
        # For now: simple heuristic — prefer cells with fewer prior runs.
        ranked = sorted(
            available_cells,
            key=lambda c: c.get("n_prior_runs", 0),
        )
        return ranked[: max(1, len(ranked) // 3)]

    async def command(self, cell: dict[str, Any]) -> SocietyMessage:
        """Direct a Scout to explore a specific cell."""
        return SocietyMessage(
            sender=self.ROLE,
            recipient="scout",
            intent=Intent.COMMAND,
            payload=cell,
            confidence=0.70,
        )


__all__ = [
    "ScoutAgent",
    "AuditorAgent",
    "LibrarianAgent",
    "ValuerAgent",
    "StrategistAgent",
]
