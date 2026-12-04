"""S4 — ISIC sub-tree lookup tool.

Wraps the existing `services/isic_resolver.py` (built in Sprint 1.2)
so the country-bootstrap agent can resolve an internal category to its
ISIC Rev. 4 sub-tree without re-implementing the lookup.

Pure-Python, no network — cheapest tool in the agent's belt. Always
runs first to ground the ISIC code that drives every subsequent tool's
query.
"""
from __future__ import annotations

from typing import Any

from src.agentic_layer.agents.tools._base import BaseDiscoveryTool, ToolResult
from src.agentic_layer.services.isic_resolver import (
    category_to_isic,
    isic_metadata,
)


class IsicSubtreeTool(BaseDiscoveryTool):
    tool_id = "isic_subtree"

    def lookup(self, *, internal_category: str) -> ToolResult:
        """Resolve `internal_category` → ISIC code + parent section
        metadata."""
        if not internal_category:
            return self._build_result(
                query="<empty>",
                payload={},
                fetch_status="error",
                error="empty_category",
            )
        code = category_to_isic(internal_category)
        meta = isic_metadata(internal_category)
        if not code or not meta:
            return self._build_result(
                query=internal_category,
                payload={},
                fetch_status="no_match",
                error=f"no ISIC entry for {internal_category!r}",
            )
        payload: dict[str, Any] = {
            "internal_category":     internal_category,
            "primary_isic_code":     code,
            "label":                 meta.label,
            "parent_section":        meta.parent_section,
            "parent_section_label":  meta.parent_section_label,
            "parent_division":       meta.parent_division,
            "parent_division_label": meta.parent_division_label,
            "related_codes":         list(meta.related_codes),
            "notes":                 meta.notes,
        }
        return self._build_result(
            query=internal_category,
            payload=payload,
            citations=(
                "United Nations Statistics Division — ISIC Rev. 4",
                "https://unstats.un.org/unsd/classifications/Econ/isic",
            ),
        )
