"""Shared prompt building blocks for the Platform LandIntel agent fleet.

The centrepiece is the **operating doctrine** — a small, jurisdiction-neutral,
professional-register preamble folded into every agent's system prompt so the
whole fleet behaves consistently: it reasons for the parcel's *actual* market,
never carries one region's assumptions into another, and never leaks internal
scoring plumbing into client-facing output.
"""
from __future__ import annotations

from src.agentic_layer.prompts.doctrine import (
    PLATFORM_CORE_DOCTRINE,
    PLATFORM_MONEY_READONLY,
    doctrine_prefix,
    with_doctrine,
)

__all__ = ["PLATFORM_CORE_DOCTRINE", "PLATFORM_MONEY_READONLY", "doctrine_prefix", "with_doctrine"]
