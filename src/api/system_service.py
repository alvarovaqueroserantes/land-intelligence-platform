"""Service layer for the cockpit **Backbone → Feature Flags** matrix.

A read-only view over :mod:`src.runtime.backbone_flags` — the single source of
truth for the agent-backbone feature flags' metadata + effective state. The
cockpit renders this as a grouped matrix so an operator can see, at a glance,
which backbone capabilities are active and which are operator-gated (and why).

Pure read; no keys, no mutation. The FE cross-references ``/providers/status``
for the actual key state behind the ``needsKeys`` flags.
"""
from __future__ import annotations

from typing import Any

from src.runtime.backbone_flags import GROUPS, all_flags


def system_flags() -> dict[str, Any]:
    """The backbone feature-flag matrix: ordered groups + flag descriptors."""
    return {"groups": list(GROUPS), "flags": all_flags()}


__all__ = ["system_flags"]
