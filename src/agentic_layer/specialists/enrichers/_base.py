"""Base class for public-registry enrichers."""
from __future__ import annotations

from typing import Any


class PublicRegistryEnricher:
    """Lookup size-proxy fields for a candidate against a public registry.

    Subclasses implement `lookup(candidate) -> dict | None`. The returned
    dict's keys are specialist-specific (e.g. a size enricher returns
    `size_proxy`).
    """

    category: str = ""
    registry_source: str = ""

    def lookup(self, candidate: dict[str, Any]) -> dict[str, Any] | None:
        raise NotImplementedError(
            f"{type(self).__name__}.lookup not implemented yet"
        )
