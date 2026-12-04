"""Place-Details review → evidence adapter (P3).

Pure functions that turn Google Place Details reviews into the evidence-item
shape the per-asset-class land specialists already consume
(``{"source", "snippet", "url", ...}``), and surface any explicit
area / price / valuation a review cites as a Tier-1 ``WEB_EVIDENCE_CITED`` signal.

No I/O, no provider calls — just shaping + the shared land-signal scan
(``specialists._base.scan_evidence_for_explicit_volume``), so the extraction
rules never diverge from what the specialist applies.
"""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

from src.agentic_layer.specialists._base import scan_evidence_for_explicit_volume

EVIDENCE_SOURCE = "google_place_details"


def reviews_to_evidence_items(
    reviews: list[dict[str, Any]] | None,
    *,
    place_url: str | None = None,
) -> list[dict[str, Any]]:
    """Map normalized reviews (``{text, rating, author}``) to evidence items.

    Empty-text reviews are dropped. Each item carries the review text as
    ``snippet`` so the specialists' Tier-1 regex scan can read it directly.
    """
    items: list[dict[str, Any]] = []
    now = datetime.now(UTC).isoformat()
    for review in reviews or []:
        text = str((review or {}).get("text") or "").strip()
        if not text:
            continue
        items.append(
            {
                "source": EVIDENCE_SOURCE,
                "snippet": text,
                "url": str(place_url or "").strip() or None,
                "rating": review.get("rating"),
                "author": review.get("author"),
                "retrieved_at": now,
            }
        )
    return items


def review_volume_signal(
    reviews: list[dict[str, Any]] | None,
    *,
    place_url: str | None = None,
) -> tuple[float | None, str | None]:
    """Return ``(estimate, citation)`` if any review cites an explicit land
    signal (e.g. "5,000 sqm plot", "RM 1,200 per sqm"), else ``(None, None)`` —
    reusing the specialists' own Tier-1 scan so the number is identical to what
    the specialist would extract. (Return tuple's first slot keeps the stable
    ``gdv`` shape, carrying the land valuation estimate.)"""
    items = reviews_to_evidence_items(reviews, place_url=place_url)
    return scan_evidence_for_explicit_volume(items)


__all__ = ["EVIDENCE_SOURCE", "reviews_to_evidence_items", "review_volume_signal"]
