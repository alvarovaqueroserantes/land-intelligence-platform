"""S2 — GLEIF enricher.

Looks up an operator's Legal Entity Identifier (LEI) on GLEIF's free
public Level-1 API. LEIs are 20-character ISO-17442 codes assigned by
GLEIF to every entity engaging in financial transactions globally —
they're mandatory for many regulated transactions and broadly available
for the kinds of operators LandIntel sees (large industrial groups,
publicly-listed companies, banks, insurers).

Reference: https://www.gleif.org/  ·  https://api.gleif.org/
The Level-1 API requires no key.
"""
from __future__ import annotations

import re
import time
from typing import Any

from src.agentic_layer.specialists.enrichers._base import PublicRegistryEnricher
from src.config.logger import get_logger

logger = get_logger("GleifEnricher")


GLEIF_API_BASE = "https://api.gleif.org/api/v1"
DEFAULT_TIMEOUT_S = 6.0
LEI_REGEX = re.compile(r"^[A-Z0-9]{18}[0-9]{2}$")

_LAST_CALL_TS: float = 0.0
_MIN_GAP_S = 0.25   # GLEIF is generous; modest throttle keeps us polite.


def _throttle() -> None:
    global _LAST_CALL_TS
    now = time.monotonic()
    elapsed = now - _LAST_CALL_TS
    if elapsed < _MIN_GAP_S:
        time.sleep(_MIN_GAP_S - elapsed)
    _LAST_CALL_TS = time.monotonic()


class GleifEnricher(PublicRegistryEnricher):
    category = "multi"
    registry_source = "GLEIF"

    def __init__(self, *, timeout_s: float = DEFAULT_TIMEOUT_S) -> None:
        self.timeout_s = float(timeout_s)

    # ── Universal-resolver surface ────────────────────────────────────

    def resolve_lei(
        self,
        *,
        canonical_name: str,
        country_iso2: str | None = None,
    ) -> str | None:
        """Find the LEI for an operator. Returns None when no confident
        match is found.

        Uses GLEIF's `/lei-records` autocomplete endpoint which performs
        a fuzzy match on entity legal name. We filter to ISSUED status
        and (when supplied) the operator's country.
        """
        clean_name = (canonical_name or "").strip()
        if not clean_name:
            return None

        try:
            import requests
        except ImportError:  # pragma: no cover
            return None

        country_iso = (country_iso2 or "").upper().strip()
        params: dict[str, Any] = {
            "filter[entity.legalName]": clean_name,
            "filter[entity.status]":    "ACTIVE",
            "page[size]":               "5",
        }
        if country_iso:
            params["filter[entity.legalAddress.country]"] = country_iso

        url = f"{GLEIF_API_BASE}/lei-records"
        _throttle()
        try:
            resp = requests.get(
                url,
                params=params,
                headers={
                    "User-Agent": "platform-landintel/1.0",
                    "Accept":     "application/vnd.api+json",
                },
                timeout=self.timeout_s,
            )
            resp.raise_for_status()
            payload = resp.json()
        except Exception as exc:  # noqa: BLE001
            logger.debug("GLEIF query failed for %s: %s", clean_name, exc)
            return None

        for record in payload.get("data", []) or []:
            lei = record.get("id") or record.get("attributes", {}).get("lei")
            if lei and LEI_REGEX.match(str(lei)):
                return str(lei)
        return None

    # ── PublicRegistryEnricher contract ───────────────────────────────

    def lookup(self, candidate: dict[str, Any]) -> dict[str, Any] | None:
        canonical = (
            candidate.get("company_name") or candidate.get("name") or ""
        ).strip()
        country = (candidate.get("country_iso2") or candidate.get("country") or "").upper()[:2]
        if not canonical:
            return None
        lei = self.resolve_lei(
            canonical_name=canonical, country_iso2=country or None,
        )
        if not lei:
            return None
        return {
            "gleif_lei": lei,
            "gleif_url": f"https://search.gleif.org/#/record/{lei}",
            "registry_source": f"{self.registry_source} ({lei})",
            "matched_operator": canonical,
            "match_method": "gleif_level1_api",
        }

    @classmethod
    def from_registry_spec(cls, spec: Any) -> GleifEnricher:  # noqa: ARG003
        return cls()


def reset_throttle() -> None:
    """Test helper."""
    global _LAST_CALL_TS
    _LAST_CALL_TS = 0.0
