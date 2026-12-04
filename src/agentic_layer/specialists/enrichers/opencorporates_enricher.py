"""S2 — OpenCorporates enricher.

Looks up an operator on OpenCorporates (~200M companies in 140+
jurisdictions) and returns its canonical OC company ID
(`<jurisdiction_code>/<company_number>`, e.g. `my/197801006236`).

OpenCorporates requires an API key for non-trivial usage. The key is
read from `OPENCORPORATES_API_KEY`. **When the key is absent, this
enricher gracefully no-ops** (`is_configured()` returns False) so the
qualify path stays operational on machines / CI without the key.

Reference: https://opencorporates.com/  ·  https://api.opencorporates.com/
"""
from __future__ import annotations

import os
import time
from typing import Any

from src.agentic_layer.specialists.enrichers._base import PublicRegistryEnricher
from src.config.logger import get_logger

logger = get_logger("OpenCorporatesEnricher")


OC_BASE_URL = "https://api.opencorporates.com/v0.4"
DEFAULT_TIMEOUT_S = 8.0

_LAST_CALL_TS: float = 0.0
_MIN_GAP_S = 0.4   # OC free tier is ~500 req/day; gentle throttle keeps us safe.


def _throttle() -> None:
    global _LAST_CALL_TS
    now = time.monotonic()
    elapsed = now - _LAST_CALL_TS
    if elapsed < _MIN_GAP_S:
        time.sleep(_MIN_GAP_S - elapsed)
    _LAST_CALL_TS = time.monotonic()


class OpenCorporatesEnricher(PublicRegistryEnricher):
    category = "multi"
    registry_source = "OpenCorporates"

    def __init__(self, *, timeout_s: float = DEFAULT_TIMEOUT_S) -> None:
        self.timeout_s = float(timeout_s)

    # ── Configuration ─────────────────────────────────────────────────

    @staticmethod
    def _api_key() -> str | None:
        key = os.getenv("OPENCORPORATES_API_KEY", "").strip()
        return key or None

    def is_configured(self) -> bool:
        """Whether the OC API key is present. Universal resolver checks
        this before sending traffic so we never 401 in production."""
        return self._api_key() is not None

    # ── Universal-resolver surface ────────────────────────────────────

    def resolve_company_id(
        self,
        *,
        canonical_name: str,
        country_iso2: str | None = None,
    ) -> str | None:
        """Find the OC company ID for an operator. Returns None on miss
        or when the API key is absent."""
        if not self.is_configured():
            return None
        clean_name = (canonical_name or "").strip()
        if not clean_name:
            return None

        try:
            import requests
        except ImportError:  # pragma: no cover
            return None

        jurisdiction = (country_iso2 or "").lower().strip()
        api_key = self._api_key()
        params: dict[str, Any] = {
            "q": clean_name,
            "api_token": api_key,
            "format": "json",
            # Prefer active records, sorted by name-match quality
            "order": "score",
            "per_page": 5,
        }
        if jurisdiction:
            params["jurisdiction_code"] = jurisdiction

        url = f"{OC_BASE_URL}/companies/search"
        _throttle()
        try:
            resp = requests.get(
                url,
                params=params,
                headers={
                    "User-Agent": "platform-landintel/1.0",
                    "Accept": "application/json",
                },
                timeout=self.timeout_s,
            )
            if resp.status_code == 401:
                logger.debug("OpenCorporates 401 — check OPENCORPORATES_API_KEY")
                return None
            resp.raise_for_status()
            payload = resp.json()
        except Exception as exc:  # noqa: BLE001
            logger.debug("OpenCorporates query failed for %s: %s", clean_name, exc)
            return None

        results = (
            payload.get("results", {})
                   .get("companies", []) or []
        )
        for entry in results:
            company = entry.get("company") or {}
            jur = (company.get("jurisdiction_code") or "").strip()
            number = (company.get("company_number") or "").strip()
            if jur and number:
                return f"{jur}/{number}"
        return None

    # ── PublicRegistryEnricher contract ───────────────────────────────

    def lookup(self, candidate: dict[str, Any]) -> dict[str, Any] | None:
        if not self.is_configured():
            return None
        canonical = (
            candidate.get("company_name") or candidate.get("name") or ""
        ).strip()
        country = (candidate.get("country_iso2") or candidate.get("country") or "").upper()[:2]
        if not canonical:
            return None
        oc_id = self.resolve_company_id(
            canonical_name=canonical, country_iso2=country or None,
        )
        if not oc_id:
            return None
        return {
            "opencorporates_id": oc_id,
            "opencorporates_url": f"https://opencorporates.com/companies/{oc_id}",
            "registry_source": f"{self.registry_source} ({oc_id})",
            "matched_operator": canonical,
            "match_method": "opencorporates_rest",
        }

    @classmethod
    def from_registry_spec(cls, spec: Any) -> OpenCorporatesEnricher:  # noqa: ARG003
        return cls()


def reset_throttle() -> None:
    """Test helper."""
    global _LAST_CALL_TS
    _LAST_CALL_TS = 0.0
