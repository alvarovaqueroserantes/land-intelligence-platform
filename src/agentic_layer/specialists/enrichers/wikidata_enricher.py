"""S2 — Wikidata enricher.

Looks up an operator by name (+ optional country ISO-2) on Wikidata's
public SPARQL endpoint, returning the Q-number for the best match.

Two surfaces:

  1. `WikidataEnricher.resolve_qid(canonical_name, country_iso2)` — the
     **universal-entity-resolver** path. Returns a string `Qxxxxxx` or
     None. Used by `services/universal_entity_resolver.py` to fill the
     `wikidata_qid` slot on a `CapacityRecord`.
  2. `WikidataEnricher.lookup(candidate)` — the **PublicRegistryEnricher**
     contract used by the H2.A multi-registry fan-out. Returns a dict
     carrying the QID + a `wikidata_url` citation when available, so a
     Wikidata-confirmed operator counts as a Tier-2 registry hit.

Wikidata is free, requires no API key, and supports rate-limited SPARQL
queries at `https://query.wikidata.org/sparql`. We send a polite
User-Agent + cap requests at 1/sec per the public terms of use.

Reference: https://query.wikidata.org/  ·  https://www.wikidata.org/
"""
from __future__ import annotations

import re
import time
from typing import Any

from src.agentic_layer.specialists.enrichers._base import PublicRegistryEnricher
from src.config.logger import get_logger

logger = get_logger("WikidataEnricher")


WIKIDATA_SPARQL_ENDPOINT = "https://query.wikidata.org/sparql"
WIKIDATA_USER_AGENT = (
    "platform-landintel/1.0 "
    "(https://github.com/anthropic; contact: ops@arx)"
)
DEFAULT_TIMEOUT_S = 8.0
QID_REGEX = re.compile(r"^Q\d+$")

# Module-level rate limiter so concurrent enricher fan-out doesn't blow
# Wikidata's 1-req/sec etiquette. The cache layer above handles burst
# protection on hot ops.
_LAST_CALL_TS: float = 0.0
_MIN_GAP_S = 1.0


def _throttle() -> None:
    global _LAST_CALL_TS
    now = time.monotonic()
    elapsed = now - _LAST_CALL_TS
    if elapsed < _MIN_GAP_S:
        time.sleep(_MIN_GAP_S - elapsed)
    _LAST_CALL_TS = time.monotonic()


# ── Public surface ─────────────────────────────────────────────────────────


class WikidataEnricher(PublicRegistryEnricher):
    category = "multi"   # multi-category — any operator can have a QID
    registry_source = "Wikidata"

    def __init__(self, *, timeout_s: float = DEFAULT_TIMEOUT_S) -> None:
        self.timeout_s = float(timeout_s)

    # ── Universal-resolver surface ────────────────────────────────────

    def resolve_qid(
        self,
        *,
        canonical_name: str,
        country_iso2: str | None = None,
    ) -> str | None:
        """Find the Wikidata Q-number for an operator. Returns None when
        no confident match is found (or when the network call fails).

        Strategy: SPARQL search for entities whose label or alias matches
        `canonical_name` exactly (case-insensitive), instance-of a
        business-like class (Q4830453 = business enterprise, Q43229 =
        organization), and optionally tied to the country.
        """
        clean_name = (canonical_name or "").strip()
        if not clean_name:
            return None

        try:
            # Lazy import — keeps cold-start cheap when the resolver is off.
            import requests
        except ImportError:  # pragma: no cover
            return None

        country_iso = (country_iso2 or "").upper().strip()
        query = self._build_sparql(clean_name, country_iso)
        _throttle()
        try:
            resp = requests.get(
                WIKIDATA_SPARQL_ENDPOINT,
                params={"query": query, "format": "json"},
                headers={"User-Agent": WIKIDATA_USER_AGENT,
                         "Accept": "application/sparql-results+json"},
                timeout=self.timeout_s,
            )
            resp.raise_for_status()
            payload = resp.json()
        except Exception as exc:  # noqa: BLE001
            logger.debug("Wikidata SPARQL failed for %s: %s", clean_name, exc)
            return None

        bindings = payload.get("results", {}).get("bindings", []) or []
        for binding in bindings:
            item = binding.get("item", {}).get("value", "")
            # item is like "http://www.wikidata.org/entity/Q123456"
            qid = item.rsplit("/", 1)[-1] if item else None
            if qid and QID_REGEX.match(qid):
                return qid
        return None

    # ── PublicRegistryEnricher contract ───────────────────────────────

    def lookup(self, candidate: dict[str, Any]) -> dict[str, Any] | None:
        canonical = (
            candidate.get("company_name") or candidate.get("name") or ""
        ).strip()
        country = (candidate.get("country_iso2") or candidate.get("country") or "").upper()[:2]
        if not canonical:
            return None
        qid = self.resolve_qid(canonical_name=canonical, country_iso2=country or None)
        if not qid:
            return None
        return {
            "wikidata_qid": qid,
            "wikidata_url": f"https://www.wikidata.org/wiki/{qid}",
            "registry_source": f"{self.registry_source} ({qid})",
            "matched_operator": canonical,
            "match_method": "wikidata_sparql",
        }

    # ── Internals ─────────────────────────────────────────────────────

    @staticmethod
    def _build_sparql(name: str, country_iso2: str) -> str:
        # `LABEL EXACTMATCH` is via FILTER on rdfs:label — case-insensitive.
        escaped = name.replace('"', '\\"')
        # `P17` = country. `P31/wdt:P279*` = instance of / subclass of any.
        # `Q4830453` business enterprise; `Q43229` organization.
        country_clause = ""
        if country_iso2:
            country_clause = (
                f"  ?item wdt:P17 ?country . "
                f"  ?country wdt:P297 \"{country_iso2}\" ."
            )
        return f"""
SELECT ?item WHERE {{
  ?item rdfs:label|skos:altLabel ?label .
  FILTER(LCASE(STR(?label)) = LCASE("{escaped}"))
  ?item wdt:P31/wdt:P279* ?type .
  VALUES ?type {{ wd:Q4830453 wd:Q43229 wd:Q783794 wd:Q6881511 }}
  {country_clause}
}}
LIMIT 5
""".strip()

    @classmethod
    def from_registry_spec(cls, spec: Any) -> WikidataEnricher:  # noqa: ARG003
        """For symmetry with the legacy enrichers — accepts a spec
        but ignores it (Wikidata has no CSV path)."""
        return cls()


# ── Testing helper ─────────────────────────────────────────────────────────


def reset_throttle() -> None:
    """Test helper: zero the inter-call rate limiter so unit tests
    don't sleep."""
    global _LAST_CALL_TS
    _LAST_CALL_TS = 0.0
