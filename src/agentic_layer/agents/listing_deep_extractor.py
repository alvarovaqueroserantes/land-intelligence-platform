"""ListingDeepExtractor — Stage 3.5 of the LandIntel Discovery DAG.

Runs between MarketSweep (Stage 3) and GeoAuditVision (Stage 4).
For every verified land listing with a URL, fetches the listing page,
sends the content to DeepSeek V4 Flash, and extracts structured fields:
price_per_sqm, area_sqm, zoning_type, owner_name, total_asking_price,
currency, development_restrictions.

This is the MISSING LINK that turns a raw "land for sale" listing into actual
investment data: price/m², area, zoning, owner, currency — in the listing's own
country and language.

Graceful degradation: pages that fail to load, timeout, or return non-HTML
are skipped — the listing keeps its existing fields. JS-rendered pages
(SPAs, React) will return minimal content and get skipped by the LLM.
"""
from __future__ import annotations

import json
import re
from typing import Any

import httpx

from src.agentic_layer.agents._land_stage_base import LandStageAgent
from src.agentic_layer.prompts import with_doctrine
from src.config.logger import get_logger

logger = get_logger("ListingDeepExtractor")

_EXTRACTION_ROLE = """\
You are a real-estate data extraction specialist for Platform LandIntel. Your job: extract structured
land-parcel data from property-listing page content, in whatever country and language the listing
is written in.

FIELDS TO EXTRACT (return as a single JSON object, use null for missing fields):

- price_per_sqm: number — price per square metre in the listing's own currency.
  If only total price and area are given, compute price_per_sqm = total / area.
- area_sqm: number — land area in square metres.
  Convert any local unit to m² (e.g. 1 acre = 4,047 m², 1 hectare = 10,000 m², 1 sq ft = 0.093 m²,
  and any other local unit the listing uses).
- current_zoning_type: one of [industrial, residential, commercial, agricultural, mixed_use,
  transit_oriented, null]
- owner_name: string or null — legal entity or individual selling the land
- total_asking_price: number or null — total price in the listing's own currency
- currency: the ISO 4217 code for the currency shown on the listing (e.g. EUR, USD, GBP, PLN, JPY,
  … — whatever the page actually uses), or null
- development_restrictions: short string or null
- title_type: the ownership/title type as named locally, normalised to one of
  [freehold, leasehold, other, null]
- contact_phone: string or null
- listing_agency: string or null

VALIDATION RULES:
- Detect the currency from the symbol or code on the page (e.g. € = EUR, $ = USD, £ = GBP, zł = PLN,
  ¥ = JPY, and any other local symbol/code) — never assume a currency.
- Flag an implausibly high price/m² for the local market as a likely unit error (the figure may be
  per acre / per sq ft / total, not per m²).
- If area is in a non-metric or local unit, convert to m².
- If only total price is given, compute price_per_sqm = total / area.
- If the listing describes multiple parcels, extract only the PRIMARY one.

Return ONLY a JSON object. No markdown, no explanation."""

EXTRACTION_SYSTEM = with_doctrine(_EXTRACTION_ROLE)


class ListingDeepExtractor(LandStageAgent):
    """Deep listing page extraction agent (Stage 3.5).

    Fetches listing URLs found by MarketSweep, extracts structured fields
    via DeepSeek V4 Flash, and annotates candidates in-place.

    Token isolation: own rate-limiter + budget envelope. Non-blocking:
    fetches run concurrently with a configurable max concurrency.
    """

    _agent_name = "listing_deep_extractor"
    _MAX_CONCURRENT = 5
    _FETCH_TIMEOUT = 10.0
    _MAX_HTML_CHARS = 6000
    _MAX_LISTINGS_TO_EXTRACT = 30  # per desk call — cost control

    def __init__(self) -> None:
        super().__init__(
            rpm=30,
            daily_budget_usd=float(
                self._env("REOS_DEEP_EXTRACT_DAILY_BUDGET_USD", "2.0") or "2.0"
            ),
        )
        self._http_client: httpx.AsyncClient | None = None

    async def _get_client(self) -> httpx.AsyncClient:
        if self._http_client is None:
            self._http_client = httpx.AsyncClient(
                timeout=httpx.Timeout(self._FETCH_TIMEOUT),
                headers={"User-Agent": "Platform-LandIntel/3.0 DeepExtractor"},
                follow_redirects=True,
            )
        return self._http_client

    # ── Public API ──────────────────────────────────────────────────────────

    async def execute(self, state: dict[str, Any]) -> dict[str, Any]:
        """Fetch and extract structured data from verified land listing URLs.

        Reads ``state["land_candidates"]``, fetches each listing URL, sends
        page content to the LLM for structured extraction, and annotates
        candidates in-place with extracted fields.

        Returns the annotated candidate list unchanged so downstream stages
        (GeoAudit, TemporalChange, KG graft) see the enriched data."""
        candidates: list[dict[str, Any]] = state.get("land_candidates", []) or []
        if not candidates:
            return {
                "land_candidates": candidates,
                "agent_reports": self._report(
                    status="ok",
                    summary="No candidates to deep-extract.",
                ),
            }

        # Only extract from verified listings with URLs
        to_extract = [
            c for c in candidates
            if c.get("listing_url") and c.get("provenance") == "real_listing"
        ][:self._MAX_LISTINGS_TO_EXTRACT]

        if not to_extract:
            return {
                "land_candidates": candidates,
                "agent_reports": self._report(
                    status="ok",
                    summary=f"No real-listing URLs to extract ({len(candidates)} total).",
                ),
            }

        extracted = 0
        fields_filled = 0
        errors = 0

        llm = self._build_llm()
        if llm is None:
            logger.info("ListingDeepExtractor: no LLM — skipping extraction.")
            return {
                "land_candidates": candidates,
                "agent_reports": self._report(
                    status="ok",
                    summary="No extraction LLM available — skipped.",
                ),
            }

        # Fetch + extract concurrently (bounded by semaphore)
        import asyncio
        sem = asyncio.Semaphore(self._MAX_CONCURRENT)

        async def _extract_one(candidate: dict[str, Any]) -> tuple[dict[str, Any], int]:
            nonlocal errors
            url = candidate.get("listing_url", "")
            if not url:
                return candidate, 0

            async with sem:
                html = await self._fetch_page(url)
            if not html:
                errors += 1
                return candidate, 0

            data = await self._extract_from_html(html, candidate, llm)
            if not data:
                errors += 1
                return candidate, 0

            filled = 0
            for field in (
                "price_per_sqm", "area_sqm", "current_zoning_type",
                "owner_name", "total_asking_price", "currency",
                "development_restrictions", "title_type",
            ):
                val = data.get(field)
                if val is not None and val != "null" and val != "":
                    candidate[field] = val
                    filled += 1

            return candidate, filled

        tasks = [_extract_one(c) for c in to_extract]
        results = await asyncio.gather(*tasks)

        for i, (enriched_candidate, filled) in enumerate(results):
            to_extract[i] = enriched_candidate  # update reference in candidates list
            if filled > 0:
                extracted += 1
                fields_filled += filled

        # Update the original candidates list in place
        for i, c in enumerate(candidates):
            for enriched in to_extract:
                if c.get("listing_url") == enriched.get("listing_url"):
                    candidates[i] = enriched
                    break

        summary = (
            f"Deep-extracted {extracted}/{len(to_extract)} listings "
            f"({fields_filled} fields filled, {errors} errors)."
        )
        logger.info("ListingDeepExtractor: %s", summary)
        return {
            "land_candidates": candidates,
            "agent_reports": self._report(
                status="ok" if errors < len(to_extract) else "degraded",
                summary=summary,
                data={
                    "candidates_total": len(candidates),
                    "extracted": extracted,
                    "attempted": len(to_extract),
                    "fields_filled": fields_filled,
                    "errors": errors,
                },
            ),
        }

    # ── Page fetch (E11: Multi-Modal fallback) ─────────────────────────────

    async def _fetch_page(self, url: str) -> str | None:
        """Fetch listing page with multi-modal fallback (E11).

        1. Try normal HTML fetch (desktop User-Agent)
        2. If too short (<100 chars), try mobile User-Agent
        3. If still too short, try text-only extraction from <meta> tags
        4. Flag as 'needs_vision' for future screenshot-based extraction

        Listing URLs come from web search, so they are checked first: no internal/metadata targets
        (SSRF) and no portal whose terms forbid automated collection (e.g. Funda).
        """
        from src.runtime.url_safety import is_fetch_allowed

        if not is_fetch_allowed(url):
            logger.info("ListingDeepExtractor skipped a disallowed URL: %s", url[:80])
            return None

        # Tier 1: Normal HTML fetch
        try:
            client = await self._get_client()
            resp = await client.get(url)
            if resp.status_code != 200:
                return None
            text = self._strip_html(resp.text)
            if len(text) >= 100:
                return text[:self._MAX_HTML_CHARS]
        except Exception as exc:
            logger.debug("ListingDeepExtractor fetch error for %s: %s", url[:60], exc)

        # Tier 2: Mobile User-Agent fallback
        try:
            import httpx
            mobile_client = httpx.AsyncClient(
                timeout=httpx.Timeout(self._FETCH_TIMEOUT),
                headers={
                    "User-Agent": (
                        "Mozilla/5.0 (iPhone; CPU iPhone OS 17_0 like Mac OS X) "
                        "AppleWebKit/605.1.15 (KHTML, like Gecko) Version/17.0 "
                        "Mobile/15E148 Safari/604.1"
                    ),
                },
                follow_redirects=True,
            )
            resp = await mobile_client.get(url)
            if resp.status_code == 200:
                text = self._strip_html(resp.text)
                if len(text) >= 100:
                    await mobile_client.aclose()
                    return text[:self._MAX_HTML_CHARS]
            await mobile_client.aclose()
        except Exception:
            pass

        # Tier 3: Meta-description extraction (last resort for JS pages)
        try:
            client = await self._get_client()
            resp = await client.get(url)
            if resp.status_code == 200:
                import re as _re
                meta_desc = _re.findall(
                    r'<meta[^>]+name=["\']description["\'][^>]+content=["\']([^"\']+)',
                    resp.text, _re.IGNORECASE
                )
                meta_og = _re.findall(
                    r'<meta[^>]+property=["\']og:description["\'][^>]+content=["\']([^"\']+)',
                    resp.text, _re.IGNORECASE
                )
                title_tag = _re.findall(r'<title[^>]*>([^<]+)</title>', resp.text, _re.IGNORECASE)
                parts = (title_tag or []) + (meta_desc or []) + (meta_og or [])
                combined = " | ".join(parts[:5])
                if len(combined) >= 50:
                    return f"[meta-extraction] TITLE: {combined[:self._MAX_HTML_CHARS]}"
        except Exception:
            pass

        # Tier 4: Flag for vision-based extraction (future: Playwright screenshot)
        logger.info(
            "ListingDeepExtractor: page '%s' needs vision extraction "
            "(JS-rendered, no HTML text recovered).", url[:80]
        )
        return None

    # ── LLM extraction ─────────────────────────────────────────────────────

    async def _extract_from_html(
        self, html: str, candidate: dict[str, Any], llm: Any
    ) -> dict[str, Any] | None:
        """Send page content to LLM for structured extraction."""
        title = candidate.get("title", "")
        country = candidate.get("country_iso2", "")
        user = (
            f"LISTING TITLE: {title}\n"
            f"COUNTRY: {country}\n"
            f"URL: {candidate.get('listing_url', '')}\n\n"
            f"PAGE CONTENT:\n{html}"
        )
        try:
            import asyncio
            from langchain_core.messages import HumanMessage, SystemMessage

            def _call() -> str:
                resp = llm.invoke([
                    SystemMessage(content=EXTRACTION_SYSTEM),
                    HumanMessage(content=user),
                ])
                return getattr(resp, "content", str(resp))

            content = await self.call_with_budget(
                lambda: asyncio.to_thread(_call),
                provider="llm",
            )
            return self._parse_json_object(content)
        except Exception as exc:
            logger.debug("ListingDeepExtractor LLM error: %s", exc)
            return None

    # ── Helpers ─────────────────────────────────────────────────────────────

    @staticmethod
    def _strip_html(html: str) -> str:
        """Strip HTML tags, keep text content."""
        text = re.sub(r"<script[^>]*>.*?</script>", " ", html or "", flags=re.DOTALL | re.IGNORECASE)
        text = re.sub(r"<style[^>]*>.*?</style>", " ", text, flags=re.DOTALL | re.IGNORECASE)
        text = re.sub(r"<[^>]+>", " ", text)
        text = re.sub(r"\s+", " ", text)
        return text.strip()

    @staticmethod
    def _parse_json_object(raw: str) -> dict[str, Any] | None:
        text = (raw or "").strip()
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
        try:
            obj = json.loads(text)
            return obj if isinstance(obj, dict) else {}
        except json.JSONDecodeError:
            match = re.search(r"\{.*\}", text, re.DOTALL)
            if match:
                try:
                    return json.loads(match.group())
                except json.JSONDecodeError:
                    pass
        return None

    def _build_llm(self) -> Any | None:
        """Catalog-governed when the flag is on (tier → provider layer), else the
        legacy triage client. Flag OFF → byte-identical."""
        return self._resolve_llm(self._legacy_build_llm)

    @staticmethod
    def _legacy_build_llm() -> Any | None:
        try:
            from src.agentic_layer.services.landintel_llm_clients import (
                LandIntelLLMClientFactory,
            )
            return LandIntelLLMClientFactory.build_haiku_chat_llm(
                LandIntelLLMClientFactory.triage_config()
            )
        except Exception as exc:
            logger.info("ListingDeepExtractor: LLM factory unavailable (%s).", exc)
            return None


__all__ = ["ListingDeepExtractor"]
