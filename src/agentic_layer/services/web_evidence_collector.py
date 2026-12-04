"""WebEvidenceCollector — Phase 5 (G-09 / TD-006) facade.

Phase-5 facade over the web-evidence collection path: Brave Search primary,
DDGS fallback, chunked timeout enforcement, per-candidate evidence fetch.

  • Phase 1 (G-02) — geocode service consumes evidence URLs for fallback.
  • Phase 3 (G-07) — provenance bundle consumes evidence items.
  • Phase 6 (G-10) — Constitutional critique cites evidence_items.

Phase-5b (D-011): the web-search PRIMITIVES (`search_web`, `search_web_with_backoff`)
now own their logic here (moved verbatim from `LandIntelAgent._search_web_with_fallback`
/ `_search_web_with_backoff`, which become thin wrappers). The higher-level
`fetch_*_evidence` paths still delegate to the agent and migrate in a later sub-PR.

Reference: docs-vault:docs/08-knowledge/wtb/improvement-plan/2026-05-09_sitescout-improvement-plan.md §8 G-09.
"""
from __future__ import annotations

import logging
import os
import time
from typing import Any

logger = logging.getLogger(__name__)

try:  # optional dependency — mirrors the guarded import in land_intel_agent.py
    from ddgs import DDGS as DuckDuckGoSearchClient
except Exception:  # noqa: BLE001
    DuckDuckGoSearchClient = None


class WebEvidenceCollector:
    """Phase-5 typed facade over the agent's web evidence path.

    The web-search primitives own their logic here; the agent's
    `_search_web_with_fallback` / `_search_web_with_backoff` delegate to
    `search_web` / `search_web_with_backoff`. The `fetch_*_evidence` paths
    still delegate to the agent (migrate in a later sub-PR).
    """

    def __init__(self, *, agent: Any) -> None:
        self._agent = agent
        # Lever 4 — short-TTL in-process query cache. The market-intel pass and
        # the per-candidate evidence pass both flow through `search_web`, so a
        # single query asked twice inside one run (or by overlapping polyglot
        # stages) hits the cache instead of Brave. Bypassed in testing mode.
        self._query_cache: dict[tuple[str, int], tuple[float, dict[str, Any]]] = {}

    def _query_cache_ttl(self) -> float:
        try:
            return float(os.getenv("REOS_LANDINTEL_WEB_EVIDENCE_CACHE_TTL_SECONDS", "300"))
        except ValueError:
            return 300.0

    def _query_cache_enabled(self) -> bool:
        return os.getenv("REOS_LANDINTEL_WEB_EVIDENCE_CACHE", "1").strip().lower() not in {
            "0", "false", "no", "off",
        }

    # ------------------------------------------------------------------
    # Web-search primitives (Phase-5b — own their logic)
    # ------------------------------------------------------------------

    def search_web(
        self, query: str, *, count: int = 5, testing_mode: bool = False
    ) -> dict[str, Any]:
        """Brave-first / DDGS-fallback web search.

        Returns a structured result dict. In testing mode (or when
        ``REOS_TESTING_MODE=1``) Brave is bypassed and the cascade falls through
        to the DuckDuckGo fallbacks. Reads the provider instances from the agent.
        """
        agent = self._agent
        # Lever 4 — serve a fresh cached result (dedupe identical queries within
        # a run). Disabled in testing mode so tests see the live cascade.
        cache_live = (
            self._query_cache_enabled()
            and not testing_mode
            and os.getenv("REOS_TESTING_MODE") != "1"
        )
        cache_key = (query.strip().lower(), int(count))
        if cache_live:
            hit = self._query_cache.get(cache_key)
            if hit is not None and (time.time() - hit[0]) <= self._query_cache_ttl():
                return hit[1]

        if testing_mode or os.getenv("REOS_TESTING_MODE") == "1":
            # Force DuckDuckGo in testing mode
            brave_status = "testing_bypass"
            brave_message = "Brave Search bypassed in Testing Mode."
        else:
            brave_availability = agent.web_search_provider.availability().to_dict()
            brave_result = agent.web_search_provider.search_web(query=query, count=count)
            brave_status = str(brave_result.get("status", brave_availability.get("status", "unknown"))).strip().lower()
            brave_message = str(brave_result.get("message", brave_availability.get("message", ""))).strip()

        if brave_status in {"ok", "empty"}:
            results = list(brave_result.get("results", []))
            snippet = " ".join(
                str(item.get("description", "")).strip()
                for item in results
                if isinstance(item, dict)
            ).strip()
            payload = {
                "provider": agent.web_search_provider.provider_name,
                "status": brave_status,
                "query": query,
                "message": brave_message,
                "primary_provider": agent.web_search_provider.provider_name,
                "primary_status": brave_status,
                "primary_message": brave_message,
                "results": results,
                "snippet_preview": snippet[:400] if snippet else "",
            }
            if cache_live:
                self._query_cache[cache_key] = (time.time(), payload)
            return payload

        if DuckDuckGoSearchClient is not None:
            try:
                with DuckDuckGoSearchClient() as ddgs:
                    raw_results = list(ddgs.text(query, max_results=max(1, int(count))))
                results = [
                    {
                        "title": str(item.get("title", "")).strip(),
                        "url": str(item.get("href", item.get("url", ""))).strip(),
                        "description": str(item.get("body", item.get("description", ""))).strip(),
                    }
                    for item in raw_results
                    if isinstance(item, dict)
                ]
                snippet = " ".join(item["description"] for item in results if item.get("description")).strip()
                return {
                    "provider": "duckduckgo",
                    "status": "ok" if results else "empty",
                    "query": query,
                    "message": f"{brave_message} Using duckduckgo-search fallback.".strip(),
                    "primary_provider": agent.web_search_provider.provider_name,
                    "primary_status": brave_status,
                    "primary_message": brave_message,
                    "fallback_provider": "duckduckgo",
                    "results": results,
                    "snippet_preview": snippet[:400] if snippet else "",
                }
            except Exception as exc:
                logger.warning("duckduckgo-search fallback failed for query '%s'. Error: %s", query, exc)

        if agent.search_tool is not None:
            try:
                snippet = str(agent.search_tool.invoke(query) or "").strip()
                ddg_status = "ok" if snippet else "empty"
                ddg_message = (
                    f"{brave_message} Using DuckDuckGo fallback."
                    if brave_message
                    else "DuckDuckGo fallback completed."
                )
                return {
                    "provider": "duckduckgo",
                    "status": ddg_status,
                    "query": query,
                    "message": ddg_message,
                    "primary_provider": agent.web_search_provider.provider_name,
                    "primary_status": brave_status,
                    "primary_message": brave_message,
                    "fallback_provider": "duckduckgo",
                    "results": [{"title": "DuckDuckGo snippet", "url": "", "description": snippet}] if snippet else [],
                    "snippet_preview": snippet[:400] if snippet else "",
                }
            except Exception as exc:
                ddg_error = str(exc).strip()
                combined = brave_message or "Brave Search failed."
                if ddg_error:
                    combined = f"{combined} DuckDuckGo fallback failed: {ddg_error}"
                return {
                    "provider": agent.web_search_provider.provider_name,
                    "status": "error",
                    "query": query,
                    "message": combined,
                    "primary_provider": agent.web_search_provider.provider_name,
                    "primary_status": brave_status,
                    "primary_message": brave_message,
                    "fallback_provider": "duckduckgo",
                    "fallback_status": "error",
                    "fallback_message": ddg_error,
                    "results": [],
                    "snippet_preview": "",
                }

        return {
            "provider": agent.web_search_provider.provider_name,
            "status": brave_status,
            "query": query,
            "message": brave_message,
            "primary_provider": agent.web_search_provider.provider_name,
            "primary_status": brave_status,
            "primary_message": brave_message,
            "fallback_provider": None,
            "results": [],
            "snippet_preview": "",
        }

    def search_web_with_backoff(
        self,
        query: str,
        *,
        count: int = 5,
        testing_mode: bool = False,
        max_retries: int = 3,
    ) -> dict[str, Any]:
        """Exponential-backoff (1s/2s/4s) retry wrapper around ``search_web``."""
        delays = [1.0, 2.0, 4.0]
        for attempt in range(max_retries):
            try:
                result = self.search_web(query, count=count, testing_mode=testing_mode)
                if result.get("status") == "error" and attempt < max_retries - 1:
                    time.sleep(delays[min(attempt, len(delays) - 1)])
                    continue
                return result
            except Exception as exc:
                logger.warning("Web search attempt %s/%s failed for '%s': %s", attempt + 1, max_retries, query, exc)
                if attempt < max_retries - 1:
                    time.sleep(delays[min(attempt, len(delays) - 1)])
                else:
                    return {"provider": "unknown", "status": "error", "results": [], "snippet_preview": ""}
        return {"provider": "unknown", "status": "error", "results": [], "snippet_preview": ""}

    @staticmethod
    def normalize_triage_name(s: Any) -> str:
        """Casefold + whitespace-collapse a name for triage set membership.

        Re-exported here for callers that want the normalizer without the agent;
        ``LandIntelAgent._normalize_triage_name`` remains the canonical call site
        used by the (still-inline) triage path.
        """
        import re

        text = "" if s is None else str(s)
        return re.sub(r"\s+", " ", text.strip()).casefold()

    # ------------------------------------------------------------------
    # Higher-level evidence paths (still delegate to the agent; migrate later)
    # ------------------------------------------------------------------

    def fetch_candidate_evidence(
        self,
        listing: dict[str, Any],
        *,
        regional_profile: dict[str, Any] | None = None,
        testing_mode: bool = False,
    ) -> str:
        """Fetch a single candidate's web evidence summary string."""
        return self._agent._fetch_candidate_web_evidence(
            listing,
            regional_profile=regional_profile or {},
            testing_mode=testing_mode,
        )

    def fetch_all_evidence(
        self,
        listings: list[dict[str, Any]],
        *,
        regional_profile: dict[str, Any] | None = None,
        testing_mode: bool = False,
    ) -> dict[str, str]:
        """Concurrent batch fetch for every listing → name → evidence string."""
        return self._agent._fetch_all_candidates_web_evidence(
            listings,
            regional_profile=regional_profile or {},
            testing_mode=testing_mode,
        )
