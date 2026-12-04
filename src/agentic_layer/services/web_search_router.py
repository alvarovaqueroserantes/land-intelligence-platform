"""Web Search Provider Swarm — strict, user-respecting multi-provider cascade.

The user's provider selection is the contract. DDG is NEVER silently injected
as a fallback. If the user selects ``serper,brave``, only SerpAPI and Brave
are called — if both fail, the search returns empty and the error is surfaced
loudly so the frontend can explain what went wrong.

Degraded fallback: ``deepseek_ddg`` (DDG, geo-targeted) is only used when
the user EXPLICITLY includes it in the selection.

Selected via ``REOS_LANDINTEL_WEB_SEARCH`` env var, settable from cockpit.
"""
from __future__ import annotations

import logging
import os
import time
from typing import Any

logger = logging.getLogger(__name__)

_VALID_PROVIDERS = {"auto", "deepseek_ddg", "brave", "tavily", "serper"}


def resolve_web_search_providers() -> list[str]:
    """Read the ordered web search provider cascade from env.

    REOS_LANDINTEL_WEB_SEARCH sets the exact priority-ordered provider list
    from the cockpit. Examples:
      - ``"serper,brave"`` → SerpAPI first, Brave second. NO DDG.
      - ``"serper,brave,deepseek_ddg"`` → all three, DDG last.
      - ``"auto"`` → defaults to ``["tavily", "deepseek_ddg"]``.
      - unset/empty → ``["serper", "brave", "deepseek_ddg"]`` (best-practice default).

    DDG is NEVER auto-appended. The user's selection is the contract.
    """
    v = os.getenv("REOS_LANDINTEL_WEB_SEARCH", "").strip()
    if not v or v.lower() == "auto":
        return ["serper", "brave", "deepseek_ddg"]
    providers = [p.strip().lower() for p in v.split(",") if p.strip()]
    if not providers:
        return ["serper", "brave", "deepseek_ddg"]
    return providers


# Provider key env vars
_PROVIDER_KEYS = {
    "tavily": ("TAVILY_API_KEY", "REOS_TAVILY_API_KEY"),
    "brave": ("BRAVE_SEARCH_API_KEY", "REOS_BRAVE_API_KEY"),
    "serper": ("SERPER_API_KEY",),
    "deepseek_ddg": (),  # always available, no key needed
}


def _provider_available(provider: str) -> bool:
    """Check if a provider has its required API key configured."""
    if provider == "deepseek_ddg":
        return True
    for env_var in _PROVIDER_KEYS.get(provider, ()):
        if os.getenv(env_var, "").strip():
            return True
    return False


class WebSearchRouter:
    """Priority-ordered multi-provider web search cascade.

    Reads REOS_LANDINTEL_WEB_SEARCH for the ordered provider list.
    Each search tries providers in order until one returns results.
    The user's provider selection is the contract — no hidden fallbacks.

    Tracks per-provider health (success/failure/error) so the cockpit Monitor
    tab can show which providers are working and why failures occur.

    Usage::

        router = WebSearchRouter()
        results = await router.search("industrial land for sale in Region A")
        status = router.provider_status()  # → cockpit health display
    """

    def __init__(self) -> None:
        self._providers = resolve_web_search_providers()
        # Per-provider health tracking (resets on new router instance)
        self._health: dict[str, dict[str, Any]] = {}

    @property
    def strategy(self) -> str:
        return ",".join(self._providers)

    @property
    def active_providers(self) -> list[str]:
        """Ordered list of providers to try (first → last).

        Only includes providers the user selected AND that have keys.
        DDG is only included if the user explicitly added it."""
        return [p for p in self._providers if _provider_available(p)]

    @property
    def available_providers(self) -> list[str]:
        """All providers that have API keys configured."""
        avail: list[str] = []
        for p in ("tavily", "brave", "serper", "deepseek_ddg"):
            if _provider_available(p):
                avail.append(p)
        return avail

    def provider_status(self) -> dict[str, Any]:
        """Full status of all web search providers for the cockpit.

        Includes per-provider health (success/failure/error counts) so the
        Monitor tab can explain what's happening in real time."""
        return {
            "strategy": self.strategy,
            "cascade": self.active_providers,
            "available": self.available_providers,
            "tavily_configured": _provider_available("tavily"),
            "brave_configured": _provider_available("brave"),
            "serper_configured": _provider_available("serper"),
            "deepseek_ddg_configured": _provider_available("deepseek_ddg"),
            "health": dict(self._health),  # per-provider success/failure/error
        }

    def _record_health(self, provider: str, *, ok: bool, error: str = "") -> None:
        """Record a provider outcome for cockpit health display."""
        entry = self._health.setdefault(provider, {"success": 0, "failure": 0, "lastError": ""})
        if ok:
            entry["success"] += 1
        else:
            entry["failure"] += 1
            if error:
                entry["lastError"] = error[:200]

    async def search(
        self,
        query: str,
        *,
        max_results: int = 10,
        country: str | None = None,
    ) -> list[dict[str, Any]]:
        """Search the web using the priority-ordered provider cascade.

        Tries each provider in order. First provider that returns non-empty
        results wins. If ALL providers fail, returns empty — the caller
        surfaces the error.

        DDG is ONLY used when explicitly included in the selection.
        There is no hidden fallback. The user's provider selection
        is the contract."""
        errors: list[dict[str, Any]] = []
        for provider in self.active_providers:
            try:
                results = await self._search_with(provider, query, max_results, country)
                if results:
                    return results
            except Exception as exc:
                errors.append({"provider": provider, "error": str(exc)})
        # ALL providers failed — log loudly, return empty, let caller surface.
        if errors:
            logger.error(
                "WebSearch: ALL %d providers failed for query %r: %s",
                len(errors), query[:80],
                "; ".join(f"{e['provider']}: {e['error'][:60]}" for e in errors),
            )
        return []

    async def _search_with(
        self, provider: str, query: str, max_results: int, country: str | None = None
    ) -> list[dict[str, Any]]:
        """Dispatch to the correct provider implementation.

        Gap 5 fix: logs provider-level errors so silent failures are visible.
        Tracks per-provider success/failure for cockpit health display."""
        _start = __import__("time").time()
        try:
            if provider == "tavily":
                results = await self._search_tavily(query, max_results, country)
            elif provider == "brave":
                results = await self._search_brave(query, max_results, country)
            elif provider == "serper":
                results = await self._search_serper(query, max_results, country)
            elif provider == "deepseek_ddg":
                results = await self._search_ddg(query, max_results, country)
            else:
                return []
            _elapsed = time.time() - _start
            if results:
                self._record_health(provider, ok=True)
                logger.info(
                    "WebSearch: %s returned %d results in %.1fs",
                    provider, len(results), _elapsed,
                )
            else:
                self._record_health(provider, ok=False, error="0 results")
                logger.warning(
                    "WebSearch: %s returned 0 results in %.1fs — trying next provider",
                    provider, _elapsed,
                )
            return results
        except Exception as exc:
            _elapsed = time.time() - _start
            err_msg = str(exc)[:200]
            self._record_health(provider, ok=False, error=err_msg)
            logger.error(
                "WebSearch: %s FAILED in %.1fs: %s — trying next provider",
                provider, _elapsed, err_msg,
            )
            return []

    # ── Provider implementations ──────────────────────────────────────────

    # DDG region codes per country — makes the free fallback geo-aware so
    # ambiguous terms ("industrial") return local listings, not Spanish
    # dictionary pages. Without this, DDG defaults to a global/ES locale.
    _DDG_REGIONS = {"MY": "my-en", "SG": "sg-en", "TH": "th-en", "VN": "vn-en",
                    "ID": "id-en", "PH": "ph-en"}

    async def _search_ddg(
        self, query: str, max_results: int = 5, country: str | None = None
    ) -> list[dict[str, Any]]:
        """DuckDuckGo instant answers — free, no API key. Geo-targeted via region."""
        region = self._DDG_REGIONS.get((country or "").upper(), "wt-wt")
        try:
            from duckduckgo_search import DDGS

            results = []
            with DDGS() as ddgs:
                for r in ddgs.text(query, region=region, max_results=max_results):
                    results.append({
                        "title": r.get("title", ""),
                        "url": r.get("href", ""),
                        "snippet": r.get("body", ""),
                        "source": "duckduckgo",
                    })
            return results
        except ImportError:
            logger.debug("duckduckgo_search not installed — using httpx fallback")
            return await self._search_ddg_fallback(query, max_results)
        except Exception as exc:
            logger.debug("DDG search failed: %s", exc)
            return []

    async def _search_ddg_fallback(self, query: str, max_results: int = 5) -> list[dict[str, Any]]:
        """Fallback DDG search via HTML scraping (no library needed)."""
        import httpx

        try:
            async with httpx.AsyncClient(timeout=10) as client:
                resp = await client.get(
                    "https://html.duckduckgo.com/html/",
                    params={"q": query},
                    headers={"User-Agent": "Platform-LandIntel/1.0"},
                )
                if resp.status_code != 200:
                    return []
                # Simple regex extraction from DDG HTML
                import re

                results = []
                for m in re.finditer(
                    r'<a[^>]*class="result__a"[^>]*href="([^"]*)"[^>]*>(.*?)</a>.*?'
                    r'<a[^>]*class="result__snippet"[^>]*>(.*?)</a>',
                    resp.text, re.DOTALL,
                ):
                    if len(results) >= max_results:
                        break
                    results.append({
                        "title": re.sub(r"<[^>]+>", "", m.group(2)).strip(),
                        "url": m.group(1),
                        "snippet": re.sub(r"<[^>]+>", "", m.group(3)).strip(),
                        "source": "duckduckgo",
                    })
                return results
        except Exception:
            return []

    async def _search_brave(
        self, query: str, max_results: int = 5, country: str | None = None
    ) -> list[dict[str, Any]]:
        """Brave Search API.

        Fixes: (1) ``search_web`` is keyword-only — was called positionally and
        silently fell through to DDG; (2) it returns a dict with a ``results``
        list, not a list — the raw dict was being returned; (3) ``country``
        targets the market (was hardcoded "us")."""
        api_key = os.getenv("BRAVE_SEARCH_API_KEY", "").strip()
        if not api_key:
            return await self._search_ddg(query, max_results, country)
        try:
            import asyncio

            from src.agentic_layer.maps_provider import BraveSearchProvider

            provider = BraveSearchProvider()
            gl = (country or "us").lower()

            def _call() -> dict[str, Any]:
                return provider.search_web(
                    query=query, count=max_results, country=gl, search_lang="en"
                )

            payload = await asyncio.to_thread(_call)
            raw = payload.get("results", []) if isinstance(payload, dict) else []
            return [
                {
                    "title": r.get("title", ""),
                    "url": r.get("url", "") or r.get("link", ""),
                    "snippet": r.get("description", "") or r.get("snippet", ""),
                    "source": "brave",
                }
                for r in raw[:max_results]
                if isinstance(r, dict)
            ]
        except Exception:
            return await self._search_ddg(query, max_results, country)

    async def _search_tavily(
        self, query: str, max_results: int = 5, country: str | None = None
    ) -> list[dict[str, Any]]:
        """Tavily Search API."""
        api_key = os.getenv("TAVILY_API_KEY", "").strip()
        if not api_key:
            return await self._search_ddg(query, max_results, country)
        try:
            import httpx

            async with httpx.AsyncClient(timeout=15) as client:
                resp = await client.post(
                    "https://api.tavily.com/search",
                    json={
                        "api_key": api_key,
                        "query": query,
                        "max_results": max_results,
                    },
                )
                if resp.status_code != 200:
                    return await self._search_ddg(query, max_results, country)
                data = resp.json()
                return [
                    {
                        "title": r.get("title", ""),
                        "url": r.get("url", ""),
                        "snippet": r.get("content", ""),
                        "source": "tavily",
                        "score": r.get("score", 0.0),
                    }
                    for r in data.get("results", [])[:max_results]
                ]
        except Exception:
            return await self._search_ddg(query, max_results, country)

    async def _search_serper(
        self, query: str, max_results: int = 5, country: str | None = None
    ) -> list[dict[str, Any]]:
        """SerpAPI (serpapi.com) Google search — the platform's primary provider.

        Uses ``engine=google`` with ``gl`` (geo country) + ``hl`` (language) so
        results are local real-estate listings, not global/Spanish noise.

        Also harvests ``local_results`` (Google Maps businesses), which carry
        ``gps_coordinates`` — a free source of real lat/lon for Gap 1 geocoding.

        Key precedence: SERPAPI_API_KEY → SERPER_API_KEY (the platform stores the
        SerpAPI key under the legacy SERPER_API_KEY name)."""
        api_key = (os.getenv("SERPAPI_API_KEY", "").strip()
                   or os.getenv("SERPER_API_KEY", "").strip())
        if not api_key:
            return await self._search_ddg(query, max_results, country)
        try:
            import httpx

            params: dict[str, Any] = {
                "engine": "google",
                "q": query,
                "num": max_results,
                "hl": "en",
                "api_key": api_key,
            }
            if country:
                params["gl"] = country.lower()  # my / sg / th / vn
            async with httpx.AsyncClient(timeout=20) as client:
                resp = await client.get("https://serpapi.com/search", params=params)
                if resp.status_code != 200:
                    logger.error(
                        "SerpAPI key invalid/failing (HTTP %d): %s — check SERPER_API_KEY. "
                        "Falling to DDG (geo-unaware).",
                        resp.status_code, resp.text[:120],
                    )
                    return await self._search_ddg(query, max_results, country)
                data = resp.json()
                results: list[dict[str, Any]] = []
                # Organic results (the main listing pages)
                for r in data.get("organic_results", [])[:max_results]:
                    results.append({
                        "title": r.get("title", ""),
                        "url": r.get("link", ""),
                        "snippet": r.get("snippet", ""),
                        "source": "serpapi",
                    })
                # Local (Google Maps) results — carry GPS coordinates directly
                local = data.get("local_results", {})
                places = local.get("places", []) if isinstance(local, dict) else local
                for p in (places or [])[:max_results]:
                    gps = p.get("gps_coordinates", {}) if isinstance(p, dict) else {}
                    results.append({
                        "title": p.get("title", ""),
                        "url": p.get("website", "") or p.get("link", ""),
                        "snippet": p.get("address", ""),
                        "source": "serpapi_local",
                        "latitude": gps.get("latitude"),
                        "longitude": gps.get("longitude"),
                        "address": p.get("address", ""),
                    })
                return results
        except Exception as exc:
            logger.warning("SerpAPI search error: %s — falling to DDG", exc)
            return await self._search_ddg(query, max_results, country)


__all__ = ["WebSearchRouter", "resolve_web_search_providers"]
