"""CatalystScoutAgent — Step 1 of the LandIntel 5-step Discovery DAG.

Macro-Scouting → Predictive Anchors (the doc's "Urban Planner Agent").

Scans government masterplans / investment & planning portals (MY: AGENCYE/EPU,
TH: BOI/NESDB, ID: AGENCYJ/AgencyI, SG: AGENCYC/EDB, VN: MPI, PH: BOI/NEDA) and
financial news (The Edge, Bloomberg, Reuters, Nikkei) via Brave/Tavily, then a
CHEAP model extracts predictive infrastructure anchors (HSR station, highway
interchange, port/airport expansion, hyperscale data centre, PEERV/power
substation, industrial park, SEZ, logistics/transit hub). Each anchor is
geocoded to lat/lon + H3(res 9) and de-duplicated by name+H3.

Output (on the orchestrator state): ``predictive_anchors`` — a list of
``CatalystAnchor``-shaped dicts. These are the *predictive* anchors: the value
of land here is what *will* be built in ~3 years.

Graceful degradation: with no search/LLM keys the stage returns an empty,
``ok``-status result (it does not raise).
"""
from __future__ import annotations

import hashlib
import json
import re
from datetime import UTC, datetime
from typing import Any

import httpx

try:  # h3 is a hard dep of the platform, but stay import-safe for dry runs
    import h3
except Exception:  # pragma: no cover - defensive
    h3 = None  # type: ignore[assignment]

from src.agentic_layer.agents._land_stage_base import CallBudgetExceeded, LandStageAgent
from src.agentic_layer.schemas.catalyst import CATALYST_TYPES
from src.agentic_layer.schemas.knowledge_graph import coerce_country_iso2
from src.config.logger import get_logger

logger = get_logger("CatalystScoutAgent")

# ── Tier-1 extraction prompt ────────────────────────────────────────────────

CATALYST_EXTRACTION_SYSTEM = """\
You are a real estate intelligence analyst. Extract infrastructure project anchors
from the provided text. For each anchor, output a JSON object with:
- project_name: official project name
- catalyst_type: one of {catalyst_types}
- latitude, longitude: coordinates if mentioned (else null)
- budget_usd: in USD if mentioned (else null)
- announcement_date: ISO 8601 if mentioned (else null)
- expected_completion_date: ISO 8601 if mentioned (else null)
- description: 1-2 sentence summary of the project AND its expected land-value impact
- confidence: 0.0-1.0 based on source credibility

CONFIDENCE CALIBRATION:
- Government planning portal (.gov / official authority): 0.85-0.95
- Major financial news (Bloomberg, Reuters, Nikkei): 0.65-0.80
- Local newspaper / trade publication: 0.45-0.65
- Social media / unverified: 0.20-0.35

PRIORITY RULES:
1. Transport infrastructure (highways, rail, ports, airports) has the widest
   land-value impact radius — extract these first
2. Data centres, SEZs, and industrial parks are high-signal for industrial and
   commercial land
3. Projects with explicit budgets and completion dates rank higher than
   vague announcements
4. A project within 5 km of existing urban development is higher-confidence
   than a remote greenfield announcement
5. If multiple sources reference the same project, use the most authoritative
   one and boost confidence by 0.05

Return ONLY a JSON array. No markdown, no explanation.
"""


class CatalystScoutAgent(LandStageAgent):
    """Predictive infrastructure-anchor discovery agent (Stage 1).

    Token isolation: its own rate-limiter + budget envelope
    (``REOS_CATALYST_DAILY_BUDGET_USD``). The cheap extraction model is chosen
    by the platform's LandIntel LLM provider switch (Claude by default,
    DeepSeek when ``REOS_LANDINTEL_LLM_PROVIDER=deepseek``).
    """

    _agent_name = "catalyst_scout"

    # ── Per-country gov portal + news source configuration ──────────────────
    # Default set; merged with per-country `government_portals` from a country
    # pack when one is present (config/country_packs/<ISO2>.yaml).
    _GOV_PORTALS: dict[str, list[dict[str, str]]] = {
        "MY": [
            {"name": "AGENCYE", "url": "https://www.agencye.gov.my", "type": "investment"},
            {"name": "EPU", "url": "https://www.epu.gov.my", "type": "planning"},
        ],
        "TH": [
            {"name": "BOI", "url": "https://www.boi.go.th", "type": "investment"},
            {"name": "NESDB", "url": "https://www.nesdc.go.th", "type": "planning"},
        ],
        "ID": [
            {"name": "AGENCYJ", "url": "https://www.agencyj.go.id", "type": "investment"},
            {"name": "AgencyI", "url": "https://www.agencyi.go.id", "type": "planning"},
        ],
        "VN": [
            {"name": "MPI", "url": "https://www.mpi.gov.vn", "type": "planning"},
        ],
        "SG": [
            {"name": "AGENCYC", "url": "https://www.agencyc.gov.sg", "type": "planning"},
            {"name": "EDB", "url": "https://www.edb.gov.sg", "type": "investment"},
        ],
        "PH": [
            {"name": "BOI", "url": "https://www.boi.gov.ph", "type": "investment"},
            {"name": "NEDA", "url": "https://www.neda.gov.ph", "type": "planning"},
        ],
    }

    def __init__(self) -> None:
        super().__init__(
            rpm=120,
            daily_budget_usd=float(self._env("REOS_CATALYST_DAILY_BUDGET_USD", "5.0") or "5.0"),
        )
        self._http_client: httpx.AsyncClient | None = None
        self._brave_api_key = self._env("BRAVE_SEARCH_API_KEY") or self._env("REOS_BRAVE_API_KEY")
        self._tavily_api_key = self._env("REOS_TAVILY_API_KEY") or self._env("TAVILY_API_KEY")
        # DDG/DeepSeek web search router — always available, zero API keys.
        # Wired so the "Auto" web search cockpit toggle actually controls discovery.
        self._web_router = None  # lazy init

    async def _get_client(self) -> httpx.AsyncClient:
        if self._http_client is None:
            self._http_client = httpx.AsyncClient(
                timeout=httpx.Timeout(30.0),
                headers={"User-Agent": "REOS-LandIntel/3.0 CatalystScout"},
            )
        return self._http_client

    # ── Public API ──────────────────────────────────────────────────────────

    async def execute(self, state: dict[str, Any]) -> dict[str, Any]:
        """Discover predictive infrastructure anchors for the workflow's country."""
        country_iso2 = coerce_country_iso2(
            state.get("country_iso2") or state.get("country"), default="MY"
        )
        region_label = str(state.get("region_label", "") or state.get("scenario_city", ""))
        user_prompt = str(state.get("user_prompt", ""))

        anchors: list[dict[str, Any]] = []
        tool_calls = 0
        errors: list[str] = []

        # Extraction needs the cheap LLM; with none available, scraping portals +
        # news is wasted IO (nothing can parse it). Build the client first so a
        # keyless dry-run is genuinely network-free.
        llm = self._build_llm()

        try:
            if llm is None:
                logger.info(
                    "CatalystScout: no extraction LLM (no key) — skipping source IO (offline-safe)."
                )
            else:
                news_results = await self._search_infrastructure_news(
                    country_iso2, region_label or user_prompt
                )
                tool_calls += 1

                gov_results = await self._scrape_gov_portals(country_iso2)
                tool_calls += len(self._gov_portals_for(country_iso2))

                combined_text = self._combine_search_results(news_results + gov_results)
                if combined_text:
                    anchors = await self._extract_anchors_from_text(
                        combined_text, country_iso2, llm=llm
                    )
                    tool_calls += 1

            anchors = self._finalize_anchors(anchors, country_iso2)
            anchors = self._deduplicate_anchors(anchors)
        except Exception as exc:  # noqa: BLE001 — a stage must never abort the DAG
            logger.error("CatalystScoutAgent failed: %s", exc)
            errors.append(str(exc))

        status = "ok" if not errors else "degraded"
        summary = (
            f"Discovered {len(anchors)} catalyst anchors in {country_iso2}."
            if anchors
            else f"No catalyst anchors found in {country_iso2} "
            "(no search/LLM keys or no matches)."
        )
        return {
            "predictive_anchors": anchors,
            "agent_reports": self._report(
                status=status,
                summary=summary,
                findings=[a.get("project_name", "?") for a in anchors[:5]],
                tool_calls=tool_calls,
                data={"anchors_found": len(anchors), "country": country_iso2, "errors": errors},
            ),
        }

    # ── country-pack-aware portal resolution ─────────────────────────────────

    def _gov_portals_for(self, country_iso2: str) -> list[dict[str, str]]:
        """Built-in portals merged with any `government_portals` declared in the
        country pack (config/country_packs/<ISO2>.yaml). Country packs are the
        single source of per-country truth; this stays best-effort.

        The pack's portals are read from its raw YAML (``CountryPack.raw``) since
        the typed accessor doesn't model them — this is the data-driven path the
        spec asks for, so a new country only needs a `government_portals:` block
        in its pack to be scraped (no code change)."""
        portals = list(self._GOV_PORTALS.get(country_iso2, []))
        for item in self._pack_portals(country_iso2):
            if isinstance(item, str):
                portals.append({"name": item, "url": item, "type": "planning"})
            elif isinstance(item, dict) and item.get("url"):
                portals.append(
                    {
                        "name": str(item.get("name", item["url"])),
                        "url": str(item["url"]),
                        "type": str(item.get("type", "planning")),
                    }
                )
        # de-dup by url
        seen: set[str] = set()
        out: list[dict[str, str]] = []
        for p in portals:
            u = p.get("url", "")
            if u and u not in seen:
                seen.add(u)
                out.append(p)
        return out

    @staticmethod
    def _pack_portals(country_iso2: str) -> list[Any]:
        """Read the `government_portals` (or `portals`) list from the country
        pack's raw YAML. Returns [] when the pack is absent/unapproved — the
        generic web-search fallback then covers the country."""
        try:
            from src.agentic_layer.services.country_pack import load_country_pack

            pack = load_country_pack(country_iso2)
            raw = getattr(pack, "raw", None)
            if isinstance(raw, dict):
                extra = raw.get("government_portals") or raw.get("portals") or []
                return list(extra) if isinstance(extra, list) else []
        except Exception:  # noqa: BLE001 — country pack optional / unapproved
            pass
        return []

    def _has_country_portals(self, country_iso2: str) -> bool:
        """True when *some* portal (built-in or pack-declared) exists for the
        country — i.e. the generic safety-net query is not needed."""
        return bool(self._GOV_PORTALS.get(country_iso2)) or bool(self._pack_portals(country_iso2))

    # ── Brave / Tavily search ────────────────────────────────────────────────

    async def _search_infrastructure_news(
        self, country_iso2: str, query_hint: str
    ) -> list[dict[str, Any]]:
        """Search infrastructure news via ALL available sources.

        DDG always runs first (free, zero API keys). Brave/Tavily supplement
        when keys are configured. Results are merged and deduplicated."""
        results: list[dict[str, Any]] = []

        # Tier 1: DDG always runs — zero-cost, always available.
        ddg_results = await self._search_infrastructure_ddg(country_iso2, query_hint)
        results.extend(ddg_results)
        seen = {r.get("url", "") for r in results if r.get("url")}

        # Tier 2: Brave/Tavily as paid enrichment when keys are present.
        if self._brave_api_key or self._tavily_api_key:
            queries = [
                f"infrastructure project tender {country_iso2} 2026 2027",
                f"new highway railway port expansion announced {country_iso2}",
                f"data center industrial park SEZ {country_iso2} investment",
            ]
            if query_hint:
                queries.insert(0, f"{query_hint} infrastructure development {country_iso2}")
            if not self._has_country_portals(country_iso2):
                queries.insert(
                    0,
                    f"{country_iso2} government masterplan OR national development plan OR "
                    f"investment authority infrastructure project announced",
                )

            client = await self._get_client()
            for query in queries[:2]:
                if self._budget_exhausted():
                    break
                await self._rate_limiter.acquire()
                try:
                    if self._brave_api_key:
                        resp = await self.call_with_budget(
                            lambda q=query: client.get(
                                "https://api.search.brave.com/res/v1/web/search",
                                headers={
                                    "X-Subscription-Token": self._brave_api_key,
                                    "Accept": "application/json",
                                },
                                params={"q": q, "count": 10, "search_lang": "en"},
                            ),
                            provider="brave",
                        )
                        if resp.status_code == 200:
                            for r in resp.json().get("web", {}).get("results", []):
                                url = r.get("url", "")
                                if url and url not in seen:
                                    seen.add(url)
                                    results.append({
                                        "title": r.get("title", ""),
                                        "url": url,
                                        "description": r.get("description", ""),
                                        "source": "brave",
                                    })
                        self._charge(0.001)
                    elif self._tavily_api_key:
                        resp = await self.call_with_budget(
                            lambda q=query: client.post(
                                "https://api.tavily.com/search",
                                json={
                                    "api_key": self._tavily_api_key,
                                    "query": q,
                                    "search_depth": "basic",
                                    "max_results": 10,
                                },
                            ),
                            provider="tavily",
                        )
                        if resp.status_code == 200:
                            for r in resp.json().get("results", []):
                                url = r.get("url", "")
                                if url and url not in seen:
                                    seen.add(url)
                                    results.append({
                                        "title": r.get("title", ""),
                                        "url": url,
                                        "description": r.get("content", ""),
                                        "source": "tavily",
                                    })
                except CallBudgetExceeded:
                    pass

        logger.info("CatalystScout: %d web results.", len(results))
        return results

    # ── DDG / WebSearchRouter fallback (zero-cost, always available) ─────────

    async def _search_infrastructure_ddg(
        self, country_iso2: str, query_hint: str
    ) -> list[dict[str, Any]]:
        """Infrastructure news search: Tavily primary → DDG fallback.

        Uses Tavily for high-quality results when key available (free tier),
        falls back to DDG for zero-cost coverage."""
        results: list[dict[str, Any]] = []
        try:
            from src.agentic_layer.services.web_search_router import WebSearchRouter
        except Exception:
            logger.info("CatalystScout: WebSearchRouter unavailable.")
            return results

        if self._web_router is None:
            self._web_router = WebSearchRouter()
        router = self._web_router

        queries = [
            f"infrastructure project tender {country_iso2} 2026 2027",
            f"new highway railway port expansion announced {country_iso2}",
            f"data center industrial park SEZ {country_iso2} investment",
        ]
        if query_hint:
            queries.insert(0, f"{query_hint} infrastructure development {country_iso2}")

        for query in queries[:2]:  # cost control: max 2 searches
            if self._budget_exhausted():
                break
            await self._rate_limiter.acquire()
            try:
                # Router handles priority cascade automatically
                page = await self.call_with_budget(
                    lambda q=query: router.search(q, max_results=10),
                    provider="ddgs",
                )
                for r in (page or []):
                    results.append({
                        "title": r.get("title", ""),
                        "url": r.get("url", ""),
                        "description": r.get("snippet", ""),
                        "source": r.get("source", "ddg"),
                    })
            except Exception as exc:
                logger.warning("CatalystScout DDG search error for '%s': %s", query[:50], exc)

        logger.info("CatalystScout: %d web results via DDG (zero-cost).", len(results))
        return results

    # ── Government portal scrapers ───────────────────────────────────────────

    async def _scrape_gov_portals(self, country_iso2: str) -> list[dict[str, Any]]:
        results: list[dict[str, Any]] = []
        portals = self._gov_portals_for(country_iso2)
        if not portals:
            return results

        # P3.2 — try enhanced country scraper first (BeautifulSoup + CSS selectors)
        try:
            import os

            if os.getenv("REOS_COUNTRY_SCRAPER_ENABLED", "1") in ("1", "true", "yes"):
                from src.agentic_layer.services.country_scraper import scrape_portal

                for portal in portals:
                    if self._budget_exhausted():
                        break
                    enriched = await scrape_portal(portal)
                    if enriched:
                        results.append(enriched)
                if results:
                    return results  # enhanced scraper produced results — use them
        except Exception:
            pass  # fallback to basic scraping below

        client = await self._get_client()
        for portal in portals:
            if self._budget_exhausted():
                break
            await self._rate_limiter.acquire()
            try:
                resp = await self.call_with_budget(
                    lambda p=portal: client.get(p["url"], follow_redirects=True),
                    provider="google",  # generic web-fetch tracked under the web tier
                    record_health=False,  # portal reachability isn't a discovery-provider signal
                )
                if resp.status_code == 200:
                    text = self._strip_html(resp.text)
                    if len(text) > 100:
                        results.append(
                            {
                                "title": f"{portal['name']} — {portal['type']}",
                                "url": portal["url"],
                                "description": text[:2000],
                                "source": f"gov_{portal['name'].lower()}",
                            }
                        )
            except CallBudgetExceeded as exc:
                logger.warning("Gov portal %s unreachable: %s", portal["name"], exc)
        logger.info("CatalystScout: %d gov portal results for %s.", len(results), country_iso2)
        return results

    # ── LLM extraction (cheap model via the platform's LandIntel router) ─────

    async def _extract_anchors_from_text(
        self, text: str, country_iso2: str, *, llm: Any | None = None
    ) -> list[dict[str, Any]]:
        """Extract structured anchors via the LandIntel triage (cheap) LLM.

        Uses the platform's ``LandIntelLLMClientFactory`` so the model id and
        the Claude/DeepSeek provider switch are consistent with the rest of the
        engine (one place to change models). Returns ``[]`` if no LLM client can
        be built (no key) — graceful degradation."""
        llm = llm if llm is not None else self._build_llm()
        if llm is None:
            logger.info("CatalystScout: no extraction LLM available — skipping extraction.")
            return []

        # P0.3 — RLAIF wiki injection: prepend learned principles from prior runs
        wiki_prefix = ""
        try:
            from src.runtime.swarm.wiki_injection import WikiPrincipleInjector

            wiki_prefix = WikiPrincipleInjector().inject_into_prompt(
                agent="catalyst_scout", country="", asset_class=""
            )
        except Exception:
            pass
        system = self._with_role(
            wiki_prefix
            + CATALYST_EXTRACTION_SYSTEM.format(catalyst_types=", ".join(sorted(CATALYST_TYPES)))
        )
        await self._rate_limiter.acquire()
        try:
            content = await self.call_with_budget(
                lambda: self._llm_complete(llm, system, text[:12000]),
                provider="llm",
            )
        except CallBudgetExceeded as exc:
            logger.warning("CatalystScout LLM extraction error: %s", exc)
            return []
        self._charge(0.02)
        return self._parse_llm_json(content)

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
        except Exception as exc:  # noqa: BLE001 — no key / endpoint
            logger.info("CatalystScout: LLM factory unavailable (%s).", exc)
            return None

    @staticmethod
    async def _llm_complete(llm: Any, system: str, user: str) -> str:
        """Invoke a LangChain-style chat model off the event loop.

        The platform's chat models are synchronous ``invoke`` clients; running
        them in a thread keeps this async stage non-blocking."""
        import asyncio

        from langchain_core.messages import HumanMessage, SystemMessage

        def _call() -> str:
            resp = llm.invoke([SystemMessage(content=system), HumanMessage(content=user)])
            return getattr(resp, "content", str(resp))

        return await asyncio.to_thread(_call)

    # ── enrich + dedup ────────────────────────────────────────────────────────

    @staticmethod
    def _finalize_anchors(anchors: list[dict[str, Any]], country_iso2: str) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for anchor in anchors:
            if not isinstance(anchor, dict):
                continue
            anchor["country_iso2"] = country_iso2
            lat, lon = anchor.get("latitude"), anchor.get("longitude")
            if lat is not None and lon is not None and h3 is not None:
                try:
                    anchor["h3_index"] = h3.latlng_to_cell(float(lat), float(lon), 9)
                except Exception:
                    try:  # older h3 API name
                        anchor["h3_index"] = h3.geo_to_h3(float(lat), float(lon), 9)
                    except Exception:
                        anchor.setdefault("h3_index", "")
            else:
                anchor.setdefault("h3_index", "")
            ctype = str(anchor.get("catalyst_type", "other")).strip().lower()
            anchor["catalyst_type"] = ctype if ctype in CATALYST_TYPES else "other"
            anchor.setdefault("confidence", 0.5)
            anchor.setdefault("source_urls", [])
            anchor.setdefault("extracted_at", datetime.now(UTC).isoformat())
            anchor.setdefault(
                "anchor_id",
                hashlib.md5(
                    f"{anchor.get('project_name', '')}::{anchor.get('h3_index', '')}".encode()
                ).hexdigest()[:16],
            )
            out.append(anchor)
        return out

    def _deduplicate_anchors(self, anchors: list[dict[str, Any]]) -> list[dict[str, Any]]:
        seen: set[str] = set()
        unique: list[dict[str, Any]] = []
        for anchor in anchors:
            name = (anchor.get("project_name") or "").strip().lower()
            h3_idx = anchor.get("h3_index", "")
            key = hashlib.md5(f"{name}::{h3_idx}".encode()).hexdigest()[:12]
            if key not in seen:
                seen.add(key)
                unique.append(anchor)
        if len(anchors) != len(unique):
            logger.info("CatalystScout: deduplicated %d → %d anchors.", len(anchors), len(unique))
        return unique

    # ── Helpers ────────────────────────────────────────────────────────────────

    @staticmethod
    def _strip_html(html: str) -> str:
        clean = re.sub(r"<[^>]+>", " ", html or "")
        return re.sub(r"\s+", " ", clean).strip()

    @staticmethod
    def _combine_search_results(results: list[dict[str, Any]]) -> str:
        parts = [
            f"TITLE: {r.get('title', '')}\nDESC: {r.get('description', '')}\nURL: {r.get('url', '')}"
            for r in results[:30]
        ]
        return "\n---\n".join(parts)

    @staticmethod
    def _parse_llm_json(raw: str) -> list[dict[str, Any]]:
        text = (raw or "").strip()
        if text.startswith("```"):
            text = re.sub(r"^```(?:json)?\s*", "", text)
            text = re.sub(r"\s*```$", "", text)
        try:
            parsed = json.loads(text)
            if isinstance(parsed, list):
                return [p for p in parsed if isinstance(p, dict)]
            if isinstance(parsed, dict):
                return [parsed]
        except json.JSONDecodeError:
            match = re.search(r"\[.*\]", text, re.DOTALL)
            if match:
                try:
                    parsed = json.loads(match.group())
                    if isinstance(parsed, list):
                        return [p for p in parsed if isinstance(p, dict)]
                except json.JSONDecodeError:
                    pass
        return []
