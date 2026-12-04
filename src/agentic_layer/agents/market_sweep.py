"""MarketSweepAgent — Step 3 of the LandIntel 5-step Discovery DAG.

Market Web Sweep → Plots: scrapes country-native real-estate portals and web
search for land-for-sale listings, then filters them via LLM.

Globally scalable: the ``_GLOBAL_PORTAL_REGISTRY`` covers 40+ countries
across every major market (EU, Americas, MENA, Africa, Asia-Pacific).
For countries in the registry, Brave/Tavily/DDG queries are routed to their
native portals automatically.  For countries not yet in the registry the stage
falls back to a generic English + local-language web search — it never returns
zero candidates just because a portal entry is missing.

Portal HTML scraping: only PropertyGuru-network countries (MY/TH/VN/ID/SG)
are scraped directly; all other countries are discovered via site-scoped web
search queries (DDG/Brave/Tavily) which is more maintainable and just as
effective for listing discovery.

Graceful degradation: with no portals reachable and no search/LLM keys the
stage returns an empty, ``ok``-status result (it does not raise).
"""
from __future__ import annotations

import hashlib
import json
import re
from typing import Any

import httpx

try:
    from bs4 import BeautifulSoup
except Exception:  # pragma: no cover - defensive
    BeautifulSoup = None  # type: ignore[assignment]

try:
    import h3
except Exception:  # pragma: no cover - defensive
    h3 = None  # type: ignore[assignment]

from src.agentic_layer.agents._land_stage_base import CallBudgetExceeded, LandStageAgent
from src.agentic_layer.schemas.knowledge_graph import coerce_country_iso2
from src.config.logger import get_logger
from src.runtime.net import tls_verify

logger = get_logger("MarketSweepAgent")


def _currency_for_country(iso2: str) -> str:
    """ISO-4217 currency for any country — falls back through the global bootstrap,
    then to USD.  Never a fixed regional default."""
    code = (iso2 or "").strip().upper()
    try:
        from src.agentic_layer.services.global_country_bootstrap import _DEFAULT_CURRENCY
        return _DEFAULT_CURRENCY.get(code, "USD")
    except Exception:  # noqa: BLE001
        return "USD"


def _get_country_label(iso2: str) -> str:
    """Human-readable country name for any ISO-2 code — used in search queries."""
    code = (iso2 or "").strip().upper()
    _LABELS: dict[str, str] = {
        # Southeast Asia
        "MY": "CountryA", "SG": "CountryC", "TH": "CountryE",
        "VN": "CountryB", "ID": "CountryD", "PH": "CountryF",
        "MM": "CountryI", "KH": "CountryG", "LA": "CountryH", "BN": "CountryJ",
        # East Asia
        "CN": "China", "JP": "Japan", "KR": "South Korea",
        "HK": "Hong Kong", "TW": "Taiwan", "MO": "Macau",
        # South Asia
        "IN": "India", "PK": "Pakistan", "BD": "Bangladesh",
        "LK": "Sri Lanka", "NP": "Nepal",
        # Europe
        "NL": "Netherlands", "UK": "United Kingdom", "GB": "United Kingdom",
        "DE": "Germany", "FR": "France", "ES": "Spain", "IT": "Italy",
        "PT": "Portugal", "BE": "Belgium", "PL": "Poland", "SE": "Sweden",
        "NO": "Norway", "DK": "Denmark", "FI": "Finland", "CH": "Switzerland",
        "AT": "Austria", "IE": "Ireland", "RO": "Romania", "GR": "Greece",
        "CZ": "Czech Republic", "HU": "Hungary", "SK": "Slovakia",
        "BG": "Bulgaria", "HR": "Croatia", "SI": "Slovenia", "EE": "Estonia",
        "LV": "Latvia", "LT": "Lithuania", "LU": "Luxembourg", "MT": "Malta",
        "CY": "Cyprus", "RS": "Serbia", "BA": "Bosnia", "MK": "North Macedonia",
        "AL": "Albania", "ME": "Montenegro", "XK": "Kosovo",
        "UA": "Ukraine", "BY": "Belarus", "MD": "Moldova",
        # Americas
        "US": "United States", "CA": "Canada", "MX": "Mexico",
        "BR": "Brazil", "AR": "Argentina", "CL": "Chile", "CO": "Colombia",
        "PE": "Peru", "VE": "Venezuela", "EC": "Ecuador", "BO": "Bolivia",
        "PY": "Paraguay", "UY": "Uruguay", "GY": "Guyana",
        "CR": "Costa Rica", "PA": "Panama", "GT": "Guatemala",
        "HN": "Honduras", "SV": "El Salvador", "NI": "Nicaragua",
        "CU": "Cuba", "DO": "Dominican Republic", "JM": "Jamaica",
        # Middle East
        "AE": "United Arab Emirates", "SA": "Saudi Arabia", "QA": "Qatar",
        "KW": "Kuwait", "BH": "Bahrain", "OM": "Oman", "IL": "Israel",
        "TR": "Turkey", "EG": "Egypt", "JO": "Jordan", "LB": "Lebanon",
        "IQ": "Iraq", "IR": "Iran",
        # Africa
        "ZA": "South Africa", "KE": "Kenya", "NG": "Nigeria",
        "GH": "Ghana", "ET": "Ethiopia", "TZ": "Tanzania",
        "UG": "Uganda", "RW": "Rwanda", "MA": "Morocco",
        "TN": "Tunisia", "DZ": "Algeria", "ZW": "Zimbabwe",
        "ZM": "Zambia", "MZ": "Mozambique", "SN": "Senegal",
        "CI": "Ivory Coast", "CM": "Cameroon",
        # Oceania
        "AU": "Australia", "NZ": "New Zealand", "FJ": "Fiji",
        "PG": "CountryK",
    }
    return _LABELS.get(code, code)


# Global portal registry — the single source of truth for land-listing portals.
# ISO-2 → ordered list of portal domains (most authoritative first).
# Used for: (1) site-scoped Brave/DDG queries, (2) PropertyGuru HTML scraping
# (MY/TH/VN/ID/SG only), (3) LLM filter context.
_GLOBAL_PORTAL_REGISTRY: dict[str, list[str]] = {
    # === SOUTHEAST ASIA ===
    "MY": ["propertyguru.com.my", "iproperty.com.my", "mudah.my", "edgeprop.my"],
    "SG": ["propertyguru.com.sg", "99.co", "srx.com.sg", "edgeprop.sg"],
    "TH": ["propertyguru.co.th", "ddproperty.com", "fazwaz.co.th", "baania.com"],
    "VN": ["batdongsan.com.vn", "mogi.vn", "dotproperty.com.vn", "fazwaz.vn"],
    "ID": ["propertyguru.co.id", "rumah.com", "lamudi.co.id", "olx.co.id"],
    "PH": ["propertyguru.com.ph", "lamudi.com.ph", "dotproperty.com.ph", "olx.ph"],
    "MM": ["home.com.mm", "dotproperty.com.mm"],
    "KH": ["realestate.com.kh", "khmer24.com"],
    "LA": ["laohomeland.com"],
    "BN": ["brudirect.com"],
    # === EUROPE ===
    # funda.nl is deliberately absent: its terms ban scraping and AI use (see url_safety.TOS_BLOCKED_DOMAINS).
    "NL": ["jaap.nl", "pararius.nl", "agencyr.nl"],
    "GB": ["rightmove.co.uk", "zoopla.co.uk", "onthemarket.com", "savills.co.uk"],
    "UK": ["rightmove.co.uk", "zoopla.co.uk", "onthemarket.com", "savills.co.uk"],
    "DE": ["immobilienscout24.de", "immowelt.de", "kleinanzeigen.de", "immonet.de"],
    "FR": ["seloger.com", "leboncoin.fr", "bienici.com", "pap.fr"],
    "ES": ["idealista.com", "fotocasa.es", "pisos.com", "habitaclia.com"],
    "IT": ["idealista.it", "immobiliare.it", "casa.it", "subito.it"],
    "PT": ["idealista.pt", "imovirtual.com", "supercasa.pt", "olx.pt"],
    "BE": ["immoweb.be", "zimmo.be", "logic-immo.be"],
    "PL": ["otodom.pl", "gratka.pl", "morizon.pl", "olx.pl"],
    "SE": ["hemnet.se", "booli.se", "blocket.se"],
    "NO": ["finn.no", "eiendomsverdi.no"],
    "DK": ["boligsiden.dk", "home.dk", "danbolig.dk"],
    "FI": ["etuovi.com", "oikotie.fi"],
    "CH": ["homegate.ch", "immoscout24.ch", "comparis.ch"],
    "AT": ["willhaben.at", "immobilienscout24.at", "immo-contract.com"],
    "IE": ["daft.ie", "myhome.ie"],
    "RO": ["imobiliare.ro", "storia.ro", "olx.ro"],
    "GR": ["xe.gr", "spitogatos.gr"],
    "CZ": ["sreality.cz", "bezrealitky.cz", "reality.idnes.cz"],
    "HU": ["ingatlan.com", "jofogas.hu"],
    "SK": ["nehnutelnosti.sk", "reality.sk"],
    "BG": ["imot.bg", "address.bg"],
    "HR": ["njuskalo.hr", "index.hr"],
    "EE": ["kv.ee", "city24.ee"],
    "LV": ["ss.lv", "city24.lv"],
    "LT": ["aruodas.lt", "skelbiu.lt"],
    "UA": ["dom.ria.com", "olx.ua"],
    "RS": ["nekretnine.rs", "4zida.rs"],
    # === AMERICAS ===
    "US": ["zillow.com", "realtor.com", "landwatch.com", "land.com", "loopnet.com"],
    "CA": ["realtor.ca", "remax.ca", "centris.ca", "zolo.ca"],
    "BR": ["vivareal.com.br", "zapimoveis.com.br", "olx.com.br", "imovelweb.com.br"],
    "MX": ["inmuebles24.com", "lamudi.com.mx", "vivanuncios.com.mx", "metros2.com"],
    "AR": ["zonaprop.com.ar", "argenprop.com", "mercadolibre.com.ar"],
    "CL": ["portalinmobiliario.com", "yapo.cl", "mercadolibre.cl"],
    "CO": ["metrocuadrado.com", "fincaraiz.com.co", "vivienda.com"],
    "PE": ["urbania.pe", "adondevivir.com"],
    "UY": ["infocasas.com.uy", "mercadolibre.com.uy"],
    "EC": ["plusvalia.com", "mercadolibre.com.ec"],
    "PY": ["infocasas.com.py"],
    "BO": ["ipc.com.bo"],
    # === EAST ASIA ===
    "CN": ["fang.com", "anjuke.com", "lianjia.com", "58.com"],
    "JP": ["suumo.jp", "homes.co.jp", "athome.co.jp", "realestate.co.jp"],
    "KR": ["zigbang.com", "dabang.com", "naver.com"],
    "HK": ["squarefoot.com.hk", "midland.com.hk", "centaline.com"],
    "TW": ["591.com.tw", "sinyi.com.tw", "yungching.com.tw"],
    # === SOUTH ASIA ===
    "IN": ["99acres.com", "magicbricks.com", "housing.com", "makaan.com"],
    "PK": ["zameen.com", "olx.com.pk"],
    "BD": ["bproperty.com", "bikroy.com"],
    "LK": ["ikman.lk", "lankapropertyweb.com"],
    # === MIDDLE EAST & NORTH AFRICA ===
    "AE": ["bayut.com", "propertyfinder.ae", "dubizzle.com"],
    "SA": ["aqar.fm", "bayut.com/saudi-arabia"],
    "QA": ["propertyfinder.qa", "lamudi.com.qa"],
    "KW": ["propertyfinder.com.kw"],
    "BH": ["propertyfinder.com.bh"],
    "OM": ["propertyfinder.com.om"],
    "EG": ["aqarmap.com", "olx.com.eg", "propertyfinder.com.eg"],
    "TR": ["sahibinden.com", "hepsiemlak.com", "emlakjet.com"],
    "IL": ["yad2.co.il", "madlan.co.il"],
    "JO": ["propertyfinder.com.jo"],
    "MA": ["mubawab.ma", "sarouty.ma"],
    "TN": ["mubawab.tn", "tayara.tn"],
    "DZ": ["ouedkniss.com", "mubawab.dz"],
    # === AFRICA ===
    "ZA": ["property24.com", "privateproperty.co.za", "seeff.com", "pam-golding.co.za"],
    "KE": ["buyrentkenya.com", "pigiame.co.ke", "hauzisha.co.ke"],
    "NG": ["propertypro.ng", "tolet.com.ng", "nigeriaproperty.com"],
    "GH": ["meqasa.com", "realestateinghana.com"],
    "TZ": ["buyhouse.co.tz", "afford.co.tz"],
    "UG": ["lamudi.co.ug", "realtor.co.ug"],
    "ET": ["flats.ethiopian.com"],
    "RW": ["realtor.co.rw"],
    "SN": ["jumia.sn", "dakarluxuryrentals.com"],
    # === OCEANIA ===
    "AU": ["realestate.com.au", "domain.com.au", "allhomes.com.au"],
    "NZ": ["trademe.co.nz", "realestate.co.nz", "homes.co.nz"],
}

# Local-language land listing queries for major markets.
_LOCAL_LAND_QUERIES: dict[str, str] = {
    # SE-Asia
    "MY": "tanah untuk dijual",
    "ID": "tanah dijual",
    "TH": "ขายที่ดิน",
    "VN": "bán đất",
    "PH": "lupa para sa sale",
    # Europe
    "NL": "grond te koop",
    "DE": "Grundstück kaufen",
    "FR": "terrain à vendre",
    "ES": "terreno en venta",
    "IT": "terreno in vendita",
    "PT": "terreno à venda",
    "BE": "grond te koop",
    "PL": "działka na sprzedaż",
    "SE": "tomt till salu",
    "NO": "tomt til salgs",
    "DK": "grund til salg",
    "FI": "tontti myytävänä",
    "CH": "Grundstück kaufen",
    "AT": "Grundstück kaufen",
    "RO": "teren de vânzare",
    "GR": "οικόπεδο προς πώληση",
    "CZ": "pozemek na prodej",
    "HU": "telek eladó",
    "PL": "działka na sprzedaż",
    "SK": "pozemok na predaj",
    "HR": "građevinsko zemljište prodaja",
    "UA": "земля продаж",
    # East Asia
    "CN": "土地出售",
    "JP": "土地 売り",
    "KR": "토지 매매",
    "TW": "土地買賣",
    "HK": "土地買賣",
    # South Asia
    "IN": "land for sale",
    "PK": "زمین برائے فروخت",
    # Middle East
    "AE": "أرض للبيع",
    "SA": "أرض للبيع",
    "EG": "أرض للبيع",
    "TR": "arsa satılık",
    # Americas
    "BR": "terreno à venda",
    "MX": "terreno en venta",
    "AR": "terreno en venta",
    "CL": "terreno en venta",
    "CO": "lote en venta",
    "PE": "terreno en venta",
    # Africa
    "ZA": "land for sale",
    "KE": "land for sale",
    "NG": "land for sale",
    "GH": "land for sale",
    # Oceania
    "AU": "land for sale",
    "NZ": "land for sale",
}

# Asset-class translations for major markets.
_AC_TRANSLATIONS: dict[str, dict[str, str]] = {
    "MY": {
        "industrial_land": "tanah perindustrian",
        "residential_land": "tanah perumahan",
        "commercial_land": "tanah komersial",
        "agricultural_land": "tanah pertanian",
    },
    "VN": {
        "industrial_land": "đất công nghiệp",
        "residential_land": "đất thổ cư",
        "commercial_land": "đất thương mại",
        "agricultural_land": "đất nông nghiệp",
    },
    "TH": {
        "industrial_land": "ที่ดินอุตสาหกรรม",
        "residential_land": "ที่ดินอยู่อาศัย",
        "commercial_land": "ที่ดินพาณิชยกรรม",
        "agricultural_land": "ที่ดินเกษตรกรรม",
    },
    "SG": {
        "industrial_land": "industrial land B1 B2",
        "residential_land": "residential landed property",
        "commercial_land": "commercial land site",
        "agricultural_land": "agricultural land farm",
    },
    "DE": {
        "industrial_land": "Industriegelände",
        "residential_land": "Wohngrundstück",
        "commercial_land": "Gewerbegrundstück",
        "agricultural_land": "landwirtschaftliche Fläche",
    },
    "FR": {
        "industrial_land": "terrain industriel",
        "residential_land": "terrain résidentiel",
        "commercial_land": "terrain commercial",
        "agricultural_land": "terrain agricole",
    },
    "ES": {
        "industrial_land": "terreno industrial",
        "residential_land": "terreno residencial",
        "commercial_land": "terreno comercial",
        "agricultural_land": "terreno agrícola",
    },
    "IT": {
        "industrial_land": "terreno industriale",
        "residential_land": "terreno residenziale",
        "commercial_land": "terreno commerciale",
        "agricultural_land": "terreno agricolo",
    },
    "NL": {
        "industrial_land": "industrieterrein",
        "residential_land": "woonkavel",
        "commercial_land": "commerciële grond",
        "agricultural_land": "landbouwgrond",
    },
    "PT": {
        "industrial_land": "terreno industrial",
        "residential_land": "terreno residencial",
        "commercial_land": "terreno comercial",
        "agricultural_land": "terreno agrícola",
    },
    "PL": {
        "industrial_land": "działka przemysłowa",
        "residential_land": "działka budowlana",
        "commercial_land": "działka komercyjna",
        "agricultural_land": "działka rolna",
    },
    "CN": {
        "industrial_land": "工业用地",
        "residential_land": "住宅用地",
        "commercial_land": "商业用地",
        "agricultural_land": "农业用地",
    },
    "JP": {
        "industrial_land": "工業用地",
        "residential_land": "住宅用地",
        "commercial_land": "商業用地",
        "agricultural_land": "農地",
    },
    "KR": {
        "industrial_land": "공업용지",
        "residential_land": "주거용지",
        "commercial_land": "상업용지",
        "agricultural_land": "농지",
    },
    "BR": {
        "industrial_land": "terreno industrial",
        "residential_land": "terreno residencial",
        "commercial_land": "terreno comercial",
        "agricultural_land": "área rural",
    },
    "TR": {
        "industrial_land": "sanayi arsası",
        "residential_land": "konut arsası",
        "commercial_land": "ticari arsa",
        "agricultural_land": "tarım arazisi",
    },
    "AE": {
        "industrial_land": "أرض صناعية",
        "residential_land": "أرض سكنية",
        "commercial_land": "أرض تجارية",
        "agricultural_land": "أرض زراعية",
    },
}


class MarketSweepAgent(LandStageAgent):
    """Land-listing discovery + void-intersection filtering (Stage 3).

    Cheap→premium cascade: broad listing sweep is cheap; only void-intersecting
    listings escalate to the premium LandIntel qualify LLM for hard-data
    extraction. Token isolation: own rate-limiter + budget envelope."""

    _agent_name = "market_sweep"

    # PropertyGuru HTML scraping is only reliable on these countries where the
    # network owns the portal and the HTML structure is known. All other countries
    # go through web search (DDG/Brave/Tavily) using _GLOBAL_PORTAL_REGISTRY.
    _PROPERTYGURU_SCRAPE_DOMAINS = {
        "MY": "https://www.propertyguru.com.my",
        "TH": "https://www.propertyguru.co.th",
        "VN": "https://www.propertyguru.com.vn",
        "ID": "https://www.propertyguru.co.id",
        "SG": "https://www.propertyguru.com.sg",
    }
    _MAX_PAGES = 3
    _MAX_LISTINGS_TOTAL = 100

    def __init__(self) -> None:
        super().__init__(
            rpm=30,
            daily_budget_usd=float(self._env("REOS_MARKETSWEEP_DAILY_BUDGET_USD", "10.0") or "10.0"),
        )
        self._http_client: httpx.AsyncClient | None = None
        self._brave_api_key = self._env("BRAVE_SEARCH_API_KEY") or self._env("REOS_BRAVE_API_KEY")
        self._tavily_api_key = self._env("REOS_TAVILY_API_KEY") or self._env("TAVILY_API_KEY")
        # DDG/DeepSeek web search router — always available, zero API keys.
        self._web_router = None  # lazy init

    async def _get_client(self) -> httpx.AsyncClient:
        if self._http_client is None:
            self._http_client = httpx.AsyncClient(
                timeout=httpx.Timeout(30.0),
                headers={"User-Agent": "REOS-LandIntel/3.0 MarketSweep"},
            )
        return self._http_client

    async def _get_lenient_client(self) -> httpx.AsyncClient:
        """Client for domains with known-broken TLS certs (e.g. propertyguru.co.th
        returns CERTIFICATE_VERIFY_FAILED on a hostname mismatch).

        TLS verification is governed by the shared ``tls_verify()`` helper —
        secure by default, and only relaxable via ``REOS_VERIFY_SSL=0`` in a
        development environment (``REOS_ENV=development``). This keeps the
        "SSL fallback" capability without disabling verification unconditionally
        in production (the D-004 security guard).
        """
        if not hasattr(self, "_lenient_client") or self._lenient_client is None:
            self._lenient_client = httpx.AsyncClient(
                timeout=httpx.Timeout(30.0),
                headers={"User-Agent": "REOS-LandIntel/3.0 MarketSweep"},
                verify=tls_verify(),
            )
        return self._lenient_client

    # ── Public API ──────────────────────────────────────────────────────────

    async def execute(self, state: dict[str, Any]) -> dict[str, Any]:
        country_iso2 = coerce_country_iso2(
            state.get("country_iso2") or state.get("country"), default=""
        )
        region_label = str(state.get("region_label", "") or state.get("scenario_city", ""))
        void_polygons = state.get("topological_void_polygons", []) or []
        void_h3_set = self._build_void_h3_set(void_polygons)

        candidates: list[dict[str, Any]] = []
        tool_calls = 0
        void_intersecting = 0
        escalated = 0
        errors: list[str] = []

        try:
            # PropertyGuru self-gates on a per-country domain map (returns [] for
            # unsupported countries), so it is safe to call for any country.
            candidates.extend(await self._scrape_propertyguru(country_iso2, region_label or "land"))
            tool_calls += self._MAX_PAGES

            # iProperty is a CountryA-only portal (iproperty.com.my). Only scrape it
            # for MY — calling it for any other country surfaced CountryA listings
            # that were then mis-stamped with the walking cell's country.
            if country_iso2 == "MY":
                candidates.extend(await self._scrape_iproperty(region_label or "land"))
                tool_calls += 1

            asset_class = str(state.get("asset_class", ""))
            # Country-neutral web query — no hard-coded language keywords. A prior
            # Malay "tanah untuk dijual" term biased every country's search toward
            # CountryA results. The region + country tokens localise it enough.
            for sl in await self._search_brave_tavily(
                f"land for sale {region_label} {country_iso2}".strip(),
                country_iso2=country_iso2,
                asset_class=asset_class,
            ):
                candidates.append(sl)
            tool_calls += 1

            for c in candidates:
                c["country_iso2"] = country_iso2
                c.setdefault("currency", _currency_for_country(country_iso2))
                c["h3_index"] = self._h3_of(c.get("latitude"), c.get("longitude"))
                if void_h3_set and self._intersects_void_polygon(c.get("h3_index", ""), void_h3_set):
                    c["void_polygon_id"] = self._void_id_for(c["h3_index"], void_polygons)
                    void_intersecting += 1
                    if await self._deep_extract_premium(c):
                        escalated += 1

            candidates = self._deduplicate_candidates(candidates)
        except Exception as exc:  # noqa: BLE001 — never abort the DAG
            logger.error("MarketSweepAgent failed: %s", exc)
            errors.append(str(exc))

        status = "ok" if not errors else "degraded"
        return {
            "land_candidates": candidates[: self._MAX_LISTINGS_TOTAL],
            "agent_reports": self._report(
                status=status,
                summary=(
                    f"Found {len(candidates)} candidates "
                    f"({void_intersecting} void-intersecting, {escalated} escalated to premium)."
                ),
                findings=[c.get("listing_url", "?") for c in candidates[:5]],
                tool_calls=tool_calls,
                data={
                    "candidates_found": len(candidates),
                    "void_intersecting": void_intersecting,
                    "escalated_to_premium": escalated,
                    "errors": errors,
                },
            ),
        }

    # ── PropertyGuru scraper ──────────────────────────────────────────────────

    async def _scrape_propertyguru(self, country_iso2: str, district: str) -> list[dict[str, Any]]:
        domain = self._PROPERTYGURU_SCRAPE_DOMAINS.get(country_iso2)
        if not domain or BeautifulSoup is None:
            return []
        listings: list[dict[str, Any]] = []
        # Phase 1.1: PropertyGuru SSL certs are often broken (hostname mismatch).
        # Use the lenient client (TLS governed by tls_verify()) to tolerate
        # CERTIFICATE_VERIFY_FAILED only when explicitly relaxed in development.
        client = await self._get_lenient_client()
        for page in range(1, self._MAX_PAGES + 1):
            if self._budget_exhausted():
                break
            await self._rate_limiter.acquire()
            try:
                url = f"{domain}/property-for-sale/{district.lower().replace(' ', '-')}-land/{page}"
                resp = await self.call_with_budget(
                    lambda u=url: client.get(u, follow_redirects=True),
                    provider="google",  # web-tier fetch; not a discovery-provider signal
                    record_health=False,
                )
                if resp.status_code != 200:
                    continue
                soup = BeautifulSoup(resp.text, "html.parser")
                for card in soup.select('[class*="listing-card"], [class*="property-card"], article'):
                    listing = self._parse_propertyguru_card(card, domain, country_iso2)
                    if listing:
                        listings.append(listing)
            except (httpx.HTTPError, Exception) as exc:  # noqa: BLE001
                logger.warning("PropertyGuru scrape error (page %d): %s", page, exc)
                break
        return listings

    def _parse_propertyguru_card(self, card: Any, domain: str, country_iso2: str) -> dict[str, Any] | None:
        try:
            title_el = card.select_one('[class*="title"], h2, h3, a[class*="heading"]')
            price_el = card.select_one('[class*="price"], [class*="Price"]')
            area_el = card.select_one('[class*="area"], [class*="land-size"], [class*="floor-area"]')
            link_el = card.select_one("a[href]")
            title = title_el.get_text(strip=True) if title_el else ""
            if not title:
                return None
            price = self._parse_price(price_el.get_text(strip=True) if price_el else "")
            area_sqm = self._parse_area(area_el.get_text(strip=True) if area_el else "")
            href = link_el.get("href", "") if link_el else ""
            return {
                "listing_url": href if str(href).startswith("http") else f"{domain}{href}",
                "title": title,
                "price_per_sqm": (price / area_sqm) if (price and area_sqm) else None,
                "total_asking_price": price,
                "area_sqm": area_sqm,
                "source_platform": "propertyguru",
            }
        except Exception:  # noqa: BLE001
            return None

    # ── iProperty scraper ──────────────────────────────────────────────────────

    async def _scrape_iproperty(self, district: str) -> list[dict[str, Any]]:
        if BeautifulSoup is None:
            return []
        listings: list[dict[str, Any]] = []
        client = await self._get_client()
        if self._budget_exhausted():
            return listings
        await self._rate_limiter.acquire()
        try:
            url = f"https://www.iproperty.com.my/sale/{district.lower().replace(' ', '-')}/land/"
            resp = await self.call_with_budget(
                lambda u=url: client.get(u, follow_redirects=True),
                provider="google",  # web-tier fetch; not a discovery-provider signal
                record_health=False,
            )
            if resp.status_code == 200:
                soup = BeautifulSoup(resp.text, "html.parser")
                for card in soup.select('[class*="listing"], [class*="card"], .property-item')[:30]:
                    title_el = card.select_one("h2, h3, a[class*='title']")
                    link_el = card.select_one("a[href]")
                    if title_el and link_el:
                        listings.append(
                            {
                                "listing_url": link_el.get("href", ""),
                                "title": title_el.get_text(strip=True),
                                "source_platform": "iproperty",
                            }
                        )
        except (httpx.HTTPError, CallBudgetExceeded) as exc:
            logger.warning("iProperty scrape error: %s", exc)
        return listings

    # ── Brave / Tavily search ────────────────────────────────────────────────

    async def _search_brave_tavily(self, query: str, *, country_iso2: str = "", asset_class: str = "") -> list[dict[str, Any]]:
        """Search land listings via ALL available sources.

        DDG always runs first (free, zero API keys). Brave/Tavily supplement
        when keys are configured. Results are merged and deduplicated."""
        if self._budget_exhausted():
            return []

        # Tier 1: Enhanced search (Tavily → DDG fallback → LLM filter)
        results = await self._search_land_listings_enhanced(query, country_iso2=country_iso2, asset_class=asset_class)
        seen = {r.get("listing_url", "") for r in results if r.get("listing_url")}

        # Tier 2: Brave/Tavily as paid enrichment when keys are present.
        if self._brave_api_key or self._tavily_api_key:
            client = await self._get_client()
            await self._rate_limiter.acquire()
            if self._brave_api_key:
                try:
                    # Build a country-aware site filter from the global registry.
                    # Falls back to a generic query when the country has no portals.
                    portals = _GLOBAL_PORTAL_REGISTRY.get(country_iso2.upper(), [])
                    if portals:
                        site_filter = " OR ".join(f"site:{d}" for d in portals[:3])
                        brave_query = f"{site_filter} {query}"
                    else:
                        brave_query = query
                    resp = await self.call_with_budget(
                        lambda bq=brave_query: client.get(
                            "https://api.search.brave.com/res/v1/web/search",
                            headers={
                                "X-Subscription-Token": self._brave_api_key,
                                "Accept": "application/json",
                            },
                            params={"q": bq, "count": 20},
                        ),
                        provider="brave",
                    )
                    if resp.status_code == 200:
                        for r in resp.json().get("web", {}).get("results", []):
                            url = r.get("url", "")
                            if url and url not in seen:
                                seen.add(url)
                                results.append({
                                    "listing_url": url,
                                    "title": r.get("title", ""),
                                    "description": r.get("description", ""),
                                    "source_platform": "brave_search",
                                })
                    self._charge(0.001)
                except CallBudgetExceeded:
                    pass
            if self._tavily_api_key:
                try:
                    resp = await self.call_with_budget(
                        lambda: client.post(
                            "https://api.tavily.com/search",
                            json={"api_key": self._tavily_api_key, "query": query, "max_results": 20},
                        ),
                        provider="tavily",
                    )
                    if resp.status_code == 200:
                        for r in resp.json().get("results", []):
                            url = r.get("url", "")
                            if url and url not in seen:
                                seen.add(url)
                                results.append({
                                    "listing_url": url,
                                    "title": r.get("title", ""),
                                    "description": r.get("content", ""),
                                    "source_platform": "tavily",
                                })
                except CallBudgetExceeded:
                    pass
        return results

    # ── Enhanced land listing search (Tavily primary, DDG fallback, LLM filter) ─

    async def _search_tavily_direct(self, query: str) -> list[dict[str, Any]] | None:
        """Direct Tavily API call for higher-quality real estate search results.

        Returns None on failure so callers can fall back to DDG."""
        if not self._tavily_api_key:
            return None
        try:
            client = await self._get_client()
            resp = await self.call_with_budget(
                lambda: client.post(
                    "https://api.tavily.com/search",
                    json={
                        "api_key": self._tavily_api_key,
                        "query": query,
                        "search_depth": "advanced",
                        "max_results": 10,
                        "include_answer": False,
                    },
                    timeout=15.0,
                ),
                provider="tavily",
            )
            if resp.status_code == 200:
                data = resp.json()
                results = []
                for r in data.get("results", []):
                    results.append({
                        "listing_url": r.get("url", ""),
                        "title": r.get("title", ""),
                        "description": r.get("content", ""),
                        "source": "tavily",
                    })
                return results if results else None
        except Exception as exc:
            logger.warning("MarketSweep Tavily search error: %s", exc)
        return None

    async def _search_land_listings_enhanced(
        self, query: str, *, country_iso2: str = "", asset_class: str = ""
    ) -> list[dict[str, Any]]:
        """Global land listing search: Tavily primary → DDG fallback → LLM filter.

        Builds country-aware queries from the global portal registry, covering
        40+ countries.  For any country — even one with no portal entry — at
        minimum a generic English search + local-language search are attempted,
        so the stage never produces zero candidates due to a missing registry
        entry alone."""
        results: list[dict[str, Any]] = []
        try:
            from src.agentic_layer.services.web_search_router import WebSearchRouter
        except Exception:
            logger.info("MarketSweep: WebSearchRouter unavailable.")
            return results

        if self._web_router is None:
            self._web_router = WebSearchRouter()
        router = self._web_router

        code = (country_iso2 or "").upper()
        country_label = _get_country_label(code) if code else ""
        ac_label = (asset_class or "land").replace("_", " ")
        ac_short = ac_label.split()[0] if ac_label else "land"

        # Local language translations for asset class + query
        ac_translations = _AC_TRANSLATIONS.get(code, {})
        local_ac = ac_translations.get(asset_class, "")
        local_q = _LOCAL_LAND_QUERIES.get(code, "")
        portal_domains = _GLOBAL_PORTAL_REGISTRY.get(code, [])

        # Always run at least 2 generic English queries — these work for every
        # country and produce results even when no portal is configured.
        queries: list[str] = [
            f"{ac_label} land for sale {country_label}".strip(),
            f"{ac_short} development plot {country_label}".strip(),
        ]
        # Site-scoped queries for the country's top portals (high precision)
        for domain in portal_domains[:2]:
            queries.append(f"site:{domain} {ac_label} land for sale")
        # Local-language query (highest recall for non-English markets)
        if local_q:
            if local_ac:
                queries.append(f"{local_ac} {local_q}")
            else:
                queries.append(f"{local_q} {country_label}".strip())

        seen_urls: set[str] = set()
        for q in queries[:4]:  # max 4 queries per desk
            if self._budget_exhausted():
                break
            await self._rate_limiter.acquire()
            try:
                # Router handles priority cascade: tries each provider in order
                page = await self.call_with_budget(
                    lambda q=q: router.search(q, max_results=10, country=country_iso2),
                    provider="ddgs",
                )
                for r in (page or []):
                    url = r.get("url", "") or r.get("listing_url", "")
                    if url and url not in seen_urls:
                        seen_urls.add(url)
                        cand = {
                            "listing_url": url,
                            "title": r.get("title", ""),
                            "description": r.get("snippet", "") or r.get("description", ""),
                            "source_platform": r.get("source", "web"),
                            "country_iso2": country_iso2.upper(),
                        }
                        # SerpAPI local (Google Maps) results carry GPS + address —
                        # free real coordinates for Gap 1 (no geocoding call needed).
                        if r.get("latitude") and r.get("longitude"):
                            cand["latitude"] = r["latitude"]
                            cand["longitude"] = r["longitude"]
                            cand["geocode_source"] = "serpapi_local"
                        if r.get("address"):
                            cand["formatted_address"] = r["address"]
                        results.append(cand)
            except Exception as exc:
                logger.warning("MarketSweep search error for '%s': %s", q[:60], exc)

        raw_count = len(results)

        # If ALL queries returned zero results, surface provider health so the
        # cockpit can explain *why* (e.g. "Serper: 403 Unauthorized, Brave: key invalid").
        if raw_count == 0 and router is not None:
            health = getattr(router, "provider_status", lambda: {})()
            failed = {
                p: h for p, h in health.get("health", {}).items()
                if h.get("failure", 0) > 0
            }
            if failed:
                logger.warning(
                    "MarketSweep: all queries returned 0 results for %s/%s. "
                    "Provider health: %s",
                    country_iso2, asset_class,
                    "; ".join(
                        f"{p}: {h['failure']} fails (last: {h.get('lastError','?')[:60]})"
                        for p, h in failed.items()
                    ),
                )

        # LLM filter: classify each result as real estate listing or noise.
        if results:
            results = await self._llm_filter_listings(results, country_iso2, asset_class)

        logger.info(
            "MarketSweep: %d raw → %d verified land listings (LLM filtered).",
            raw_count, len(results),
        )
        return results

    async def _llm_filter_listings(
        self, candidates: list[dict[str, Any]], country_iso2: str, asset_class: str
    ) -> list[dict[str, Any]]:
        """Filter raw web results through DeepSeek to keep only real land listings.

        Batches candidates and asks a cheap LLM to classify each as a real estate
        listing vs noise (app store page, transit app, government site, etc.).
        Drops anything that isn't a genuine land/property listing."""
        if not candidates:
            return candidates

        llm = self._build_llm()
        if llm is None:
            logger.info("MarketSweep: no LLM for filtering — returning raw results.")
            return candidates

        country_label = _get_country_label(country_iso2) if country_iso2 else country_iso2
        ac_label = (asset_class or "land").replace("_", " ")

        system = (
            "You are a real estate data quality classifier for the Platform LandIntel platform. "
            "Your job: classify web search results as genuine land/property listings or noise.\n\n"
            "GENUINE LAND LISTING (score ≥ 0.4):\n"
            "- Property portal page listing specific land/plot for sale\n"
            "- Real estate agent listing for development land\n"
            "- Auction/foreclosure land listing\n"
            "- Government land tender/sale announcement\n"
            "- Any URL from a known real estate domain (funda, rightmove, idealista, "
            "immobilienscout24, propertyguru, zillow, 99acres, seloger, immobiliare, "
            "property24, bayut, realestate.com.au, etc.)\n\n"
            "BORDERLINE (score 0.2-0.4):\n"
            "- Business/company pages that may own land\n"
            "- Development project news mentioning specific locations\n"
            "- Infrastructure project pages near developable land\n\n"
            "NOISE (score < 0.2):\n"
            "- Mobile apps (Google Play, App Store)\n"
            "- Transit/transport apps or services\n"
            "- News articles not about specific land sales\n"
            "- Wikipedia/generic information pages\n"
            "- Social media posts\n"
            "- Pages in wrong language/geography\n\n"
            f"CONTEXT: searching for {ac_label} land for sale in {country_label}.\n\n"
            "For each item, return: {\"idx\": <the [N] number>, \"score\": 0.0-1.0, "
            "\"is_land_listing\": true/false, \"reason\": \"one-line\"}\n"
            "The `idx` MUST be the exact [N] number shown before each item. "
            "Return ONLY a JSON array with one object per item. No explanation."
        )
        system = self._with_role(system)

        filtered: list[dict[str, Any]] = []
        batch_size = 10
        for i in range(0, len(candidates), batch_size):
            batch = candidates[i:i + batch_size]
            user = "\n".join(
                f"[{j}] {c.get('title', '')[:120]}\n    URL: {c.get('listing_url', '')}"
                for j, c in enumerate(batch)
            )
            try:
                import asyncio
                from langchain_core.messages import HumanMessage, SystemMessage

                def _call() -> str:
                    resp = llm.invoke([SystemMessage(content=system), HumanMessage(content=user)])
                    return getattr(resp, "content", str(resp))

                content = await self.call_with_budget(
                    lambda: asyncio.to_thread(_call),
                    provider="llm",
                )
                # Parse LLM JSON response
                import re, json
                text = (content or "").strip()
                text = re.sub(r"^```(?:json)?\s*", "", text)
                text = re.sub(r"\s*```$", "", text)
                try:
                    scores = json.loads(text)
                    if isinstance(scores, dict):
                        scores = [scores]
                    if isinstance(scores, list):
                        for item in scores:
                            if not isinstance(item, dict):
                                continue
                            score = float(item.get("score", 0.5))
                            is_listing = item.get("is_land_listing", score >= 0.4)
                            if not (is_listing or score >= 0.4):
                                continue
                            # Match by index (robust) — LLMs mangle URL strings,
                            # so we anchor on the [N] label sent in the prompt.
                            matched = None
                            idx = item.get("idx")
                            if idx is not None:
                                try:
                                    j = int(idx)
                                    if 0 <= j < len(batch):
                                        matched = batch[j]
                                except (ValueError, TypeError):
                                    matched = None
                            # Fallback: URL match (in case model returned a url field)
                            if matched is None and item.get("url"):
                                for c in batch:
                                    if c.get("listing_url", "") == item["url"]:
                                        matched = c
                                        break
                            if matched is not None:
                                matched["quality_score"] = score
                                matched["quality_reason"] = str(item.get("reason", ""))
                                filtered.append(matched)
                except json.JSONDecodeError:
                    # If LLM returns malformed JSON, keep all (conservative)
                    filtered.extend(batch)
            except Exception as exc:
                logger.warning("MarketSweep LLM filter error: %s", exc)
                filtered.extend(batch)  # keep all on error

        return filtered

    # ── LLM helpers ──────────────────────────────────────────────────────────

    def _build_llm(self) -> Any | None:
        """Catalog-governed when the flag is on (tier → provider layer), else the
        legacy triage client. Flag OFF → byte-identical."""
        return self._resolve_llm(self._legacy_build_llm)

    @staticmethod
    def _legacy_build_llm() -> Any | None:
        """Build the cheap LLM client for filtering/extraction via LandIntel factory."""
        try:
            from src.agentic_layer.services.landintel_llm_clients import (
                LandIntelLLMClientFactory,
            )
            return LandIntelLLMClientFactory.build_haiku_chat_llm(
                LandIntelLLMClientFactory.triage_config()
            )
        except Exception as exc:
            logger.info("MarketSweep: LLM factory unavailable (%s).", exc)
            return None

    # ── Void intersection filter ──────────────────────────────────────────────

    @staticmethod
    def _build_void_h3_set(void_polygons: list[dict[str, Any]]) -> set[str]:
        h3_set: set[str] = set()
        for vp in void_polygons:
            for cell in vp.get("h3_cells", []):
                h3_set.add(str(cell))
        return h3_set

    @staticmethod
    def _void_id_for(h3_index: str, void_polygons: list[dict[str, Any]]) -> str | None:
        for vp in void_polygons:
            if h3_index in {str(c) for c in vp.get("h3_cells", [])}:
                return vp.get("void_polygon_id")
        return None

    def _intersects_void_polygon(self, h3_index: str, void_h3_cells: set[str]) -> bool:
        if not h3_index or not void_h3_cells:
            return False
        if h3_index in void_h3_cells:
            return True
        if h3 is None:
            return False
        try:  # parent-cell match (coarser resolution 7)
            parent = h3.cell_to_parent(h3_index, 7)
            return parent in void_h3_cells
        except Exception:
            try:
                return h3.h3_to_parent(h3_index, 7) in void_h3_cells
            except Exception:
                return False

    # ── Premium deep extraction (void-intersecting only) ───────────────────────

    async def _deep_extract_premium(self, listing: dict[str, Any]) -> bool:
        """Escalate a void-intersecting listing to the premium qualify LLM to
        extract zoning / owner / restrictions. Returns True on escalation.

        Routes through the platform's LandIntel qualify client so the model and
        Claude/DeepSeek switch stay consistent. No key → no escalation (the
        listing keeps its cheap fields)."""
        if self._budget_exhausted():
            return False
        try:
            from src.agentic_layer.services.landintel_llm_clients import (
                LandIntelLLMClientFactory,
            )

            llm = LandIntelLLMClientFactory.build_haiku_chat_llm(
                LandIntelLLMClientFactory.qualify_config()
            )
        except Exception:  # noqa: BLE001
            llm = None
        if llm is None:
            return False

        await self._rate_limiter.acquire()
        # P0.3 — RLAIF wiki injection: prepend learned valuation/market principles
        wiki_prefix = ""
        try:
            from src.runtime.swarm.wiki_injection import WikiPrincipleInjector

            wiki_prefix = WikiPrincipleInjector().inject_into_prompt(
                agent="market_sweep", country="", asset_class=""
            )
        except Exception:
            pass
        system = (
            wiki_prefix
            + "You are a land-parcel data extraction specialist for the Platform LandIntel "
            "platform. Extract structured real-estate listings from property portal text. "
            "Be precise about measurements and currency. Use null when a field is not "
            "mentioned.\n\n"
            "FIELDS TO EXTRACT (return as JSON):\n"
            "- current_zoning_type: one of [industrial, residential, commercial, "
            "agricultural, mixed_use, transit_oriented, null]\n"
            "- title_type: [freehold, leasehold, BOT, null]\n"
            "- development_restrictions: short string or null\n"
            "- owner_name: legal entity or individual name or null\n"
            "- area_sqm: number (convert: 1 acre = 4,047 sqm, 1 hectare = 10,000 sqm)\n"
            "- price_per_sqm: number or null\n"
            "- total_asking_price: number or null\n"
            "- currency: ISO 4217 code or null\n"
            "- listing_url: the source URL\n\n"
            "VALIDATION RULES:\n"
            "- Flag prices > 100,000/sqm as likely errors (check for different currency unit)\n"
            "- If area is given in acres or hectares, convert to sqm before returning\n"
            "- If only total price is given, compute price_per_sqm = total_price / area_sqm\n"
            "- If the listing describes multiple parcels, extract only the primary one\n\n"
            "Return ONLY JSON. No explanation."
        )
        user = (
            f"TITLE: {listing.get('title', '')}\n"
            f"URL: {listing.get('listing_url', '')}\n"
            f"DESC: {listing.get('description', '')}"
        )
        try:
            import asyncio

            from langchain_core.messages import HumanMessage, SystemMessage

            def _call() -> str:
                resp = llm.invoke([SystemMessage(content=system), HumanMessage(content=user)])
                return getattr(resp, "content", str(resp))

            content = await self.call_with_budget(
                lambda: asyncio.to_thread(_call),
                provider="llm",
            )
            extra = self._parse_json_object(content)
            for key in (
                "current_zoning_type",
                "title_type",
                "owner_name",
                "area_sqm",
                "price_per_sqm",
            ):
                if extra.get(key) is not None and listing.get(key) in (None, ""):
                    listing[key] = extra[key]
            restrictions = extra.get("development_restrictions")
            if isinstance(restrictions, list) and restrictions:
                listing["development_restrictions"] = [str(r) for r in restrictions]
            self._charge(0.05)
            return True
        except Exception as exc:  # noqa: BLE001
            logger.warning("MarketSweep premium extraction error: %s", exc)
            return False

    # ── Deduplication ──────────────────────────────────────────────────────────

    def _deduplicate_candidates(self, candidates: list[dict[str, Any]]) -> list[dict[str, Any]]:
        seen: set[str] = set()
        unique: list[dict[str, Any]] = []
        for c in candidates:
            url = (c.get("listing_url") or "").strip().lower()
            title = (c.get("title") or "")[:50].strip().lower()
            key = hashlib.md5(f"{url}::{title}".encode()).hexdigest()[:12]
            if key not in seen:
                seen.add(key)
                unique.append(c)
        return unique

    # ── Helpers ──────────────────────────────────────────────────────────────

    @staticmethod
    def _h3_of(lat: Any, lon: Any, res: int = 9) -> str:
        if lat is None or lon is None or h3 is None:
            return ""
        try:
            return h3.latlng_to_cell(float(lat), float(lon), res)
        except Exception:
            try:
                return h3.geo_to_h3(float(lat), float(lon), res)
            except Exception:
                return ""

    @staticmethod
    def _parse_price(text: str) -> float | None:
        nums = re.findall(r"[\d,]+\.?\d*", (text or "").replace(",", ""))
        return float(nums[0]) if nums else None

    @staticmethod
    def _parse_area(text: str) -> float | None:
        t = (text or "").lower()
        nums = re.findall(r"[\d,]+\.?\d*", t.replace(",", ""))
        if not nums:
            return None
        area = float(nums[0])
        if "sqft" in t or "sq ft" in t or " sf" in t:
            return area * 0.092903
        if "acre" in t or "ekar" in t:
            return area * 4046.86
        if "hectare" in t or "hektar" in t or " ha" in t:
            return area * 10000
        return area  # assume sqm

    @staticmethod
    def _parse_json_object(raw: str) -> dict[str, Any]:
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
                    obj = json.loads(match.group())
                    return obj if isinstance(obj, dict) else {}
                except json.JSONDecodeError:
                    pass
        return {}


__all__ = ["MarketSweepAgent"]
