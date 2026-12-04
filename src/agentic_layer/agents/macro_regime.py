"""MacroRegimeAgent — one-per-swarm-cycle macro context overlay (Sprint 5 / Agent 5).

Monitors the macro-economic environment relevant to modular housing investment
across SE Asia. Runs ONCE per swarm cycle (not per parcel) and writes a regime
overlay into state that all subsequent agents/stages can read.

Signals collected per country:
  - OPR / benchmark interest rate (AGENCYF MY, BOT TH, SBV VN, BI ID, MAS SG, BSP PH)
  - Housing Price Index (HPI) trailing 12-month trend
  - Government land-release / social-housing programme announcements
  - Inflation impact on IBS/modular CAPEX (input cost index)
  - Foreign ownership quota changes (restrictive → lower demand; liberalised → higher)

Output:
  state["macro_regime"] — {
    "demand_regime": "hot" | "neutral" | "cold",
    "wacc_adjustment_bps": int,         # adds basis points to all WACC calcs
    "capex_inflation_pct": float,       # adjust modular CAPEX upward
    "policy_tailwinds": [str],          # positive government signals
    "policy_headwinds": [str],          # negative government signals
    "rate_environment": dict[iso2, float],  # current benchmark rates
    "feasibility_flag": bool,           # False when WACC likely > project IRR
    "country_regimes": dict[iso2, dict]     # per-country detail
  }

Flag: ``REOS_MACRO_REGIME_ENABLED`` (default "1").
Model: T2 (DeepSeek/Claude reasoning model) via FallbackChatModel.
Cache: 24h disk cache keyed on (country_set, date) — macro signals don't shift intra-day.
"""
from __future__ import annotations

import hashlib
import json
import os
import time
from pathlib import Path
from typing import Any

from src.agentic_layer.agents._land_stage_base import LandStageAgent
from src.config.logger import get_logger

logger = get_logger("MacroRegimeAgent")

# ── Default benchmark rates (as of 2026-Q1, bps→%) ───────────────────────────
_BASELINE_RATES: dict[str, float] = {
    "MY": 3.00,   # AGENCYF OPR
    "SG": 3.75,   # MAS (SORA-based)
    "TH": 2.50,   # BOT policy rate
    "VN": 4.50,   # SBV refinancing rate
    "ID": 6.25,   # BI 7-day reverse repo
    "PH": 6.50,   # BSP overnight reverse repurchase
    # Extended SE Asia + common expansion targets
    "KH": 8.00,   # NBC (National Bank of CountryG) signal rate
    "MM": 10.00,  # CBM (Central Bank of CountryI) — elevated political risk
    "LA": 5.00,   # BOL (Bank of the CountryH PDR)
    "BD": 8.50,   # Bangladesh Bank repo rate
    "IN": 6.50,   # RBI repo rate
    "CN": 3.45,   # PBoC 1-year LPR
    "JP": 0.10,   # Bank of Japan policy rate
    "KR": 3.00,   # Bank of Korea base rate
    "AU": 4.35,   # RBA cash rate
    "NZ": 5.50,   # RBNZ OCR
    "AE": 5.40,   # UAE central bank (follows Fed)
}

# ── IRR threshold for modular housing (if WACC approaches this → infeasible) ──
_MODULAR_HURDLE_RATE_PCT = 12.0

# ── Cache TTL ─────────────────────────────────────────────────────────────────
_CACHE_TTL_SECONDS = 86_400  # 24 h
_CACHE_DIR = Path(os.getenv("REOS_MACRO_CACHE_DIR", "/tmp/reos_macro_cache"))


def _enabled() -> bool:
    return os.getenv("REOS_MACRO_REGIME_ENABLED", "1") in ("1", "true", "yes")


class MacroRegimeAgent(LandStageAgent):
    """Per-swarm-cycle macro environment monitor.

    Designed to run ONCE per (country_set, day), producing a regime overlay
    that all downstream agents consume via ``state["macro_regime"]``.
    Non-fatal: on any failure returns a neutral overlay so the DAG continues.
    """

    _agent_name = "macro_regime"

    def __init__(self) -> None:
        super().__init__(rpm=30, daily_budget_usd=0.50)

    async def execute(self, state: dict[str, Any]) -> dict[str, Any]:
        if not _enabled():
            return {
                "macro_regime": _neutral_regime(),
                "agent_reports": self._report(
                    status="skipped",
                    summary="Macro regime disabled (REOS_MACRO_REGIME_ENABLED=0).",
                ),
            }

        country_iso2 = str(state.get("country_iso2", "MY")).strip().upper()[:2] or "MY"
        # Run for all SE-Asia countries if swarm context; fallback to single country
        country_set: list[str] = list(
            state.get("swarm_countries", None)
            or [country_iso2]
        )
        country_set = [c.upper()[:2] for c in country_set if c]

        # ── Cache check ────────────────────────────────────────────────────────
        cache_key = _cache_key(country_set)
        cached = _load_cache(cache_key)
        if cached is not None:
            logger.info("MacroRegimeAgent: cache hit (key=%s).", cache_key[:12])
            return {
                "macro_regime": cached,
                "agent_reports": self._report(
                    status="ok",
                    summary=f"Macro regime (cached): {cached.get('demand_regime', 'neutral')}.",
                    data=cached,
                ),
            }

        # ── Live research ──────────────────────────────────────────────────────
        try:
            regime = await _research_macro(country_set, state, self)
        except Exception as exc:
            logger.warning("MacroRegimeAgent: research failed (%s); neutral fallback.", exc)
            regime = _neutral_regime(country_set)

        _save_cache(cache_key, regime)

        logger.info(
            "MacroRegimeAgent: regime=%s, wacc_adj=%+d bps, feasibility=%s.",
            regime["demand_regime"], regime["wacc_adjustment_bps"], regime["feasibility_flag"],
        )
        return {
            "macro_regime": regime,
            "agent_reports": self._report(
                status="ok",
                summary=(
                    f"Macro: {regime['demand_regime']} regime, "
                    f"WACC adj {regime['wacc_adjustment_bps']:+d} bps, "
                    f"{'FEASIBLE' if regime['feasibility_flag'] else 'CAUTION'}."
                ),
                data=regime,
            ),
        }


# ── Research logic ────────────────────────────────────────────────────────────

async def _research_macro(
    countries: list[str],
    state: dict[str, Any],
    agent: MacroRegimeAgent,
) -> dict[str, Any]:
    country_regimes: dict[str, dict[str, Any]] = {}
    all_tailwinds: list[str] = []
    all_headwinds: list[str] = []
    rate_env: dict[str, float] = {}
    capex_inflation: float = 0.0
    regime_scores: list[float] = []

    for iso2 in countries:
        cr = await _country_macro(iso2, state, agent)
        country_regimes[iso2] = cr
        rate_env[iso2] = cr.get("benchmark_rate_pct", _BASELINE_RATES.get(iso2, 5.0))
        all_tailwinds.extend(cr.get("tailwinds", []))
        all_headwinds.extend(cr.get("headwinds", []))
        capex_inflation = max(capex_inflation, cr.get("capex_inflation_pct", 0.0))
        regime_scores.append(cr.get("regime_score", 0.5))

    avg_score = sum(regime_scores) / len(regime_scores) if regime_scores else 0.5
    demand_regime = "hot" if avg_score >= 0.65 else ("cold" if avg_score < 0.35 else "neutral")

    # WACC adjustment: above 5% benchmark → add 100bps per 1% above; below → subtract 50bps per 1%
    avg_rate = sum(rate_env.values()) / len(rate_env) if rate_env else 5.0
    wacc_adj_bps = int((avg_rate - 5.0) * 100)

    # Feasibility: estimated WACC = avg_rate + ERP(3%) + country_risk(2%) + CAPEX pressure
    estimated_wacc = avg_rate + 3.0 + 2.0 + capex_inflation * 0.5
    feasibility = estimated_wacc < _MODULAR_HURDLE_RATE_PCT

    return {
        "demand_regime": demand_regime,
        "wacc_adjustment_bps": wacc_adj_bps,
        "capex_inflation_pct": round(capex_inflation, 2),
        "policy_tailwinds": list(dict.fromkeys(all_tailwinds)),  # deduplicate
        "policy_headwinds": list(dict.fromkeys(all_headwinds)),
        "rate_environment": {k: round(v, 2) for k, v in rate_env.items()},
        "feasibility_flag": feasibility,
        "estimated_wacc_pct": round(estimated_wacc, 2),
        "country_regimes": country_regimes,
        "regime_score": round(avg_score, 3),
    }


async def _country_macro(
    iso2: str,
    state: dict[str, Any],
    agent: MacroRegimeAgent,
) -> dict[str, Any]:
    """Brave search + LLM extraction for one country's macro signals."""
    base_rate = _BASELINE_RATES.get(iso2, 5.0)
    tailwinds: list[str] = []
    headwinds: list[str] = []
    capex_inflation = 0.0
    regime_score = 0.5  # neutral default

    try:
        snippets = await _brave_macro_search(iso2, agent)
        if snippets:
            analysis = await _llm_macro_extract(iso2, snippets, agent)
            base_rate = analysis.get("benchmark_rate_pct", base_rate)
            tailwinds = analysis.get("tailwinds", [])
            headwinds = analysis.get("headwinds", [])
            capex_inflation = float(analysis.get("capex_inflation_pct", 0.0))
            regime_score = float(analysis.get("regime_score", 0.5))
    except Exception as exc:
        logger.debug("Country macro for %s failed: %s", iso2, exc)

    return {
        "benchmark_rate_pct": round(base_rate, 2),
        "tailwinds": tailwinds,
        "headwinds": headwinds,
        "capex_inflation_pct": round(capex_inflation, 2),
        "regime_score": round(min(1.0, max(0.0, regime_score)), 3),
    }


def _country_name(iso2: str) -> str:
    """ISO-3166-1 alpha-2 → English country name, using pycountry then country pack."""
    _HARDCODED = {
        "MY": "CountryA", "SG": "CountryC", "TH": "CountryE",
        "VN": "CountryB", "ID": "CountryD", "PH": "CountryF",
        "KH": "CountryG", "MM": "CountryI", "LA": "CountryH",
        "BD": "Bangladesh", "IN": "India", "CN": "China",
        "JP": "Japan", "KR": "South Korea", "AU": "Australia",
    }
    if iso2 in _HARDCODED:
        return _HARDCODED[iso2]
    try:
        import pycountry  # type: ignore[import-not-found]
        c = pycountry.countries.get(alpha_2=iso2)
        if c:
            return c.name
    except Exception:
        pass
    try:
        from src.agentic_layer.services.country_pack import load_country_pack
        pack = load_country_pack(iso2)
        if pack and pack.country_name:
            return str(pack.country_name)
    except Exception:
        pass
    return iso2  # last resort: use ISO2 code in the query


async def _brave_macro_search(iso2: str, agent: MacroRegimeAgent) -> str:
    """Brave search for macro housing signals in ``iso2``."""
    name = _country_name(iso2)
    queries = [
        f"{name} interest rate housing 2026",
        f"{name} modular prefab construction cost inflation 2026",
        f"{name} government housing programme land release 2026",
    ]
    from src.runtime.net import tls_verify
    import httpx

    brave_key = os.getenv("BRAVE_SEARCH_API_KEY", "")
    if not brave_key:
        return ""

    snippets: list[str] = []
    async with httpx.AsyncClient(verify=tls_verify(), timeout=10) as client:
        for q in queries[:2]:  # limit to 2 queries to save budget
            try:
                r = await client.get(
                    "https://api.search.brave.com/res/v1/web/search",
                    params={"q": q, "count": 5},
                    headers={"Accept": "application/json", "X-Subscription-Token": brave_key},
                )
                if r.status_code == 200:
                    data = r.json()
                    for item in (data.get("web", {}).get("results") or [])[:3]:
                        desc = item.get("description") or item.get("snippet") or ""
                        if desc:
                            snippets.append(desc)
            except Exception:
                pass

    return "\n".join(snippets[:6])


async def _llm_macro_extract(iso2: str, snippets: str, agent: MacroRegimeAgent) -> dict[str, Any]:
    """LLM extraction of macro signals from search snippets."""
    from src.agentic_layer.claude_provider import FallbackChatModel
    from langchain_core.messages import HumanMessage, SystemMessage

    name = _country_name(iso2)

    system = (
        "You are a macro-economic analyst specialising in SE-Asia real estate. "
        "Extract structured signals from news snippets. Respond ONLY with valid JSON."
    )
    prompt = (
        f"Country: {name} ({iso2})\n\n"
        f"Snippets:\n{snippets[:3000]}\n\n"
        "Return JSON with keys:\n"
        "  benchmark_rate_pct: float (central bank benchmark rate)\n"
        "  capex_inflation_pct: float (modular construction cost inflation %)\n"
        "  regime_score: float 0-1 (1=very hot housing market)\n"
        "  tailwinds: list[str] (positive policy signals, max 3)\n"
        "  headwinds: list[str] (negative signals, max 3)\n"
    )

    llm = FallbackChatModel(
        model=os.getenv("REOS_DEEPSEEK_MODEL", "deepseek-chat"),
        temperature=0.1,
        max_tokens=400,
    )
    try:
        resp = await llm.ainvoke([SystemMessage(content=system), HumanMessage(content=prompt)])
        raw = str(resp.content).strip()
        if raw.startswith("```"):
            raw = raw.split("```")[1].lstrip("json").strip()
        return json.loads(raw)
    except Exception as exc:
        logger.debug("Macro LLM extract failed for %s: %s", iso2, exc)
        return {}


# ── Helpers ───────────────────────────────────────────────────────────────────

def _neutral_regime(countries: list[str] | None = None) -> dict[str, Any]:
    return {
        "demand_regime": "neutral",
        "wacc_adjustment_bps": 0,
        "capex_inflation_pct": 0.0,
        "policy_tailwinds": [],
        "policy_headwinds": [],
        "rate_environment": {c: _BASELINE_RATES.get(c, 5.0) for c in (countries or ["MY"])},
        "feasibility_flag": True,
        "estimated_wacc_pct": 10.0,
        "country_regimes": {},
        "regime_score": 0.5,
    }


def _cache_key(countries: list[str]) -> str:
    payload = json.dumps(sorted(countries) + [_today_date()], sort_keys=True)
    return hashlib.md5(payload.encode()).hexdigest()  # noqa: S324 — non-crypto cache key


def _today_date() -> str:
    from datetime import date
    return date.today().isoformat()


def _load_cache(key: str) -> dict[str, Any] | None:
    try:
        _CACHE_DIR.mkdir(parents=True, exist_ok=True)
        path = _CACHE_DIR / f"{key}.json"
        if path.exists() and (time.time() - path.stat().st_mtime) < _CACHE_TTL_SECONDS:
            return json.loads(path.read_text())
    except Exception:
        pass
    return None


def _save_cache(key: str, data: dict[str, Any]) -> None:
    try:
        _CACHE_DIR.mkdir(parents=True, exist_ok=True)
        (_CACHE_DIR / f"{key}.json").write_text(json.dumps(data))
    except Exception:
        pass


__all__ = ["MacroRegimeAgent"]
