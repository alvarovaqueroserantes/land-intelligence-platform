"""S4 — Country-Pack Discovery Agent (ReAct bootstrap).

When an anchor lands in a country with no approved pack, this agent
runs a bounded discovery loop that drafts a candidate
`config/country_packs/_drafts/<ISO2>.yaml` file. The draft is held
until an operator approves it via `scripts/approve_country_pack.py`.

Design — same rule-based ReAct shape as the H3.B `LandIntelReActAgent`:

  - Thought → Action → Observation trace for full provenance
  - Rule-based action sequencing (NOT LLM-chosen, per the WildToolBench
    < 15% multi-tool accuracy finding)
  - Bounded to 5 actions per category × category-count
  - Every tool's output land in the draft pack's `provenance` block
    with citation + source URL

The action sequence per category:

  1. ISIC sub-tree lookup (free; grounds every subsequent query)
  2. EU Open Data search (if country is EU/EEA — high-signal source)
  3. World Bank country × indicator lookup
  4. FAOSTAT country × commodity lookup
  5. Open Data Portals — national catalogue search

After running every category through the 5-step ladder, the agent
synthesises a draft pack with:

  - `country_iso2`, `country_name`, `schema_version` (boilerplate)
  - `currency` (looked up via a small ISO map; can be edited)
  - `languages.primary` (from the geocode service or a static map)
  - `registries[]` (drawn from the open-data portal hits, marked
    `provenance: draft_from_discovery_agent`)
  - `categories.<cat>` blocks with placeholder factor blocks the
    operator MUST review before approval
  - `provenance` block at root listing every tool invocation

Reference: *ReAct* (Yao et al. 2023, arXiv:2210.03629) — Thought-
Action-Observation loop, rule-based action selection variant.
"""
from __future__ import annotations

import os
import threading
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from typing import Any

import yaml

from src.agentic_layer.agents.tools import (
    EuOpenDataTool,
    FaostatTool,
    IsicSubtreeTool,
    OpenDataPortalsTool,
    WorldBankTool,
)
from src.agentic_layer.agents.tools._base import ToolResult
from src.agentic_layer.services.country_pack import pack_path
from src.config.logger import get_logger
from src.config.settings import config

logger = get_logger("CountryPackDiscoveryAgent")


# ── Stable defaults used to seed the draft pack ───────────────────────────


# Minimal ISO-4217 currency map for the countries we expect to onboard
# first. Discovery agent extends this on demand; the CLI prompt lets
# the operator override.
_DEFAULT_CURRENCY_BY_ISO2: dict[str, str] = {
    "MY": "MYR", "ID": "IDR", "TH": "THB", "VN": "VND", "PH": "PHP",
    "SG": "SGD", "IN": "INR", "BR": "BRL", "AR": "ARS", "MX": "MXN",
    "US": "USD", "GB": "GBP", "DE": "EUR", "FR": "EUR", "ES": "EUR",
    "PT": "EUR", "IT": "EUR", "NL": "EUR", "BE": "EUR", "PL": "PLN",
    "ZA": "ZAR", "AU": "AUD", "NZ": "NZD", "CA": "CAD", "JP": "JPY",
    "KR": "KRW", "CN": "CNY", "RU": "RUB", "TR": "TRY", "AE": "AED",
    "SA": "SAR", "EG": "EGP", "NG": "NGN", "KE": "KES",
    # Cover the remaining cockpit-offered countries so any selection bootstraps
    # with the correct currency (not the USD fallback).
    "KH": "KHR", "LA": "LAK", "MM": "MMK", "BN": "BND", "TL": "USD",
    "BD": "BDT", "PK": "PKR", "LK": "LKR", "CO": "COP",
}

# Primary-language ISO-639-1 map. Discovery agent enriches this with
# `services/polyglot_sourcing._COUNTRY_LANGUAGE_HINTS` (W11 inventory).
_DEFAULT_PRIMARY_LANG_BY_ISO2: dict[str, tuple[str, str]] = {
    "MY": ("ms", "Bahasa Melayu"),
    "ID": ("id", "CountryD"),
    "TH": ("th", "CountryE"),
    "VN": ("vi", "CountryB"),
    "PH": ("en", "CountryF English"),
    "SG": ("en", "English"),
    "IN": ("hi", "Hindi"),
    "BR": ("pt", "Brazilian Portuguese"),
    "PT": ("pt", "Portuguese"),
    "AR": ("es", "Spanish"),
    "MX": ("es", "Spanish"),
    "ES": ("es", "Spanish"),
    "FR": ("fr", "French"),
    "DE": ("de", "German"),
    "IT": ("it", "Italian"),
    "NL": ("nl", "Dutch"),
    "PL": ("pl", "Polish"),
    "RU": ("ru", "Russian"),
    "TR": ("tr", "Turkish"),
    "JP": ("ja", "Japanese"),
    "KR": ("ko", "Korean"),
    "CN": ("zh", "Mandarin Chinese"),
    "US": ("en", "English"),
    "GB": ("en", "English"),
    "AU": ("en", "English"),
    "CA": ("en", "English"),
    "NZ": ("en", "English"),
    "AE": ("ar", "Arabic"),
    "SA": ("ar", "Arabic"),
    "EG": ("ar", "Arabic"),
    "NG": ("en", "English"),
    "KE": ("en", "English"),
    "ZA": ("en", "English"),
    # Remaining cockpit-offered countries.
    "KH": ("km", "Khmer"),
    "LA": ("lo", "CountryH"),
    "MM": ("my", "CountryI"),
    "BN": ("ms", "Bahasa Melayu"),
    "TL": ("pt", "Portuguese"),
    "BD": ("bn", "Bengali"),
    "PK": ("ur", "Urdu"),
    "LK": ("si", "Sinhala"),
    "CO": ("es", "Spanish"),
}


class DiscoveryAction(str, Enum):
    ISIC_LOOKUP        = "isic_lookup"
    EU_OPEN_DATA       = "eu_open_data_search"
    WORLD_BANK         = "world_bank_query"
    FAOSTAT            = "faostat_query"
    NATIONAL_PORTAL    = "open_data_portals_search"
    SYNTHESISE_PACK    = "synthesise_draft_pack"


@dataclass(frozen=True)
class DiscoveryStep:
    """One step of the ReAct trace."""
    step_no: int
    thought: str
    action: DiscoveryAction
    action_input: dict[str, Any]
    observation: dict[str, Any]


@dataclass(frozen=True)
class DiscoveryResult:
    """Full output: trace + path to the drafted pack."""
    country_iso2: str
    draft_path: Path | None
    steps: tuple[DiscoveryStep, ...] = field(default_factory=tuple)
    success: bool = False
    warnings: tuple[str, ...] = field(default_factory=tuple)


# ── Feature flag ───────────────────────────────────────────────────────────


def discovery_agent_enabled() -> bool:
    v = os.getenv("REOS_S4_DISCOVERY_AGENT", "false").strip().lower()
    return v in {"1", "true", "yes", "on"}


# ── Agent ─────────────────────────────────────────────────────────────────


class CountryPackDiscoveryAgent:
    """Bounded ReAct agent that drafts a country-pack YAML.

    Construction is cheap (tools instantiate lazily). When `fetch_impl`
    callbacks are supplied per tool, the agent works offline (tests +
    dry-run mode).

    Live runs without fetch_impls produce a draft pack populated only
    by the ISIC tool (which is pure-Python) + boilerplate from the
    defaults maps. The CLI then prompts the operator to fill in
    registries / factors that the agent couldn't auto-discover.
    """

    DEFAULT_CATEGORIES = (
        "industrial_land", "residential_land", "commercial_land",
        "agricultural_land", "mixed_development_land", "transit_oriented_land",
    )

    def __init__(
        self,
        *,
        isic_tool: IsicSubtreeTool | None = None,
        eu_tool: EuOpenDataTool | None = None,
        world_bank_tool: WorldBankTool | None = None,
        faostat_tool: FaostatTool | None = None,
        portals_tool: OpenDataPortalsTool | None = None,
    ) -> None:
        self._isic = isic_tool or IsicSubtreeTool()
        self._eu = eu_tool or EuOpenDataTool()
        self._wb = world_bank_tool or WorldBankTool()
        self._faostat = faostat_tool or FaostatTool()
        self._portals = portals_tool or OpenDataPortalsTool()

    # ── Public API ───────────────────────────────────────────────────────

    def discover(
        self,
        *,
        country_iso2: str,
        country_name: str | None = None,
        categories: tuple[str, ...] | None = None,
        country_iso3: str | None = None,
        write_draft: bool = True,
    ) -> DiscoveryResult:
        """Run the discovery loop for `country_iso2` and (optionally)
        write the draft to `config/country_packs/_drafts/<ISO2>.yaml`.
        """
        iso2 = (country_iso2 or "").upper().strip()
        if not iso2 or len(iso2) != 2:
            return DiscoveryResult(
                country_iso2=iso2, draft_path=None,
                success=False, warnings=("invalid_country_iso2",),
            )

        cats = categories or self.DEFAULT_CATEGORIES
        steps: list[DiscoveryStep] = []
        per_category_findings: dict[str, dict[str, ToolResult]] = {}

        for cat in cats:
            findings = self._discover_category(
                iso2, cat,
                country_iso3=country_iso3,
                steps=steps,
            )
            per_category_findings[cat] = findings

        # Synthesise the draft pack.
        draft = self._synthesise_pack(
            iso2,
            country_name=country_name,
            findings=per_category_findings,
        )
        steps.append(DiscoveryStep(
            step_no=len(steps) + 1,
            thought=(
                "All category-level tool runs are done. Synthesise the "
                "draft pack from the gathered observations."
            ),
            action=DiscoveryAction.SYNTHESISE_PACK,
            action_input={"country_iso2": iso2, "categories": list(cats)},
            observation={"sections_filled": list(draft.keys())},
        ))

        draft_path: Path | None = None
        if write_draft:
            draft_path = self._write_draft(iso2, draft)

        return DiscoveryResult(
            country_iso2=iso2,
            draft_path=draft_path,
            steps=tuple(steps),
            success=True,
        )

    # ── Per-category bounded loop ────────────────────────────────────────

    def _discover_category(
        self,
        iso2: str,
        category: str,
        *,
        country_iso3: str | None,
        steps: list[DiscoveryStep],
    ) -> dict[str, ToolResult]:
        """Run the 5-step ladder for one category."""
        findings: dict[str, ToolResult] = {}

        # Step 1 — ISIC ground-truth.
        isic_result = self._isic.lookup(internal_category=category)
        steps.append(DiscoveryStep(
            step_no=len(steps) + 1,
            thought=(
                f"Resolve the ISIC Rev. 4 sub-tree for `{category}` so "
                "every downstream tool can use it as a query anchor."
            ),
            action=DiscoveryAction.ISIC_LOOKUP,
            action_input={"internal_category": category},
            observation={"status": isic_result.fetch_status, "isic_code": isic_result.payload.get("primary_isic_code")},
        ))
        findings["isic"] = isic_result

        # Land asset classes may have no entry in the (commodity-era) ISIC
        # taxonomy, so an ISIC miss is expected and non-fatal: fall back to
        # the asset-class keyword seeds and keep probing the open-data
        # ladder rather than hard-stopping.
        isic_label = str(isic_result.payload.get("label") or "")
        keywords = self._build_keywords(category, isic_label)

        # Step 2 — EU Open Data (skip non-members).
        if EuOpenDataTool.is_eligible(iso2):
            eu_result = self._eu.lookup(
                country_iso2=iso2, keywords=keywords, top_k=10,
            )
            steps.append(DiscoveryStep(
                step_no=len(steps) + 1,
                thought=(
                    f"{iso2} is an EU/EEA member — the consolidated "
                    "`data.europa.eu` catalogue is the highest-signal source."
                ),
                action=DiscoveryAction.EU_OPEN_DATA,
                action_input={"country_iso2": iso2, "keywords": keywords},
                observation={"status": eu_result.fetch_status},
            ))
            findings["eu_open_data"] = eu_result

        # Step 3 — World Bank.
        wb_result = self._wb.lookup(
            country_iso2=iso2, internal_category=category,
        )
        steps.append(DiscoveryStep(
            step_no=len(steps) + 1,
            thought=(
                f"Pull country × indicator scale anchor from World Bank for `{category}`."
            ),
            action=DiscoveryAction.WORLD_BANK,
            action_input={"country_iso2": iso2, "category": category},
            observation={"status": wb_result.fetch_status},
        ))
        findings["world_bank"] = wb_result

        # Step 4 — FAOSTAT (needs ISO-3).
        if country_iso3:
            faostat_result = self._faostat.lookup(
                country_iso3=country_iso3, internal_category=category,
            )
            steps.append(DiscoveryStep(
                step_no=len(steps) + 1,
                thought=(
                    f"FAOSTAT carries production statistics for {category}; "
                    "feeds the default operator-proxy block."
                ),
                action=DiscoveryAction.FAOSTAT,
                action_input={"country_iso3": country_iso3, "category": category},
                observation={"status": faostat_result.fetch_status},
            ))
            findings["faostat"] = faostat_result

        # Step 5 — National open-data portal.
        portal_result = self._portals.lookup(
            country_iso2=iso2, keywords=keywords, top_k=5,
        )
        steps.append(DiscoveryStep(
            step_no=len(steps) + 1,
            thought=(
                f"Search the national portal for registries / datasets that "
                f"match `{category}`."
            ),
            action=DiscoveryAction.NATIONAL_PORTAL,
            action_input={"country_iso2": iso2, "keywords": keywords},
            observation={"status": portal_result.fetch_status},
        ))
        findings["portals"] = portal_result

        return findings

    # ── Pack synthesis ──────────────────────────────────────────────────

    def _build_keywords(self, category: str, isic_label: str) -> list[str]:
        keywords = [isic_label]
        # Asset-class seed keywords used to query the open-data portals /
        # World Bank for land, valuation and planning datasets. The
        # discovery agent could eventually pull these from the multilingual
        # synonym YAML; for now the static list covers the six canonical
        # land asset classes.
        category_keywords = {
            "industrial_land":        ["industrial land", "industrial estate",
                                       "logistics park", "warehouse land"],
            "residential_land":       ["residential land", "housing development",
                                       "residential plot", "township land"],
            "commercial_land":        ["commercial land", "retail land",
                                       "office development", "commercial plot"],
            "agricultural_land":      ["agricultural land", "farmland",
                                       "plantation land", "estate land"],
            "mixed_development_land": ["mixed development", "mixed-use land",
                                       "integrated development"],
            "transit_oriented_land":  ["transit-oriented development", "TOD",
                                       "station precinct", "transit land"],
        }
        keywords.extend(category_keywords.get(category, []))
        # De-dup while preserving order.
        seen = set()
        out = []
        for k in keywords:
            kc = k.strip()
            if kc and kc.lower() not in seen:
                out.append(kc)
                seen.add(kc.lower())
        return out

    def _synthesise_pack(
        self,
        iso2: str,
        *,
        country_name: str | None,
        findings: dict[str, dict[str, ToolResult]],
    ) -> dict[str, Any]:
        """Build the draft YAML structure from accumulated findings."""
        currency_iso = _DEFAULT_CURRENCY_BY_ISO2.get(iso2, "USD")
        primary_code, primary_name = _DEFAULT_PRIMARY_LANG_BY_ISO2.get(
            iso2, ("en", "English"),
        )

        # Registries: empty by default — the agent surfaces the
        # discovered datasets in the provenance block; the human
        # promotes them to `registries[]` during CLI approval.
        registries: list[dict[str, Any]] = []

        # Per-category blocks.
        categories_block: dict[str, dict[str, Any]] = {}
        for cat, cat_findings in findings.items():
            isic_payload = (
                cat_findings.get("isic", _empty_tool_result()).payload
                if "isic" in cat_findings else {}
            )
            categories_block[cat] = {
                "isic": isic_payload.get("primary_isic_code"),
                "_isic_label": isic_payload.get("label"),
                "valuation_factors": {
                    "_TODO": "Discovery agent left placeholder; operator review required",
                },
                "default_operator_proxy": {
                    "_TODO": "Pull from national-portal / World-Bank observations below",
                },
                "price_bounds": {
                    "gdv_min": 0,
                    "gdv_max": 1_000_000_000,
                    "rationale": (
                        "Wide placeholder GDV band (local currency) — "
                        "operator narrows gdv_min / gdv_max on review"
                    ),
                },
            }

        provenance_block: dict[str, Any] = {
            "drafted_by": "country_pack_discovery_agent",
            "drafted_at_utc": datetime.now(timezone.utc).isoformat(),
            "agent_version": "S4.5-2026-05-26",
            "sources": [],
        }
        for cat, cat_findings in findings.items():
            for tool_name, tool_result in cat_findings.items():
                source = {
                    "category": cat,
                    "tool": tool_result.tool_id,
                    "query": tool_result.query,
                    "fetch_status": tool_result.fetch_status,
                    "citations": list(tool_result.citations),
                }
                if tool_result.error:
                    source["error"] = tool_result.error
                # Surface a compact preview of the payload so the CLI
                # reviewer can decide whether to promote.
                if tool_result.payload:
                    source["payload_preview"] = _preview_payload(tool_result.payload)
                provenance_block["sources"].append(source)

        draft: dict[str, Any] = {
            "schema_version": "1.0.0",
            "country_iso2":   iso2,
            "country_name":   country_name or iso2,
            "currency": {
                "iso": currency_iso,
                "eur_local_exchange_rate": 1.0,
                "_TODO": "Update with current FX rate",
            },
            "border_pairs": [],
            "languages": {
                "primary":   {"code": primary_code, "name": primary_name},
                "secondary": [],
            },
            "registries": registries,
            "categories": categories_block,
            "_provenance": provenance_block,
        }
        return draft

    def _write_draft(self, iso2: str, draft: dict[str, Any]) -> Path:
        path = pack_path(iso2, in_drafts=True)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            yaml.safe_dump(draft, sort_keys=False, allow_unicode=True),
            encoding="utf-8",
        )
        return path


def _preview_payload(payload: dict[str, Any], *, max_keys: int = 5) -> dict[str, Any]:
    """Tiny preview for the provenance block — keeps the YAML small."""
    items = list(payload.items())[:max_keys]
    out = {}
    for k, v in items:
        if isinstance(v, (str, int, float, bool)) or v is None:
            out[k] = v
        else:
            out[k] = f"<{type(v).__name__}>"
    return out


def _empty_tool_result() -> ToolResult:
    return ToolResult(tool_id="empty", query="", payload={}, fetch_status="no_match")


# ── Singleton ──────────────────────────────────────────────────────────────


_singleton: CountryPackDiscoveryAgent | None = None
_singleton_lock = threading.Lock()


def get_country_pack_discovery_agent() -> CountryPackDiscoveryAgent:
    global _singleton
    if _singleton is None:
        with _singleton_lock:
            if _singleton is None:
                _singleton = CountryPackDiscoveryAgent()
    return _singleton


def reset_country_pack_discovery_agent_singleton() -> None:
    global _singleton
    with _singleton_lock:
        _singleton = None
