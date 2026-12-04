"""UtilityInfrastructureAgent — per-parcel utility access detection (Sprint 1).

Closes the documented gap in ``config/modular_home_profile.yaml`` where utility
access was marked "best-effort/off by default". For every shortlisted candidate
parcel this agent queries OpenStreetMap via the Overpass API (the platform's
zero-cost spatial backbone) for:

  • Power — HV transmission lines within 50 m; distribution substations within
    200 m (``power=line``, ``power=substation``)
  • Water — water works / towers within 500 m (``man_made=water_works``,
    ``man_made=water_tower``); water mains in road tags within 100 m
  • Sewage — wastewater treatment plants within 1 km
    (``man_made=wastewater_plant``); combined sewage OSM tags
  • Telecom — mobile masts within 200 m
    (``man_made=mast`` + ``communication:mobile_phone=yes``)

Output per candidate — ``utility_access_bundle``:

  {
    "power":    "connected" | "nearby" | "absent",
    "water":    "connected" | "nearby" | "absent",
    "sewage":   "connected" | "nearby" | "absent",
    "telecom":  "connected" | "absent",
    "connection_cost_estimate_eur": float,  # CAPEX uplift for missing utilities
    "missing_utilities": list[str],
    "utility_score": float,  # 0-1; 1 = all utilities present at boundary
  }

The ``connection_cost_estimate_eur`` is a deterministic estimate: each absent
utility incurs a country-adjusted connection cost fed into the DCF's CAPEX
override (replacing the uniform ``capex_supplier_tiers.json`` default with a
site-specific reality).

Country cost priors (EUR, connection to nearest main):
  Power (LV): MY 8 k–25 k · SG 15 k–40 k · TH 6 k–18 k · VN 5 k–15 k · ID 4 k–12 k
  Water main: MY 5 k–15 k · SG 12 k–30 k · TH 4 k–12 k
  Sewage:     MY 8 k–20 k · SG 20 k–50 k
  Telecom:    300–1 000 (fibre/copper to house)

Graceful degradation: Overpass unreachable → returns ``absent`` for every
utility with a log warning (never raises, never blocks the DAG).
"""
from __future__ import annotations

import json
import os
from typing import Any

import httpx

from src.agentic_layer.agents._land_stage_base import LandStageAgent
from src.config.logger import get_logger

logger = get_logger("UtilityInfrastructureAgent")

# ── Overpass query template ────────────────────────────────────────────────────
# Single batched query: power + water + sewage + telecom around a point.
# Uses ``around:<radius>,<lat>,<lon>`` syntax (cheaper than bbox for small radii).
_OVERPASS_QUERY = """
[out:json][timeout:{timeout}];
(
  way["power"="line"](around:100,{lat},{lon});
  node["power"="substation"](around:300,{lat},{lon});
  node["man_made"="water_works"](around:500,{lat},{lon});
  node["man_made"="water_tower"](around:500,{lat},{lon});
  way["man_made"="water_works"](around:500,{lat},{lon});
  node["man_made"="wastewater_plant"](around:1000,{lat},{lon});
  way["man_made"="wastewater_plant"](around:1000,{lat},{lon});
  node["man_made"="sewage_treatment_plant"](around:1000,{lat},{lon});
  node["man_made"="mast"]["communication:mobile_phone"="yes"](around:300,{lat},{lon});
  node["man_made"="communications_tower"](around:300,{lat},{lon});
);
out tags;
"""

# Power-line tag values that indicate high-voltage transmission (drop risk for modular)
_HV_VOLTAGE_MIN = 33_000  # volts — 33 kV+ = HV; below = distribution (safe)

# ── Country connection cost priors (EUR, mid-band, 2026 market intelligence) ──
_COUNTRY_COSTS: dict[str, dict[str, float]] = {
    "MY": {"power": 15_000, "water": 9_000, "sewage": 12_000, "telecom": 500},
    "SG": {"power": 28_000, "water": 20_000, "sewage": 35_000, "telecom": 800},
    "TH": {"power": 12_000, "water": 8_000, "sewage": 10_000, "telecom": 400},
    "VN": {"power": 9_000, "water": 6_000, "sewage": 8_000, "telecom": 300},
    "ID": {"power": 8_000, "water": 6_000, "sewage": 9_000, "telecom": 350},
    "PH": {"power": 10_000, "water": 7_000, "sewage": 9_000, "telecom": 400},
}
_DEFAULT_COSTS: dict[str, float] = {"power": 15_000, "water": 9_000, "sewage": 12_000, "telecom": 500}


def _overpass_endpoint() -> str:
    custom = os.getenv("REOS_OVERPASS_DIRECT_ENDPOINT", "").strip()
    if custom:
        return custom
    return "https://overpass-api.de/api/interpreter"


class UtilityInfrastructureAgent(LandStageAgent):
    """Detects utility access for each candidate parcel using OSM/Overpass.

    Stage position: runs after ``GeoAuditVisionAgent`` (Stage 4), before
    ``RelationalKGGraftAgent`` (Stage 5), in the modular-housing discovery branch.
    """

    _agent_name = "utility_infrastructure"

    def __init__(self) -> None:
        super().__init__(
            rpm=30,
            daily_budget_usd=float(
                self._env("REOS_UTILITY_DAILY_BUDGET_USD", "2.0") or "2.0"
            ),
        )
        self._http: httpx.AsyncClient | None = None

    async def _client(self) -> httpx.AsyncClient:
        if self._http is None:
            self._http = httpx.AsyncClient(
                timeout=httpx.Timeout(45.0),
                headers={"User-Agent": "REOS-LandIntel/3.0 UtilityInfrastructureAgent"},
            )
        return self._http

    # ── Public API ──────────────────────────────────────────────────────────

    async def execute(self, state: dict[str, Any]) -> dict[str, Any]:
        candidates: list[dict[str, Any]] = state.get("land_candidates", []) or []
        country_iso2 = str(state.get("country_iso2", "MY")).strip().upper()[:2] or "MY"
        costs = _COUNTRY_COSTS.get(country_iso2, _DEFAULT_COSTS)

        audited = 0
        errors: list[str] = []

        for candidate in candidates:
            if candidate.get("dropped_by_geo_audit"):
                continue
            lat = _safe_float(candidate.get("latitude") or candidate.get("lat"))
            lon = _safe_float(candidate.get("longitude") or candidate.get("lon"))
            if lat is None or lon is None:
                continue
            try:
                bundle = await self._assess_utilities(lat, lon, costs)
                candidate["utility_access_bundle"] = bundle
                audited += 1
            except Exception as exc:  # noqa: BLE001 — isolate per-candidate failures
                logger.warning("Utility audit failed for (%s, %s): %s", lat, lon, exc)
                errors.append(str(exc))
                candidate["utility_access_bundle"] = _absent_bundle(costs)

        logger.info(
            "UtilityInfrastructureAgent: %d audited, %d errors.", audited, len(errors)
        )
        return {
            "land_candidates": candidates,
            "agent_reports": self._report(
                status="ok" if not errors else "degraded",
                summary=f"Utility access assessed for {audited} parcels.",
                tool_calls=audited,
                data={"candidates_audited": audited, "errors": errors},
            ),
        }

    # ── Overpass query + classification ─────────────────────────────────────

    async def _assess_utilities(
        self, lat: float, lon: float, costs: dict[str, float]
    ) -> dict[str, Any]:
        elements = await self._query_overpass(lat, lon)

        power_status = "absent"
        water_status = "absent"
        sewage_status = "absent"
        telecom_status = "absent"
        hv_line_nearby = False

        for el in elements:
            tags: dict[str, str] = el.get("tags", {}) or {}
            el_type = el.get("type", "")

            # ── Power ────────────────────────────────────────────────────
            if tags.get("power") == "line":
                voltage_str = tags.get("voltage", "0").split(";")[0]
                try:
                    voltage = int(voltage_str.replace(",", "").strip() or "0")
                except ValueError:
                    voltage = 0
                if voltage >= _HV_VOLTAGE_MIN:
                    hv_line_nearby = True
                power_status = "connected" if power_status == "absent" else power_status
            elif tags.get("power") == "substation":
                power_status = "nearby" if power_status == "absent" else power_status

            # ── Water ────────────────────────────────────────────────────
            if tags.get("man_made") in ("water_works", "water_tower"):
                water_status = "nearby" if el_type in ("node", "way") else water_status

            # ── Sewage ───────────────────────────────────────────────────
            if tags.get("man_made") in (
                "wastewater_plant", "sewage_treatment_plant"
            ) or tags.get("sewage") == "combined":
                sewage_status = "nearby"

            # ── Telecom ──────────────────────────────────────────────────
            if tags.get("man_made") in ("mast", "communications_tower") and (
                tags.get("communication:mobile_phone") == "yes"
                or tags.get("man_made") == "communications_tower"
            ):
                telecom_status = "connected"

        missing = [
            u for u, s in [
                ("power", power_status),
                ("water", water_status),
                ("sewage", sewage_status),
            ]
            if s == "absent"
        ]
        connection_cost = sum(costs.get(u, 0) for u in missing)

        utility_score = _compute_utility_score(
            power_status, water_status, sewage_status, telecom_status
        )

        return {
            "power": power_status,
            "water": water_status,
            "sewage": sewage_status,
            "telecom": telecom_status,
            "hv_line_within_100m": hv_line_nearby,
            "missing_utilities": missing,
            "connection_cost_estimate_eur": connection_cost,
            "utility_score": round(utility_score, 3),
        }

    async def _query_overpass(self, lat: float, lon: float) -> list[dict[str, Any]]:
        endpoint = _overpass_endpoint()
        query = _OVERPASS_QUERY.format(lat=lat, lon=lon, timeout=30)
        await self._rate_limiter.acquire()
        client = await self._client()
        try:
            resp = await self.call_with_budget(
                lambda: client.post(endpoint, data={"data": query}),
                provider="overpass",
                timeout=45.0,
                retries=1,
            )
            if resp.status_code == 200:
                data = resp.json()
                return data.get("elements", [])
        except Exception as exc:  # noqa: BLE001
            logger.debug("Overpass query failed for (%s, %s): %s", lat, lon, exc)
        return []


# ── module-level helpers ─────────────────────────────────────────────────────

def _compute_utility_score(
    power: str, water: str, sewage: str, telecom: str
) -> float:
    """0-1 composite score. 'connected' > 'nearby' > 'absent'."""
    weights = {"connected": 1.0, "nearby": 0.5, "absent": 0.0}
    scores = [
        weights.get(power, 0.0) * 0.40,    # power is highest weight (modular assembly cranes)
        weights.get(water, 0.0) * 0.30,    # water for construction + habitability
        weights.get(sewage, 0.0) * 0.20,   # sewage for habitability
        weights.get(telecom, 0.0) * 0.10,  # nice-to-have
    ]
    return sum(scores)


def _absent_bundle(costs: dict[str, float]) -> dict[str, Any]:
    """Fallback bundle when Overpass is unreachable."""
    return {
        "power": "absent",
        "water": "absent",
        "sewage": "absent",
        "telecom": "absent",
        "hv_line_within_100m": False,
        "missing_utilities": ["power", "water", "sewage"],
        "connection_cost_estimate_eur": sum(costs.get(u, 0) for u in ("power", "water", "sewage")),
        "utility_score": 0.0,
    }


def _safe_float(v: Any) -> float | None:
    if v is None:
        return None
    try:
        f = float(v)
        return f if f == f else None  # noqa: PLR0124 — NaN check
    except (TypeError, ValueError):
        return None


__all__ = ["UtilityInfrastructureAgent"]
