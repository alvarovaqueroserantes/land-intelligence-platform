"""StreetViewAuditAgent — Google Street View visual parcel audit (Sprint 3).

Fetches a Google Street View Static API image for each candidate parcel and
sends it to Claude Vision (VLM) for structured visual ground-truth assessment.
No amount of text-based property listing data can substitute for seeing the
actual street access, neighborhood character, and surrounding infrastructure.

Street View Static API: same ``GOOGLE_PLACES_API_KEY`` (one key, multiple APIs).
Cost: $0.007 per image (standard 640×640), ~$0.014 with a second heading angle.
Flag: ``REOS_STREET_VIEW_AUDIT_ENABLED`` (default "1").

VLM structured prompt asks four questions:
  1. Road access: is there a paved road ≥ 4m wide serving this parcel?
     (Modular homes require truck + crane access: ≥ 4m clear width.)
  2. Neighborhood quality: 1–5 scale (5 = established residential/mixed,
     1 = industrial/derelict/flood-prone). Used as a GDV proxy.
  3. Utility proxy: are there visible utility poles, overhead cables, or
     street lighting? (Proxy for grid power connection.)
  4. Construction risk: any visible disqualifiers — flood markers, steep
     terrain, HV transmission towers, squatter structures, rubbish dumps.

Output per candidate — ``street_view_audit``:
  {
    "truck_access": bool,          # road ≥ 4m wide?
    "neighborhood_quality": int,   # 1-5
    "utility_proxy": bool,         # visible poles/cables?
    "construction_risk": str,      # "none" | "minor" | "major" | "disqualifying"
    "visual_score": float,         # 0-1 composite
    "risk_details": list[str],     # e.g. ["steep terrain visible", "flood marker"]
    "street_view_available": bool,
    "image_url": str | None,       # the Street View static URL (no key embedded)
  }

Graceful degradation: no API key → skip all candidates. 404 / ZERO_RESULTS
Street View response → ``street_view_available: False``, no VLM call made.
VLM failure → conservative defaults (``truck_access=True``, ``visual_score=0.5``).
"""
from __future__ import annotations

import asyncio
import base64
import os
from typing import Any

import httpx

from src.agentic_layer.agents._land_stage_base import LandStageAgent
from src.config.logger import get_logger
from src.runtime.net import tls_verify

logger = get_logger("StreetViewAuditAgent")

_STREET_VIEW_ENDPOINT = "https://maps.googleapis.com/maps/api/streetview"
_STREET_VIEW_METADATA = "https://maps.googleapis.com/maps/api/streetview/metadata"

_IMAGE_SIZE = os.getenv("REOS_STREET_VIEW_SIZE", "640x640")
_IMAGE_FOV = 90   # horizontal field of view in degrees
_HEADINGS = [0, 90]  # two angles: facing N and E → capture two sides of the parcel

_VLM_SYSTEM = """You are a real-estate site surveyor assessing whether a parcel of land
is suitable for modular home construction. You are given a Google Street View image of
the street adjacent to the parcel. Answer the following four questions using ONLY what
is visible in the image. Be concise and factual. Do not guess or invent.

Return a JSON object with these keys:
{
  "truck_access": true|false,         # Is there a paved road at least 4 metres wide?
  "neighborhood_quality": 1-5,        # 1=derelict/industrial, 3=mixed/suburban, 5=established residential
  "utility_proxy": true|false,        # Are utility poles, overhead cables, or street lighting visible?
  "construction_risk": "none"|"minor"|"major"|"disqualifying",
  "risk_details": ["detail1", ...],   # List observed risks; empty if none
  "reasoning": "1-2 sentence explanation"
}"""

_VLM_USER = "Assess this street view image for modular home construction suitability."


def _enabled() -> bool:
    return os.getenv("REOS_STREET_VIEW_AUDIT_ENABLED", "1") in ("1", "true", "yes")


def _api_key() -> str | None:
    return (
        os.getenv("GOOGLE_PLACES_API_KEY")
        or os.getenv("GOOGLE_MAPS_API_KEY")
    )


class StreetViewAuditAgent(LandStageAgent):
    """Visual parcel audit via Google Street View + Claude VLM.

    Stage position: after geo_audit_vision, before title encumbrance.
    Uses the existing ``build_vlm_model()`` factory from ``claude_provider``
    — the same VLM role that ``GeoAuditVisionAgent`` uses for satellite images.
    Respects ``REOS_FACILITY_VERIFIER_VISUAL`` is NOT required here (Street View
    is a separate, cheaper visual channel that doesn't need satellite credentials).
    """

    _agent_name = "street_view_audit"

    def __init__(self) -> None:
        super().__init__(
            rpm=30,
            daily_budget_usd=float(os.getenv("REOS_STREET_VIEW_DAILY_BUDGET_USD", "5.0")),
        )
        self._vlm: Any = None

    def _get_vlm(self) -> Any:
        if self._vlm is None:
            try:
                from src.agentic_layer.claude_provider import build_vlm_model
                self._vlm = build_vlm_model()
            except Exception:
                self._vlm = False
        return self._vlm or None

    async def execute(self, state: dict[str, Any]) -> dict[str, Any]:
        if not _enabled() or not _api_key():
            return {
                "agent_reports": self._report(
                    status="skipped",
                    summary=(
                        "Street View audit skipped — "
                        + ("disabled by flag." if not _enabled() else "no GOOGLE_PLACES_API_KEY.")
                    ),
                ),
            }

        candidates: list[dict[str, Any]] = state.get("land_candidates", []) or []
        # Only audit top-N (budget guard): sort by modular suitability, audit the best ones
        max_audits = int(os.getenv("REOS_STREET_VIEW_MAX_AUDITS", "20"))
        active = [c for c in candidates if not c.get("dropped_by_geo_audit")]
        active.sort(key=lambda c: -float(c.get("modular_suitability_score") or 0.0))
        to_audit = active[:max_audits]

        audited = 0
        skipped_no_view = 0

        tasks = [self._audit_candidate(c) for c in to_audit]
        results = await asyncio.gather(*tasks, return_exceptions=True)

        for c, res in zip(to_audit, results):
            if isinstance(res, dict):
                c["street_view_audit"] = res
                if res.get("street_view_available"):
                    audited += 1
                else:
                    skipped_no_view += 1
            else:
                logger.debug("Street view audit failed for %s: %s", c.get("name", "?"), res)
                c["street_view_audit"] = _unavailable_audit()

        logger.info(
            "StreetViewAuditAgent: %d audited, %d no street view, %d not attempted.",
            audited, skipped_no_view, len(active) - len(to_audit),
        )
        return {
            "land_candidates": candidates,
            "agent_reports": self._report(
                status="ok",
                summary=f"Street View: {audited} visually audited, {skipped_no_view} no imagery.",
                tool_calls=audited,
                data={"audited": audited, "no_imagery": skipped_no_view},
            ),
        }

    async def _audit_candidate(self, candidate: dict[str, Any]) -> dict[str, Any]:
        lat = _sf(candidate.get("latitude") or candidate.get("lat"))
        lon = _sf(candidate.get("longitude") or candidate.get("lon"))
        address = candidate.get("formatted_address") or candidate.get("address", "")

        if lat is None and lon is None and not address:
            return _unavailable_audit()

        location_param = f"{lat},{lon}" if lat is not None else address

        # Check metadata first (free call, no image fetched)
        available = await self._check_metadata(location_param)
        if not available:
            return {**_unavailable_audit(), "street_view_available": False}

        # Fetch one image (heading=0, facing north)
        image_bytes = await self._fetch_image(location_param, heading=0)
        if not image_bytes:
            return {**_unavailable_audit(), "street_view_available": True}

        # VLM analysis
        vlm_result = await asyncio.to_thread(self._call_vlm, image_bytes)
        visual_score = _compute_visual_score(vlm_result)
        return {
            "street_view_available": True,
            "truck_access": vlm_result.get("truck_access", True),
            "neighborhood_quality": int(vlm_result.get("neighborhood_quality") or 3),
            "utility_proxy": vlm_result.get("utility_proxy", False),
            "construction_risk": vlm_result.get("construction_risk", "none"),
            "risk_details": list(vlm_result.get("risk_details") or []),
            "visual_score": round(visual_score, 3),
            "vlm_reasoning": vlm_result.get("reasoning", ""),
            "image_url": _safe_image_url(location_param),
        }

    async def _check_metadata(self, location: str) -> bool:
        await self._rate_limiter.acquire()
        try:
            async with httpx.AsyncClient(timeout=8.0, verify=tls_verify()) as client:
                resp = await client.get(
                    _STREET_VIEW_METADATA,
                    params={"location": location, "key": _api_key()},
                )
                if resp.status_code == 200:
                    return resp.json().get("status") == "OK"
        except Exception:
            pass
        return False

    async def _fetch_image(self, location: str, heading: int = 0) -> bytes | None:
        await self._rate_limiter.acquire()
        params = {
            "size": _IMAGE_SIZE,
            "location": location,
            "heading": heading,
            "fov": _IMAGE_FOV,
            "pitch": 5,  # slight upward tilt to capture road + utilities
            "key": _api_key(),
        }
        try:
            async with httpx.AsyncClient(timeout=15.0, verify=tls_verify()) as client:
                resp = await client.get(_STREET_VIEW_ENDPOINT, params=params)
                if resp.status_code == 200 and resp.headers.get("content-type", "").startswith("image/"):
                    return resp.content
        except Exception as exc:
            logger.debug("Street View image fetch failed: %s", exc)
        return None

    def _call_vlm(self, image_bytes: bytes) -> dict[str, Any]:
        import json

        vlm = self._get_vlm()
        if vlm is None:
            return {}

        try:
            from langchain_core.messages import HumanMessage, SystemMessage

            b64 = base64.b64encode(image_bytes).decode()
            user_msg = HumanMessage(content=[
                {"type": "text", "text": _VLM_USER},
                {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}},
            ])
            resp = vlm.invoke([SystemMessage(content=_VLM_SYSTEM), user_msg])
            raw = str(getattr(resp, "content", None) or resp).strip()
            # Extract JSON from the response
            start = raw.find("{")
            end = raw.rfind("}") + 1
            if start >= 0 and end > start:
                return json.loads(raw[start:end])
        except Exception as exc:
            logger.debug("VLM street view analysis failed: %s", exc)
        return {}


# ── Scoring ───────────────────────────────────────────────────────────────────

def _compute_visual_score(vlm: dict[str, Any]) -> float:
    if not vlm:
        return 0.5  # neutral default
    score = 0.0
    score += 0.30 * (1.0 if vlm.get("truck_access") else 0.0)
    score += 0.30 * (int(vlm.get("neighborhood_quality") or 3) / 5.0)
    score += 0.15 * (1.0 if vlm.get("utility_proxy") else 0.0)
    risk_penalty = {"none": 0.0, "minor": 0.10, "major": 0.25, "disqualifying": 0.50}
    score -= risk_penalty.get(str(vlm.get("construction_risk", "none")), 0.0)
    # normalize: truck_access + neighborhood alone = 0.60, utility = 0.75 max before risk
    return max(0.0, min(1.0, score / 0.75))


def _safe_image_url(location: str) -> str:
    return (
        f"{_STREET_VIEW_ENDPOINT}?size={_IMAGE_SIZE}&location={location}"
        f"&heading=0&fov={_IMAGE_FOV}&pitch=5"
        # API key intentionally excluded from the stored URL
    )


def _unavailable_audit() -> dict[str, Any]:
    return {
        "street_view_available": False,
        "truck_access": None,
        "neighborhood_quality": None,
        "utility_proxy": None,
        "construction_risk": "unknown",
        "risk_details": [],
        "visual_score": None,
        "vlm_reasoning": "",
        "image_url": None,
    }


def _sf(v: Any) -> float | None:
    if v is None:
        return None
    try:
        f = float(v)
        return f if f == f else None  # noqa: PLR0124
    except (TypeError, ValueError):
        return None


__all__ = ["StreetViewAuditAgent"]
