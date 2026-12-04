"""Land valuation oracle for parcel-level development forecasts.

``LandValuationOracle`` exposes a ``predict_for_*`` interface — returning a
value plus a confidence band plus a quality score — over real-estate
development valuation arithmetic:

    buildable_area_sqm = area_sqm * permitted_far          (FAR from
                                config/zoning_far_table.yaml)
    gdv                = buildable_area_sqm * sale_price_per_sqm
    development_cost   = buildable_area_sqm * construction_cost_per_sqm
    development_potential_score ∈ [0, 1]   (margin- + FAR- + catalyst-
                                            driven attractiveness)

The FAR / price / construction-cost bands come from
``config/zoning_far_table.yaml``; a country pack may override the
per-zoning sale price + construction cost via its ``land_economics``
block.
"""
from __future__ import annotations

import math
import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

from src.business_case.assumptions import load_business_case_assumptions
from src.config.logger import get_logger

logger = get_logger("LandValuationOracle")


_REPO_ROOT = Path(__file__).resolve().parents[2]
_ZONING_FAR_PATH = _REPO_ROOT / "config" / "zoning_far_table.yaml"

# Maps a swarm asset-class / optimizer_category to a canonical zoning key
# in config/zoning_far_table.yaml. Asset classes that do not appear here
# fall through to the zoning key derived by stripping a ``_land`` suffix.
_ASSET_CLASS_TO_ZONING: dict[str, str] = {
    "industrial_land": "industrial",
    "residential_land": "residential",
    "commercial_land": "commercial",
    "agricultural_land": "agricultural",
    "mixed_development_land": "mixed_use",
    "transit_oriented_land": "transit_oriented",
}


@lru_cache(maxsize=1)
def load_zoning_far_table() -> dict[str, Any]:
    """Load the externalised per-zoning FAR / price / construction-cost
    catalog (``config/zoning_far_table.yaml``).

    The catalog covers every zoning type the platform supports today.
    Sale-price / construction-cost values are deliberately conservative
    (toward the lower-to-mid end of published ranges) so the aggregate
    GDV figure never inflates over the market floor.
    """
    if not _ZONING_FAR_PATH.is_file():
        logger.warning("zoning_far_table.yaml not found at %s — returning empty catalog", _ZONING_FAR_PATH)
        return {}
    try:
        import yaml
        return yaml.safe_load(_ZONING_FAR_PATH.read_text(encoding="utf-8")) or {}
    except Exception as exc:  # noqa: BLE001
        logger.warning("zoning_far_table.yaml parse failed: %s", exc)
        return {}


def resolve_zoning_key(asset_class_or_zoning: str | None) -> str:
    """Normalise an asset-class or zoning string to a zoning catalog key."""
    raw = (asset_class_or_zoning or "").strip().lower()
    if not raw:
        return "industrial"
    if raw in _ASSET_CLASS_TO_ZONING:
        return _ASSET_CLASS_TO_ZONING[raw]
    if raw.endswith("_land"):
        stripped = raw[: -len("_land")]
        if stripped in {"industrial", "residential", "commercial", "agricultural"}:
            return stripped
    return raw


def _zoning_entry(zoning_key: str) -> dict[str, Any] | None:
    """Return the catalog row for ``zoning_key`` (already normalised)."""
    catalog = load_zoning_far_table()
    return (catalog.get("zoning_far") or {}).get(zoning_key)


def _band_value(band: Any, default: float = 0.0) -> float:
    """Pick the mid value from a {low, mid, high} band, or a scalar."""
    if isinstance(band, dict):
        return float(band.get("mid", band.get("low", default)) or default)
    try:
        return float(band)
    except (TypeError, ValueError):
        return default


def _safe_import_rag():
    try:
        from src.agentic_layer.rag_knowledge_base import CorporateKnowledgeBase
        return CorporateKnowledgeBase
    except Exception as exc:  # pragma: no cover - defensive optional import
        logger.warning("Land valuation RAG layer unavailable. Continuing with deterministic oracle. Error: %s", exc)
        return None


@dataclass(frozen=True)
class LandValuation:
    """Parcel-level land valuation result.

    ``gdv_local`` is the headline value; ``gdv_confidence_low`` /
    ``gdv_confidence_high`` are the confidence band; and
    ``development_potential_score`` ∈ [0, 1] is the quality score.
    """
    gdv_local: float
    buildable_area_sqm: float
    value_per_sqm_land: float
    gdv_confidence_low: float
    gdv_confidence_high: float
    development_potential_score: float
    permitted_far: float
    development_cost_local: float
    development_margin_pct: float
    source_confidence: float


class LandValuationOracle:
    """Deterministic land valuation oracle with rezoning-uplift and
    RAG-assisted price overrides.

    The constructor accepts a registry dict (``canonical_catalog`` is read
    when present for any per-parcel sale-price ground truth), but the
    core valuation comes from ``config/zoning_far_table.yaml``.
    """

    def __init__(self, valuation_registry: dict[str, Any] | None = None):
        self.valuation_registry = dict(valuation_registry or {})
        # Tolerate an empty/legacy registry — the zoning table is the
        # primary source of truth, not the registry catalog.
        self.catalog = list(self.valuation_registry.get("canonical_catalog", []) or [])
        self.assumptions = load_business_case_assumptions()

        rag_cls = _safe_import_rag()
        self.rag_engine = rag_cls() if rag_cls is not None else None

        # Rezoning-uplift defaults. A high-probability rezoning play on a
        # low-FAR parcel (e.g. agricultural → residential) is a strong
        # value driver.
        self.rezoning_uplift_max = 0.40   # up to +40% GDV at p(rezone)=1
        self.knowledge_mode = os.getenv("REOS_VALUATION_KNOWLEDGE_MODE", "regional_ground_truth").strip().lower()

    # ── Catalog helpers ──────────────────────────────────────────────────

    @staticmethod
    def _buildable_area_sqm(area_sqm: float, permitted_far: float) -> float:
        return float(max(0.0, area_sqm)) * float(max(0.0, permitted_far))

    def _rezoning_uplift_factor(self, rezoning_probability: float) -> float:
        """Multiplicative GDV uplift from a rezoning play (1.0 = none)."""
        p = max(0.0, min(1.0, float(rezoning_probability)))
        return 1.0 + self.rezoning_uplift_max * p

    def _catalyst_synergy(self, catalyst_proximity: float) -> float:
        """Bell-shaped value boost for proximity to a predictive catalyst
        (transit node, port, SEZ)."""
        x = max(0.0, min(1.0, float(catalyst_proximity)))
        return 1.0 + 0.15 * math.exp(-0.5 * ((x - 1.0) / 0.5) ** 2)

    def _rag_price_override(self, zoning_key: str, base_price: float) -> tuple[float, float]:
        """Try a RAG override of the per-sqm sale price; returns
        (price, rag_confidence). Falls back to the catalog price."""
        if not getattr(self.rag_engine, "enabled", False):
            return base_price, 0.0
        try:
            rag_price = self.rag_engine.query_parameter(
                f"What is the typical sale price per square metre of built floor area "
                f"for {zoning_key.replace('_', ' ')} zoned land according to the available "
                f"valuation and market documents?",
                fallback_value=base_price,
                min_confidence=0.70,
                max_retries=2,
            )
            return float(rag_price), 0.75
        except Exception as exc:  # pragma: no cover - defensive
            logger.warning("RAG price override failed for %s: %s", zoning_key, exc)
            return base_price, 0.0

    # ── Public prediction API ────────────────────────────────────────────

    def predict_for_parcel(
        self,
        *,
        area_sqm: float,
        zoning: str,
        sale_price_per_sqm: float | None = None,
        construction_cost_per_sqm: float | None = None,
        rezoning_probability: float = 0.0,
        catalyst_proximity: float = 0.0,
        source_confidence: float = 0.55,
    ) -> LandValuation:
        """Canonical land ``predict_for_*`` — value a single parcel.

        Computes ``buildable_area = area_sqm * permitted_far`` (FAR from
        ``config/zoning_far_table.yaml``), ``gdv = buildable_area *
        sale_price_per_sqm`` (catalog mid-band unless overridden), the
        development cost, a confidence band, and a development-potential
        score ∈ [0, 1].
        """
        area = float(max(0.0, area_sqm))
        if area <= 0.0:
            return LandValuation(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)

        zoning_key = resolve_zoning_key(zoning)
        entry = _zoning_entry(zoning_key) or {}
        permitted_far = float(entry.get("permitted_far", 1.0) or 1.0)

        catalog_price = _band_value(entry.get("typical_sale_price_per_sqm"), default=0.0)
        catalog_cost = _band_value(entry.get("construction_cost_per_sqm"), default=0.0)

        price = float(sale_price_per_sqm) if sale_price_per_sqm not in (None, 0) else catalog_price
        rag_conf = 0.0
        # P1.4 — when the AVM is trained and enabled, use its prediction instead
        # of the catalog mid-band price. The AVM's XGBoost regressor uses 19
        # hedonic features with SHAP explainability.
        avm_price = None
        if sale_price_per_sqm in (None, 0):
            try:
                from src.business_case.automated_valuation_model import get_avm

                avm = get_avm()
                if avm.is_ready:
                    parcel_features = {
                        "area_sqm": area,
                        "current_zoning_type": zoning,
                        "terrain_slope_pct": 0.0,
                        "flood_risk_rating": "low",
                        "distance_to_motorway_m": 5000.0,
                        "distance_to_port_m": 20000.0,
                        "catalyst_proximity": catalyst_proximity,
                        "rezoning_probability": rezoning_probability,
                        "country_iso2": "MY",
                    }
                    avm_pred = avm.predict(parcel_features)
                    if avm_pred is not None:
                        avm_price = avm_pred.price_per_sqm
                        price = avm_price
            except Exception:
                pass
        if sale_price_per_sqm in (None, 0):
            price, rag_conf = self._rag_price_override(zoning_key, price)
        cost = float(construction_cost_per_sqm) if construction_cost_per_sqm not in (None, 0) else catalog_cost

        buildable = self._buildable_area_sqm(area, permitted_far)
        base_gdv = buildable * price
        realized_gdv = (
            base_gdv
            * self._rezoning_uplift_factor(rezoning_probability)
            * self._catalyst_synergy(catalyst_proximity)
        )
        development_cost = buildable * cost
        margin_pct = (
            (realized_gdv - development_cost) / realized_gdv * 100.0
            if realized_gdv > 0
            else 0.0
        )

        confidence = max(float(source_confidence), rag_conf)
        # Wider band when source confidence is weak (same shape as legacy).
        spread = max(0.10, 0.35 - (0.20 * confidence))
        gdv_low = realized_gdv * (1.0 - spread)
        gdv_high = realized_gdv * (1.0 + spread)

        # Development-potential score blends realised margin, FAR
        # intensity, and rezoning upside into [0, 1].
        margin_component = max(0.0, min(1.0, margin_pct / 50.0))   # 50% margin → 1.0
        far_component = max(0.0, min(1.0, permitted_far / 5.0))    # FAR 5 → 1.0
        rezoning_component = max(0.0, min(1.0, float(rezoning_probability)))
        dev_score = max(
            0.0,
            min(1.0, 0.55 * margin_component + 0.25 * far_component + 0.20 * rezoning_component),
        )

        return LandValuation(
            gdv_local=float(realized_gdv),
            buildable_area_sqm=float(buildable),
            value_per_sqm_land=float(realized_gdv / area) if area > 0 else 0.0,
            gdv_confidence_low=float(gdv_low),
            gdv_confidence_high=float(gdv_high),
            development_potential_score=float(dev_score),
            permitted_far=float(permitted_far),
            development_cost_local=float(development_cost),
            development_margin_pct=float(margin_pct),
            source_confidence=float(confidence),
        )

    def predict_for_mix(
        self,
        *,
        area_sqm: float = 0.0,
        zoning: str = "industrial",
        rezoning_probability: float = 0.0,
        catalyst_proximity: float = 0.0,
        # legacy-compat keyword aliases (summed into the total parcel area)
        primary_area_sqm: float | None = None,
        secondary_area_sqm: float | None = None,
    ) -> LandValuation:
        """Value a parcel (optionally a primary + secondary land assembly).

        When ``primary_area_sqm`` / ``secondary_area_sqm`` are supplied
        they are summed into the total parcel area being valued.
        """
        total_area = float(max(0.0, area_sqm))
        if primary_area_sqm is not None or secondary_area_sqm is not None:
            total_area += float(max(0.0, primary_area_sqm or 0.0)) + float(max(0.0, secondary_area_sqm or 0.0))
        return self.predict_for_parcel(
            area_sqm=total_area,
            zoning=zoning,
            rezoning_probability=rezoning_probability,
            catalyst_proximity=catalyst_proximity,
        )

    def predict_parcel_value(
        self,
        area_sqm: float,
        zoning: str,
        *,
        rezoning_probability: float = 0.0,
        catalyst_proximity: float = 0.0,
    ) -> dict[str, Any]:
        """Dict-returning convenience wrapper."""
        v = self.predict_for_parcel(
            area_sqm=area_sqm,
            zoning=zoning,
            rezoning_probability=rezoning_probability,
            catalyst_proximity=catalyst_proximity,
        )
        return {
            "gdv_local": v.gdv_local,
            "buildable_area_sqm": v.buildable_area_sqm,
            "value_per_sqm_land": v.value_per_sqm_land,
            "confidence_interval": v.gdv_confidence_high - v.gdv_confidence_low,
            "development_potential_score": v.development_potential_score,
            "development_margin_pct": v.development_margin_pct,
            "permitted_far": v.permitted_far,
        }

    def predict_blend(
        self,
        primary_area_sqm: float,
        secondary_area_sqm: float,
        *,
        zoning: str = "mixed_use",
        rezoning_probability: float = 0.0,
        catalyst_proximity: float = 0.0,
    ) -> dict[str, Any]:
        """Value a multi-parcel land assembly. Sums the parcel areas and
        values them under the assembly's zoning. Exposes the ``predict_blend``
        name used by the MCP tool surface.
        """
        v = self.predict_for_mix(
            primary_area_sqm=primary_area_sqm,
            secondary_area_sqm=secondary_area_sqm,
            zoning=zoning,
            rezoning_probability=rezoning_probability,
            catalyst_proximity=catalyst_proximity,
        )
        return {
            "gdv_local": v.gdv_local,
            "buildable_area_sqm": v.buildable_area_sqm,
            "value_per_sqm_land": v.value_per_sqm_land,
            "confidence_interval": v.gdv_confidence_high - v.gdv_confidence_low,
            "development_potential_score": v.development_potential_score,
            "development_margin_pct": v.development_margin_pct,
            "permitted_far": v.permitted_far,
            "zoning": resolve_zoning_key(zoning),
        }

    # ── Aggregate over an approved-candidate registry ────────────────────

    def predict_for_registry(self, candidates: list[dict[str, Any]]) -> dict[str, Any]:
        """Compute the **aggregate** GDV projection across the full
        approved-parcel registry.

        For each candidate it uses:
          • ``area_sqm`` (the parcel area)
          • the parcel's ``asset_class`` / ``optimizer_category`` →
            zoning key → FAR + price band
          • ``rezoning_probability`` when the specialist tagged one

        Returns ``{predicted_gdv_local, per_zoning, registry_total_area_sqm,
        methodology}``. Failure modes (missing parcels, zero area) emit
        zeros with an explanation note instead of raising.
        """
        if not candidates:
            return self._empty_aggregate_result(reason="no candidates")

        catalog = load_zoning_far_table()
        if not (catalog.get("zoning_far") or {}):
            return self._empty_aggregate_result(reason="zoning_far_table.yaml missing or empty")

        per_zoning: dict[str, dict[str, Any]] = {}
        registry_total_area = 0.0
        gdv_total = 0.0
        coverage_area = 0.0  # area we had a zoning row for

        for c in candidates:
            area = float(c.get("area_sqm") or 0.0)
            if area <= 0:
                continue
            asset_class = str(c.get("asset_class") or c.get("optimizer_category") or c.get("category") or "").strip().lower()
            zoning_key = resolve_zoning_key(asset_class)
            rezoning_p = float(c.get("rezoning_probability") or 0.0)
            catalyst_p = float(c.get("catalyst_proximity") or 0.0)
            sale_price = c.get("price_per_sqm")
            entry = _zoning_entry(zoning_key)
            if entry is None:
                block = per_zoning.setdefault(
                    zoning_key or "unknown",
                    {"area_sqm": 0.0, "gdv_local": 0.0, "price_source": "missing"},
                )
                block["area_sqm"] += area
                registry_total_area += area
                continue

            v = self.predict_for_parcel(
                area_sqm=area,
                zoning=zoning_key,
                sale_price_per_sqm=float(sale_price) if sale_price else None,
                rezoning_probability=rezoning_p,
                catalyst_proximity=catalyst_p,
            )
            registry_total_area += area
            coverage_area += area
            gdv_total += v.gdv_local
            block = per_zoning.setdefault(
                zoning_key,
                {"area_sqm": 0.0, "gdv_local": 0.0,
                 "permitted_far": round(v.permitted_far, 3),
                 "price_source": entry.get("source", "")},
            )
            block["area_sqm"] += area
            block["gdv_local"] += v.gdv_local

        coverage = (coverage_area / registry_total_area) if registry_total_area > 0 else 0.0
        for block in per_zoning.values():
            block["area_sqm"] = round(block["area_sqm"], 0)
            block["gdv_local"] = round(block["gdv_local"], 0)

        return {
            "predicted_gdv_local": round(gdv_total, 0),
            "registry_total_area_sqm": round(registry_total_area, 0),
            "price_coverage_share": round(coverage, 4),
            "per_zoning": per_zoning,
            "methodology": (
                "Aggregate GDV = sum over approved parcels of "
                "(area_sqm × permitted_far × sale_price_per_sqm from "
                "config/zoning_far_table.yaml, with rezoning + catalyst "
                "uplift). price_coverage_share is the fraction of registry "
                "area with a known zoning row (the rest contributes 0 to "
                "the headline figure)."
            ),
        }

    @staticmethod
    def _empty_aggregate_result(*, reason: str) -> dict[str, Any]:
        return {
            "predicted_gdv_local": 0.0,
            "registry_total_area_sqm": 0.0,
            "price_coverage_share": 0.0,
            "per_zoning": {},
            "methodology": f"Aggregate GDV not computed ({reason}).",
        }
