"""Run-level business-case projection builder."""
from __future__ import annotations

import json
from statistics import mean
from typing import Any

from src.business_case.assumptions import load_business_case_assumptions
from src.business_case.ci_score import project_site_development_score
from src.business_case.land_valuation import LandValuationOracle, resolve_zoning_key
from src.business_case.registry_builder import AssetInputRegistryBuilder, BusinessContextRegistryBuilder
from src.config.logger import get_logger
from src.config.runtime import RunContext, build_legacy_run_context
from src.config.settings import read_json_file

logger = get_logger("BusinessCaseProjector")


class BusinessCaseProjector:
    """Compose run-level business, asset and CI projections after ALNS convergence."""

    def __init__(self, run_context: RunContext | None = None):
        self.run_context = run_context or build_legacy_run_context()
        self.master_plan_path = self.run_context.processed_dir / "site_selection_master_plan.json"
        self.business_registry_path = self.run_context.interim_dir / "business_context_registry.json"
        self.asset_registry_path = self.run_context.interim_dir / "asset_input_registry.json"
        self.sensitivity_path = self.run_context.processed_dir / "sensitivity_pareto.json"
        self.output_path = self.run_context.processed_dir / "business_case_projection.json"

    def _load_or_build_registries(self) -> tuple[dict[str, Any], dict[str, Any]]:
        if self.business_registry_path.exists():
            business_registry = read_json_file(self.business_registry_path, default={})
        else:
            business_registry = BusinessContextRegistryBuilder(self.run_context).execute()
        if self.asset_registry_path.exists():
            asset_registry = read_json_file(self.asset_registry_path, default={})
        else:
            asset_registry = AssetInputRegistryBuilder(self.run_context).execute()
        return business_registry, asset_registry

    @staticmethod
    def _facility_parcel(facility: dict[str, Any]) -> tuple[float, str, float, float]:
        """Return (area_sqm, zoning, rezoning_probability, catalyst_proximity)
        for a selected parcel/hub facility. Reads the land valuation
        context written into the master plan; falls back to neutral land
        values so the projection renders even on a degraded run."""
        ctx = facility.get("valuation_context", facility.get("asset_context", {})) or {}
        area_sqm = float(
            ctx.get("area_sqm", facility.get("area_sqm", 0.0)) or 0.0
        )
        zoning = str(
            ctx.get("zoning")
            or facility.get("asset_class")
            or facility.get("optimizer_category")
            or "industrial_land"
        )
        rezoning_p = float(ctx.get("rezoning_probability", 0.0) or 0.0)
        catalyst_p = float(ctx.get("catalyst_proximity", 0.0) or 0.0)
        return area_sqm, zoning, rezoning_p, catalyst_p

    def _predict_registry_aggregate(self, oracle: LandValuationOracle) -> dict[str, Any]:
        """Compute the aggregate GDV projection against the full
        approved-parcel registry.

        Prefers the post-enrichment registry when present so the figure
        reflects the latest specialist verdicts (post-P8 reprocessing).
        Falls back to the staged registry, then to an empty result with
        a clear ``reason``.
        """
        registry_candidates = [
            self.run_context.run_dir / "exports" / "approved_candidate_registry_enriched.json",
            self.run_context.run_dir / "04_agentic" / "approved_candidate_registry.specialists.json",
            self.run_context.run_dir / "04_agentic" / "approved_candidate_registry.json",
        ]
        registry_path = next((p for p in registry_candidates if p.is_file()), None)
        if registry_path is None:
            return LandValuationOracle._empty_aggregate_result(reason="no approved-parcel registry on disk")
        try:
            payload = read_json_file(registry_path, default={})
        except Exception:  # noqa: BLE001
            return LandValuationOracle._empty_aggregate_result(reason=f"registry parse failed: {registry_path}")
        candidates = (payload or {}).get("candidates") or []
        result = oracle.predict_for_registry(candidates)
        # Stamp the source so the report can render it.
        result["registry_source"] = str(
            registry_path.relative_to(self.run_context.run_dir.parents[3])
            if registry_path.is_relative_to(self.run_context.run_dir.parents[3])
            else registry_path
        )
        return result

    def execute(self) -> dict[str, Any]:
        master_plan = read_json_file(self.master_plan_path, default={})
        if not master_plan:
            raise FileNotFoundError(f"Master plan not found at {self.master_plan_path}.")

        business_registry, asset_registry = self._load_or_build_registries()
        assumptions = load_business_case_assumptions()
        oracle = LandValuationOracle(asset_registry)

        facilities = list(master_plan.get("facilities", []))
        valuation_predictions = []
        for facility in facilities:
            area_sqm, zoning, rezoning_p, catalyst_p = self._facility_parcel(facility)
            prediction = oracle.predict_for_parcel(
                area_sqm=area_sqm,
                zoning=zoning,
                rezoning_probability=rezoning_p,
                catalyst_proximity=catalyst_p,
            )
            valuation_payload = {
                "gdv_local": prediction.gdv_local,
                "buildable_area_sqm": prediction.buildable_area_sqm,
                "value_per_sqm_land": prediction.value_per_sqm_land,
                "gdv_confidence_low": prediction.gdv_confidence_low,
                "gdv_confidence_high": prediction.gdv_confidence_high,
                "development_potential_score": prediction.development_potential_score,
                "permitted_far": prediction.permitted_far,
                "development_cost_local": prediction.development_cost_local,
                "development_margin_pct": prediction.development_margin_pct,
                "source_confidence": prediction.source_confidence,
                "parcel_area_sqm": area_sqm,
                "zoning": resolve_zoning_key(zoning),
            }
            facility["valuation_context"] = valuation_payload
            valuation_predictions.append(valuation_payload)

        total_predicted_gdv = float(
            sum(item["gdv_local"] for item in valuation_predictions)
        )
        mean_development_score = float(
            mean(item["development_potential_score"] for item in valuation_predictions)
        ) if valuation_predictions else 0.0
        confidence_low = float(
            sum(item["gdv_confidence_low"] for item in valuation_predictions)
        )
        confidence_high = float(
            sum(item["gdv_confidence_high"] for item in valuation_predictions)
        )

        financial_projection = dict(master_plan.get("financial_projection", {}))
        hub = next((facility for facility in facilities if facility.get("is_tda_topological_anchor")), facilities[0] if facilities else {})
        heat_offset_pct = float(
            financial_projection.get("heat_offset_pct", 0.0)
            or financial_projection.get("waste_heat_offset_pct", 0.0)
            or 0.0
        )
        secondary_use_ratio = float(financial_projection.get("secondary_use_ratio", 0.0))
        ci_projection = project_site_development_score(
            ci_defaults=dict(business_registry.get("ci_defaults", {})),
            assumptions=assumptions,
            site_scale=float(financial_projection.get("total_site_value", 0.0)),
            mean_access_km=float(
                financial_projection.get(
                    "mean_access_km",
                    mean(
                        [
                            float(facility.get("distance_to_named_site_km", 0.0) or 0.0)
                            for facility in facilities
                        ]
                    )
                    if facilities
                    else 0.0,
                )
            ),
            market_access_km=float(hub.get("distance_to_energy_gateway_km", 0.0) or 0.0),
            servicing_offset_pct=heat_offset_pct,
            secondary_use_ratio=secondary_use_ratio,
        )

        business_case_summary = {
            "post_tax_roi_pct": float(financial_projection.get("post_tax_roi_pct", financial_projection.get("roi_pct", 0.0))),
            "post_tax_profit_eur": float(financial_projection.get("post_tax_profit_eur", financial_projection.get("net_profit_eur", 0.0))),
            "site_development_score": float(ci_projection["site_development_score"]),
            "electricity_price_eur_mwh": float(business_registry.get("pricing_context", {}).get("electricity_price_eur_mwh", 0.0)),
            "heat_offset_pct": float(heat_offset_pct),
            "hub_inside_sez": bool(hub.get("is_inside_sez", False)),
            "marketability_band": str(ci_projection["marketability_band"]),
            "predicted_gdv_local": total_predicted_gdv,
            "development_potential_score": mean_development_score,
            "gdv_confidence_low_local": confidence_low,
            "gdv_confidence_high_local": confidence_high,
        }

        master_plan["business_case_summary"] = business_case_summary
        master_plan["site_development_projection"] = ci_projection
        master_plan["land_valuation_projection"] = {
            "predicted_gdv_local": total_predicted_gdv,
            "development_potential_score": mean_development_score,
            "gdv_confidence_low_local": confidence_low,
            "gdv_confidence_high_local": confidence_high,
            "parcel_predictions": valuation_predictions,
        }
        with open(self.master_plan_path, "w", encoding="utf-8") as file_obj:
            json.dump(master_plan, file_obj, indent=4)

        # Aggregate GDV projection against the full approved-parcel
        # envelope (all asset classes). Consumes the SAME parcel registry
        # the DCF aggregates against, so the per-parcel and aggregate
        # figures share one input basis.
        registry_aggregate_gdv = self._predict_registry_aggregate(oracle)

        projection = {
            "summary": business_case_summary,
            "pricing_context": business_registry.get("pricing_context", {}),
            "tax_arbitrage_projection": master_plan.get("tax_arbitrage_projection", {}),
            "site_development_projection": ci_projection,
            "development_certificate": {
                "site_development_score": float(ci_projection["site_development_score"]),
                "marketability_band": str(ci_projection["marketability_band"]),
                "premium_eligibility_hint": str(ci_projection["premium_eligibility_hint"]),
            },
            "land_valuation_projection": {
                "predicted_gdv_local": total_predicted_gdv,
                "development_potential_score": mean_development_score,
                "gdv_confidence_low_local": confidence_low,
                "gdv_confidence_high_local": confidence_high,
                "parcel_predictions": valuation_predictions,
                "assumption_model_version": asset_registry.get("assumption_model_version"),
                # Full-envelope aggregate GDV beside the per-parcel figure.
                "registry_aggregate": registry_aggregate_gdv,
            },
            "assumption_model_version": assumptions.get("assumption_model_version"),
        }
        if self.sensitivity_path.exists():
            projection["sensitivity_pareto"] = read_json_file(self.sensitivity_path, default={})

        # ── DCF Analysis (non-blocking) ───────────────────────────────────────
        # Computes IRR, NPV, payback, and 20-year cash flow series from the
        # ALNS master plan output. Failure here never blocks the pipeline.
        try:
            from src.business_case.dcf_calculator import DCFCalculator
            dcf_result = DCFCalculator(self.run_context).execute()
            projection["dcf_analysis"] = dcf_result
            # Promote key metrics into summary for fast frontend access
            if dcf_result.get("irr_pct") is not None:
                projection["summary"]["irr_pct"] = dcf_result["irr_pct"]
            if dcf_result.get("npv_eur") is not None:
                projection["summary"]["npv_eur"] = dcf_result["npv_eur"]
            if dcf_result.get("payback_years") is not None:
                projection["summary"]["payback_years"] = dcf_result["payback_years"]
        except Exception as exc:
            logger.warning("DCF analysis skipped (non-blocking): %s", exc)
            projection["dcf_analysis"] = None

        self.output_path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.output_path, "w", encoding="utf-8") as file_obj:
            json.dump(projection, file_obj, indent=2)
        logger.info("Business-case projection generated at %s.", self.output_path)
        return projection
