"""TD-005 — build the typed `DashboardPayload` DTO server-side.

This module ports the well-bounded transformations from
``frontend/src/lib/transformers.ts`` into Python. Phase 1 ships the
following transformations server-side:

  • Meta (scenario identity, anchor, topology)
  • Financial projection + DCF + stochastic bands
  • Pricing context
  • Cognitive board (CFO/Risk/Logistics/Chemistry + transcript)
  • Tribunal summary
  • Provenance summary
  • LandIntel summary
  • Candidate registry
  • Anchored summary
  • Quality signals
  • Run stages

Phase 2 (still to-port — see `partial=True` flag in the response):
  • Map points (POIs + facility nodes)
  • Map arcs (synthesized nearest-neighbor)
  • Temporal roadmap
  • DEVEX schedule (Excel parser)
  • Gas upgrading context (CSV parser)

These remain on the frontend transformer until ported. The Phase-2
fields default to empty lists / None so consumers of the typed endpoint
either ignore them or fill them with the legacy path.
"""
from __future__ import annotations

import re
from datetime import UTC, datetime
from typing import Any, Iterable, Mapping

from src.api.dashboard_models import (
    AgentVerdict,
    AnchorInput,
    AnchorSnap,
    AnchoredSummary,
    CandidateRegistryCounts,
    CandidateRegistrySchemaVersion,
    CandidateRegistrySummary,
    CognitiveBoardModel,
    DCFCashFlowYear,
    DashboardPayload,
    DebateRound,
    DiscoveryCandidate,
    DiscoveryQuerySummary,
    DiscoverySite,
    FieldOperationsTask,
    FinancialProjection,
    GasUpgradingContext,
    LandIntelCounts,
    LandIntelSummary,
    GraphPreflight,
    InvestmentVerdictModel,
    MarketGraphModel,
    MarketRelationTriplet,
    PricingContext,
    ProvenanceSummary,
    ProviderAvailability,
    QualitySignals,
    RunStageStatus,
    ScenarioMeta,
    SeasonalityProfile,
    SelectedSiteMeta,
    StochasticBand,
    TribunalSummary,
    VerificationBlock,
)


# ---------------------------------------------------------------------------
# Helpers (port of `transformers.ts` utility functions)
# ---------------------------------------------------------------------------


def _record(value: Any) -> Mapping[str, Any]:
    return value if isinstance(value, dict) else {}


def _as_str(value: Any, default: str = "") -> str:
    if isinstance(value, str):
        return value
    return default


def _as_number(value: Any, default: float = 0.0) -> float:
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        try:
            f = float(value)
        except (TypeError, ValueError):
            return default
        if f != f or f in (float("inf"), float("-inf")):
            return default
        return f
    return default


def _as_nullable_number(value: Any) -> float | None:
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        try:
            f = float(value)
        except (TypeError, ValueError):
            return None
        if f != f or f in (float("inf"), float("-inf")):
            return None
        return f
    return None


def _normalize_stage_status(value: Any) -> str:
    lowered = str(value or "").strip().lower()
    if lowered in {"completed", "ok", "success", "done"}:
        return "completed"
    if lowered in {"running", "queued", "in_progress", "discovery_preflight"}:
        return "running"
    if lowered in {"warning", "fallback", "degraded"}:
        return "degraded"
    if lowered in {"error", "failed", "critical"}:
        return "error"
    if lowered == "ready":
        return "ready"
    return "idle"


def _provider_health_status(value: Any) -> str:
    lowered = str(value or "").strip().lower()
    if lowered in {"ok", "configured", "ready", "completed"}:
        return "completed"
    if lowered in {"warning", "fallback", "unavailable", "degraded", "empty"}:
        return "degraded"
    if lowered in {"error", "failed"}:
        return "error"
    return "idle"


def _approval_state(value: Any) -> str:
    lowered = str(value or "").strip().lower()
    if lowered in {"approved", "rejected", "needs_review"}:
        return lowered
    return "pending_review"


def _priority_from_score(score: float | None) -> str:
    if score is None:
        return "medium"
    if score >= 0.75:
        return "high"
    if score >= 0.45:
        return "medium"
    return "low"


def _one_line(text: str | None) -> str:
    if not text:
        return ""
    return re.sub(r"\s+", " ", str(text)).strip()


def _summarize_memo(memo: str | None) -> str | None:
    compact = _one_line(memo)
    if not compact:
        return None
    return compact[:240]


def _map_agent_status(status: Any) -> str:
    if status == "ok":
        return "ok"
    if status == "critical":
        return "critical"
    return "warning"


# ---------------------------------------------------------------------------
# Per-section transformations
# ---------------------------------------------------------------------------


def build_meta(
    *,
    city_name: str,
    city_slug: str,
    run_ref: str,
    master_plan: Mapping[str, Any],
    topo: Mapping[str, Any],
) -> ScenarioMeta:
    selected_site_raw = _record(master_plan.get("selected_site"))
    selected_site: SelectedSiteMeta | None = None
    if selected_site_raw:
        node_id = _as_str(selected_site_raw.get("node_id"))
        display_name = _as_str(selected_site_raw.get("display_name")) or f"Node {node_id}"
        selected_site = SelectedSiteMeta.model_validate({
            "executionMode": selected_site_raw.get("execution_mode")
                or master_plan.get("execution_mode"),
            "anchorMode": selected_site_raw.get("anchor_mode"),
            "nodeId": node_id,
            "inputWgs84Lat": _as_number(
                selected_site_raw.get("input_wgs84_lat")
                or selected_site_raw.get("snapped_wgs84_lat")
            ),
            "inputWgs84Lon": _as_number(
                selected_site_raw.get("input_wgs84_lon")
                or selected_site_raw.get("snapped_wgs84_lon")
            ),
            "snappedWgs84Lat": _as_number(
                selected_site_raw.get("snapped_wgs84_lat")
                or selected_site_raw.get("input_wgs84_lat")
            ),
            "snappedWgs84Lon": _as_number(
                selected_site_raw.get("snapped_wgs84_lon")
                or selected_site_raw.get("input_wgs84_lon")
            ),
            "displayName": display_name,
            "siteContextLabel": _as_str(
                selected_site_raw.get("site_context_label"),
                _as_str(selected_site_raw.get("display_name"), display_name),
            ),
            "nearestNamedSiteName": selected_site_raw.get("nearest_named_site_name"),
            "nearestNamedSiteCategory": selected_site_raw.get("nearest_named_site_category"),
            "distanceToNamedSiteKm": _as_nullable_number(
                selected_site_raw.get("distance_to_named_site_km")
            ),
            "anchorPoiId": selected_site_raw.get("anchor_poi_id"),
        })

    return ScenarioMeta.model_validate({
        "cityName": city_name,
        "citySlug": city_slug,
        "runRef": run_ref,
        "totalFacilities": int(_as_number(master_plan.get("total_facilities"))),
        "topologicalVoidRadiusKm": _as_number(
            topo.get("topological_void_radius_m")
        ) / 1000.0,
        "anchorNodeId": _as_str(topo.get("recommended_anchor_node_id")),
        "executionMode": _as_str(
            master_plan.get("execution_mode"), "macro_region_hub_spoke"
        ),
        "coverageRadiusM": _as_number(master_plan.get("coverage_radius_m"), 15000.0),
        "transportCostEurPerTonKm": _as_nullable_number(
            _record(master_plan.get("business_case_context")).get(
                "transport_cost_eur_per_ton_km"
            )
        ),
        "selectedSite": selected_site.model_dump(by_alias=True) if selected_site else None,
        "elevationDataSource": _as_str(topo.get("elevation_data_source"), "synthetic"),
        "elevationSourceCounts": topo.get("elevation_source_counts"),
    })


def build_financial(
    *,
    master_plan: Mapping[str, Any],
    business_case_projection: Mapping[str, Any],
    pareto: Mapping[str, Any] | None,
) -> FinancialProjection:
    fp = _record(master_plan.get("financial_projection"))
    stoch_root = _record(pareto) or _record(fp.get("stochastic_metrics"))
    legacy_stoch = _record(fp.get("stochastic_metrics"))

    def _roi_band() -> StochasticBand:
        block = _record(stoch_root.get("post_tax_roi_pct"))
        return StochasticBand(
            P10=_as_number(
                block.get("P10_pessimistic")
                or legacy_stoch.get("post_tax_roi_P10")
            ),
            P50=_as_number(
                block.get("P50_expected")
                or legacy_stoch.get("post_tax_roi_P50")
                or fp.get("post_tax_roi_pct")
            ),
            P90=_as_number(
                block.get("P90_optimistic")
                or legacy_stoch.get("post_tax_roi_P90")
            ),
        )

    def _capex_band() -> StochasticBand:
        block = _record(stoch_root.get("projected_capex_eur"))
        return StochasticBand(
            P10=_as_number(block.get("P10_optimistic")),
            P50=_as_number(
                block.get("P50_expected") or fp.get("projected_capex_eur")
            ),
            P90=_as_number(block.get("P90_pessimistic")),
        )

    raw_band = _as_str(
        fp.get("marketability_band")
        or _record(business_case_projection.get("summary")).get("marketability_band"),
        "standard",
    )
    if "premium" in raw_band:
        normalized_band = "premium"
    elif "favourable" in raw_band:
        normalized_band = "favourable"
    else:
        normalized_band = "standard"

    dcf = _record(business_case_projection.get("dcf_analysis"))
    dcf_stoch_irr = _record(dcf.get("stochastic_irr")) if dcf else {}
    dcf_stoch_npv = _record(dcf.get("stochastic_npv")) if dcf else {}

    stochastic_irr = None
    if dcf_stoch_irr:
        stochastic_irr = StochasticBand(
            P10=_as_number(dcf_stoch_irr.get("P10")),
            P50=_as_number(dcf_stoch_irr.get("P50")),
            P90=_as_number(dcf_stoch_irr.get("P90")),
        )

    stochastic_npv = None
    if dcf_stoch_npv:
        stochastic_npv = StochasticBand(
            P10=_as_number(dcf_stoch_npv.get("P10")),
            P50=_as_number(dcf_stoch_npv.get("P50")),
            P90=_as_number(dcf_stoch_npv.get("P90")),
        )

    cash_flow_series: list[DCFCashFlowYear] | None = None
    raw_series = dcf.get("cash_flow_series") if dcf else None
    if isinstance(raw_series, list) and raw_series:
        cash_flow_series = []
        for row in raw_series:
            row_dict = _record(row)
            phase = _as_str(row_dict.get("phase"), "Operations")
            if phase not in ("DEVEX", "CAPEX", "Operations"):
                phase = "Operations"
            cash_flow_series.append(DCFCashFlowYear(
                year=int(_as_number(row_dict.get("year"))),
                label=_as_str(row_dict.get("label")),
                phase=phase,
                netCf=_as_number(row_dict.get("net_cf")),
                discountedCf=_as_number(row_dict.get("discounted_cf")),
                cumulativePv=_as_number(row_dict.get("cumulative_pv")),
            ))

    return FinancialProjection.model_validate({
        "totalSiteValue": _as_number(fp.get("total_site_value")),
        "estimatedGdv": _as_number(
            _record(business_case_projection.get("site_development_projection")).get(
                "estimated_gdv"
            )
        ),
        "projectedCapexEur": _as_number(fp.get("projected_capex_eur")),
        "projectedOpexEur": _as_number(fp.get("projected_opex_eur")),
        "projectedRevenueEur": _as_number(fp.get("projected_revenue_eur")),
        "postTaxRoiPct": _as_number(fp.get("post_tax_roi_pct")),
        "postTaxProfitEur": _as_number(fp.get("post_tax_profit_eur")),
        "stochasticRoi": _roi_band().model_dump(),
        "stochasticCapex": _capex_band().model_dump(),
        "siteDevelopmentScore": _as_number(fp.get("site_development_score")),
        "marketabilityBand": normalized_band,
        "irrPct": _as_nullable_number(dcf.get("irr_pct")) if dcf else None,
        "npvEur": _as_nullable_number(dcf.get("npv_eur")) if dcf else None,
        "paybackYears": _as_nullable_number(dcf.get("payback_years")) if dcf else None,
        "stochasticIrr": stochastic_irr.model_dump() if stochastic_irr else None,
        "stochasticNpv": stochastic_npv.model_dump() if stochastic_npv else None,
        "cashFlowSeries": (
            [row.model_dump(by_alias=True) for row in cash_flow_series]
            if cash_flow_series is not None
            else None
        ),
    })


def build_pricing(
    *,
    business_context: Mapping[str, Any],
    master_plan: Mapping[str, Any],
) -> PricingContext:
    ctx = _record(business_context.get("pricing_context")) or _record(
        _record(master_plan.get("business_case_context")).get("pricing_context")
    )
    tax_raw = _as_number(ctx.get("corporate_tax_rate_pct"), 0.17)
    return PricingContext.model_validate({
        "electricityPriceEurMwh": _as_number(ctx.get("electricity_price_eur_mwh"), 175.0),
        "co2PriceEurTon": _as_number(ctx.get("co2_price_eur_ton"), 85.0),
        "heatPriceEurMwh": _as_number(ctx.get("heat_price_eur_mwh"), 35.0),
        "corporateTaxRatePct": tax_raw if tax_raw > 1 else tax_raw * 100.0,
        "ragAssisted": bool(ctx.get("rag_assisted", False)),
        "primaryGateFeeEurTon": _as_nullable_number(
            _record(business_context.get("synthetic_market_context")).get(
                "primary_servicing_cost_eur_sqm",
                _record(business_context.get("synthetic_market_context")).get(
                    "primary_servicing_cost_eur_sqm"
                ),
            )
        ),
        "secondaryGateFeeEurTon": _as_nullable_number(
            _record(business_context.get("synthetic_market_context")).get(
                "secondary_servicing_cost_eur_sqm",
                _record(business_context.get("synthetic_market_context")).get(
                    "secondary_servicing_cost_eur_sqm"
                ),
            )
        ),
    })


def _parse_market_graph(raw_section: str | None) -> MarketGraphModel | None:
    if not raw_section:
        return None
    pattern = re.compile(r"\((.+?)\)\s*-\[(.+?)\]->\s*\((.+?)\)")
    triplets: list[MarketRelationTriplet] = []
    for line in raw_section.splitlines():
        m = pattern.search(line)
        if m:
            triplets.append(MarketRelationTriplet(
                subject=m.group(1).strip(),
                predicate=m.group(2).strip(),
                object=m.group(3).strip(),
                raw=m.group(0),
            ))
    return MarketGraphModel(triplets=triplets, rawSection=raw_section)


def build_cognitive(
    *,
    agent_reports: Mapping[str, Any],
    verdict: Mapping[str, Any],
    transcript: list[Any] | None,
) -> CognitiveBoardModel:
    tribunal = _record(agent_reports.get("debate_tribunal"))
    tribunal_data = _record(tribunal.get("data"))
    logistics = _record(agent_reports.get("logistics_agent"))
    chemistry = _record(agent_reports.get("chemistry_agent"))

    cfo = AgentVerdict(
        agentName="CFO Agent",
        recommendation=_as_str(tribunal_data.get("cfo_final_position"), "CONDITIONAL"),
        summary=_as_str(tribunal.get("summary"))[:500],
        status=_map_agent_status(tribunal.get("status")),
    )
    risk = AgentVerdict(
        agentName="Risk Agent",
        recommendation=_as_str(tribunal_data.get("risk_final_position"), "CONDITIONAL"),
        summary=_as_str(tribunal.get("summary"))[:500],
        status=_map_agent_status(tribunal.get("status")),
    )
    logistics_v = AgentVerdict(
        agentName=_as_str(logistics.get("agent_name"), "Logistics Agent"),
        recommendation=(
            "PROCEED" if logistics.get("status") == "ok" else "CONDITIONAL"
        ),
        summary=_as_str(logistics.get("summary"))[:500],
        status=_map_agent_status(logistics.get("status")),
    )
    chemistry_v = AgentVerdict(
        agentName=_as_str(chemistry.get("agent_name"), "Chemistry Agent"),
        recommendation=(
            "PROCEED" if chemistry.get("status") == "ok" else "CONDITIONAL"
        ),
        summary=_as_str(chemistry.get("summary"))[:500],
        status=_map_agent_status(chemistry.get("status")),
    )

    field_ops: list[FieldOperationsTask] = []
    for task in verdict.get("field_operations_tasks", []) or []:
        task_record = _record(task)
        field_ops.append(FieldOperationsTask(
            target=_as_str(task_record.get("target"), "Unknown"),
            coordinates=_as_str(task_record.get("coordinates"), "Unknown"),
            action=_as_str(task_record.get("action")),
        ))

    investment_verdict = InvestmentVerdictModel(
        consensus=_as_str(verdict.get("recommendation"), "CONDITIONAL"),
        consensusReached=bool(verdict.get("consensus_reached", False)),
        roundsCompleted=int(_as_number(verdict.get("rounds_completed"))),
        cfoFinalPosition=_as_str(verdict.get("cfo_final_position"), "PROCEED"),
        riskFinalPosition=_as_str(verdict.get("risk_final_position"), "HALT"),
        fieldOperationsTasks=field_ops,
    )

    debate: list[DebateRound] = []
    transcript_list = transcript if isinstance(transcript, list) else []
    for row in transcript_list[:6]:
        row_record = _record(row)
        role_raw = _as_str(row_record.get("role"), "cfo").lower()
        role = "risk" if role_raw == "risk" else "cfo"
        round_tasks: list[FieldOperationsTask] = []
        for task in row_record.get("field_operations_tasks", []) or []:
            task_record = _record(task)
            round_tasks.append(FieldOperationsTask(
                target=_as_str(task_record.get("target"), "Unknown"),
                coordinates=_as_str(task_record.get("coordinates"), "Unknown"),
                action=_as_str(task_record.get("action")),
            ))
        debate.append(DebateRound(
            round=int(_as_number(row_record.get("round"))),
            role=role,
            recommendation=_as_str(row_record.get("recommendation"), "PROCEED"),
            argumentSnippet=_as_str(row_record.get("argument"))[:300],
            dataCitations=list(row_record.get("data_citations") or []),
            fieldOperationsTasks=round_tasks,
        ))

    raw_section = (
        _record(_record(agent_reports.get("land_intel_agent")).get("data")).get(
            "market_dynamics_section"
        )
        or _record(_record(agent_reports.get("data_agent")).get("data")).get(
            "market_dynamics_section"
        )
    )
    market_graph = _parse_market_graph(_as_str(raw_section) or None)

    return CognitiveBoardModel(
        cfoAgent=cfo,
        riskAgent=risk,
        logisticsAgent=logistics_v,
        chemistryAgent=chemistry_v,
        investmentVerdict=investment_verdict,
        debateTranscript=debate,
        marketGraph=market_graph,
    )


def build_tribunal_summary(
    *,
    agent_reports: Mapping[str, Any],
    verdict: Mapping[str, Any],
    final_memo: str | None,
) -> TribunalSummary:
    tribunal = _record(agent_reports.get("debate_tribunal"))
    status = _normalize_stage_status(tribunal.get("status"))
    cfo_position = verdict.get("cfo_final_position")
    risk_position = verdict.get("risk_final_position")
    verdict_recommendation = verdict.get("recommendation")
    top_objections: list[str] = []
    risk_alerts = verdict.get("risk_alerts") or []
    if isinstance(risk_alerts, list):
        for alert in risk_alerts:
            if isinstance(alert, str) and alert.strip():
                top_objections.append(alert.strip())
    consensus_status = (
        "consensus_reached"
        if verdict.get("consensus_reached")
        else "open" if status == "completed" else "pending"
    )
    return TribunalSummary(
        status=status,
        verdict=_as_str(verdict_recommendation) or None,
        consensusStatus=consensus_status,
        cfoPosition=_as_str(cfo_position) or None,
        riskPosition=_as_str(risk_position) or None,
        topObjections=top_objections[:3],
        memoAvailable=bool(final_memo),
        memoSnippet=_summarize_memo(final_memo),
        lastUpdated=_as_str(tribunal.get("updated_at")) or None,
    )


def build_run_stages(
    *,
    run_status: Mapping[str, Any],
    land_intel: LandIntelSummary,
    tribunal_summary: TribunalSummary,
) -> list[RunStageStatus]:
    pipeline_state = _normalize_stage_status(run_status.get("workflow_state") or run_status.get("status"))
    stages = [
        RunStageStatus(
            stage="pipeline",
            label="Spatial Pipeline",
            status=pipeline_state,
            detail=_as_str(run_status.get("message")) or _as_str(pipeline_state),
            updatedAt=_as_str(run_status.get("updated_at")) or None,
            degradedReason=None,
        ),
        RunStageStatus(
            stage="landintel",
            label="LandIntel Discovery",
            status=land_intel.status,
            detail=land_intel.headline or land_intel.status,
        ),
        RunStageStatus(
            stage="tribunal",
            label="Tribunal Review",
            status=tribunal_summary.status,
            detail=(
                tribunal_summary.verdict
                or tribunal_summary.consensus_status
                or tribunal_summary.status
            ),
        ),
    ]
    return stages


def build_provenance(
    *,
    bundle: Mapping[str, Any],
    run_manifest: Mapping[str, Any],
    candidate_registry: CandidateRegistrySummary,
) -> ProvenanceSummary:
    provider_overrides = _record(run_manifest.get("provider_overrides"))
    raw_artifacts = bundle.get("paths") or {}
    artifacts_used: list[str] = []
    if isinstance(raw_artifacts, dict):
        for key, value in raw_artifacts.items():
            if value:
                artifacts_used.append(str(key))

    provider_health_raw = []
    if isinstance(provider_overrides.get("providers"), dict):
        for name, configured in provider_overrides["providers"].items():
            provider_health_raw.append(ProviderAvailability(
                provider=str(name),
                configured=bool(configured),
                status="completed" if configured else "idle",
                message="",
            ))

    discovery_total = candidate_registry.counts.total or 0
    if candidate_registry.counts.approved > 0:
        evidence_mode = "canonical + approved discoveries"
    elif candidate_registry.counts.total > 0:
        evidence_mode = "canonical + staged discoveries"
    elif discovery_total > 0:
        evidence_mode = "canonical + inventory-grounded LandIntel"
    else:
        evidence_mode = "canonical only"

    optimizer_input_mode = (
        "approved_discoveries"
        if candidate_registry.counts.approved > 0
        else "canonical_inventory"
    )

    site_block = _record(provider_overrides.get("site"))
    anchor_input = None
    if site_block.get("lat") is not None and site_block.get("lon") is not None:
        anchor_input = AnchorInput(
            lat=_as_number(site_block.get("lat")),
            lon=_as_number(site_block.get("lon")),
        )
    master_plan = _record(bundle.get("master_plan"))
    selected_site = _record(master_plan.get("selected_site"))
    anchor_snap = None
    if selected_site:
        anchor_snap = AnchorSnap(
            nodeId=_as_str(selected_site.get("node_id")),
            lat=_as_number(
                selected_site.get("snapped_wgs84_lat")
                or selected_site.get("input_wgs84_lat")
            ),
            lon=_as_number(
                selected_site.get("snapped_wgs84_lon")
                or selected_site.get("input_wgs84_lon")
            ),
            nearestNamedSiteName=selected_site.get("nearest_named_site_name"),
        )

    graph_preflight_raw = _record(run_manifest.get("graph_preflight"))
    graph_preflight = None
    if graph_preflight_raw:
        graph_preflight = GraphPreflight(
            status=_as_str(graph_preflight_raw.get("status")) or None,
            expectedBackend=_as_str(graph_preflight_raw.get("expectedBackend"))
            or _as_str(graph_preflight_raw.get("expected_backend"))
            or None,
            fallbackBackend=_as_str(graph_preflight_raw.get("fallbackBackend"))
            or _as_str(graph_preflight_raw.get("fallback_backend"))
            or None,
            reason=_as_str(graph_preflight_raw.get("reason")) or None,
            cacheReusePossible=graph_preflight_raw.get("cacheReusePossible")
            or graph_preflight_raw.get("cache_reuse_possible"),
        )

    return ProvenanceSummary(
        evidenceMode=evidence_mode,
        optimizerInputMode=optimizer_input_mode,
        anchorInput=anchor_input,
        anchorSnap=anchor_snap,
        artifactsUsed=artifacts_used,
        providerAvailability=provider_health_raw,
        knownDegradations=[],
        providerHealth=provider_health_raw or None,
        graphPreflight=graph_preflight,
        topologyBackendExpected=(
            graph_preflight.expected_backend if graph_preflight else None
        ),
    )


def _extract_seasonality(raw: Any) -> SeasonalityProfile | None:
    if not isinstance(raw, dict):
        return None
    monthly_raw = raw.get("monthly_index")
    if not isinstance(monthly_raw, list) or len(monthly_raw) != 12:
        return None
    monthly = []
    for value in monthly_raw:
        f = _as_number(value, 1.0)
        monthly.append(f)
    method_raw = _as_str(raw.get("verification_method"), "default")
    method = method_raw if method_raw in ("category_prior", "kg_blended", "degraded") else "default"
    peak = _as_number(raw.get("peak_month"), 1.0)
    trough = _as_number(raw.get("trough_month"), 1.0)
    return SeasonalityProfile(
        monthlyIndex=monthly,
        confidence=_as_number(raw.get("confidence")),
        verificationMethod=method,
        peakMonth=int(peak) if 1 <= peak <= 12 else 1,
        troughMonth=int(trough) if 1 <= trough <= 12 else 1,
        category=_as_str(raw.get("category")),
        countryIso2=(_as_str(raw.get("country_iso2")) or None),
        notes=(_as_str(raw.get("notes")) or None),
    )


def _extract_verification(raw: Any) -> VerificationBlock | None:
    if not isinstance(raw, dict):
        return None
    label_raw = _as_str(raw.get("satellite_match"), "uncertain")
    label = label_raw if label_raw in ("likely_present", "absent") else "uncertain"
    method_raw = _as_str(raw.get("verification_method"), "offline_default")
    method = method_raw if method_raw in ("satellite_vlm", "degraded") else "offline_default"
    return VerificationBlock(
        satelliteMatch=label,
        detectedFootprintM2=_as_nullable_number(raw.get("detected_footprint_m2")),
        imageId=_as_str(raw.get("image_id")),
        capturedAt=(_as_str(raw.get("captured_at")) or None),
        thumbnailUrl=(_as_str(raw.get("thumbnail_url")) or None),
        verificationMethod=method,
        notes=(_as_str(raw.get("notes")) or None),
    )


def build_candidate_registry(
    candidate_registry_raw: Any,
) -> CandidateRegistrySummary:
    registry = _record(candidate_registry_raw)
    raw_candidates = registry.get("candidates") if isinstance(registry, dict) else []
    candidates: list[DiscoveryCandidate] = []
    counts = {"total": 0, "approved": 0, "rejected": 0, "needs_review": 0, "pending_review": 0}
    if isinstance(raw_candidates, list):
        for entry in raw_candidates:
            entry_record = _record(entry)
            approval = _approval_state(entry_record.get("approval_state"))
            candidates.append(DiscoveryCandidate(
                candidateId=_as_str(entry_record.get("candidate_id")),
                companyName=_as_str(entry_record.get("company_name")),
                category=_as_str(entry_record.get("category")),
                locationLabel=_as_str(entry_record.get("location_label")),
                lat=_as_nullable_number(entry_record.get("lat")),
                lon=_as_nullable_number(entry_record.get("lon")),
                estimatedWasteTonsMonthly=_as_nullable_number(
                    entry_record.get("estimated_gdv")
                ),
                wasteRelevance=_as_nullable_number(
                    entry_record.get("land_relevance_score")
                ),
                confidence=_as_nullable_number(entry_record.get("confidence_score")),
                priority=_priority_from_score(
                    _as_nullable_number(entry_record.get("confidence_score"))
                ),
                approvalState=approval,
                sourceType=_as_str(entry_record.get("source_type")),
                provider=_as_str(entry_record.get("provider")),
                evidenceLink=(_as_str(entry_record.get("evidence_link")) or None),
                matchedQueries=list(entry_record.get("matched_queries") or []),
                treatability=(_as_str(entry_record.get("treatability")) or None),
                handlingDifficulty=(
                    _as_str(entry_record.get("handling_difficulty")) or None
                ),
                reasoning=_as_str(entry_record.get("reasoning")),
                verification=_extract_verification(entry_record.get("verification")),
                demandSeasonality=_extract_seasonality(
                    entry_record.get("demand_seasonality")
                ),
            ))
            counts["total"] += 1
            counts[approval] = counts.get(approval, 0) + 1

    schema_version_block = None
    if isinstance(registry, dict) and isinstance(
        registry.get("schema_version_validation"), dict
    ):
        sv = registry["schema_version_validation"]
        schema_version_block = CandidateRegistrySchemaVersion(
            accepted=bool(sv.get("accepted", True)),
            observed=_as_str(sv.get("observed")) or None,
            reason=_as_str(sv.get("reason")) or None,
            knownVersions=list(sv.get("known_versions") or []) or None,
        )

    return CandidateRegistrySummary(
        status=_normalize_stage_status(registry.get("status")) if isinstance(registry, dict) else "idle",
        generatedAt=_as_str(registry.get("generated_at")) or None if isinstance(registry, dict) else None,
        providerMessage=_as_str(registry.get("provider_message")) or None if isinstance(registry, dict) else None,
        candidates=candidates,
        counts=CandidateRegistryCounts.model_validate({
            "total": counts["total"],
            "approved": counts["approved"],
            "rejected": counts["rejected"],
            "needsReview": counts["needs_review"],
            "pendingReview": counts["pending_review"],
        }),
        schemaVersion=schema_version_block,
    )


def build_land_intel(
    *,
    poi_registry: Mapping[str, Any],
    candidate_registry: CandidateRegistrySummary,
    llm_status: Mapping[str, Any],
) -> LandIntelSummary:
    matched_sites_raw: list[Any] = []
    if isinstance(poi_registry.get("named_sites"), list):
        matched_sites_raw = list(poi_registry["named_sites"])

    matched_sites: list[DiscoverySite] = []
    for site in matched_sites_raw:
        site_record = _record(site)
        matched_sites.append(DiscoverySite(
            sourceId=_as_str(site_record.get("source_id") or site_record.get("node_id")),
            name=_as_str(site_record.get("name")),
            category=_as_str(site_record.get("category"), "industrial_land"),
            lat=_as_number(site_record.get("wgs84_lat")),
            lon=_as_number(site_record.get("wgs84_lon")),
            distanceKm=_as_nullable_number(site_record.get("distance_km")),
            matchedQueries=list(site_record.get("matched_queries") or []),
            sourceType=_as_str(site_record.get("source_type"), "named_site"),
            confidence=_as_nullable_number(site_record.get("confidence")),
            priority=_as_str(site_record.get("priority")) or None,
            approvalState=None,
            evidenceLink=_as_str(site_record.get("evidence_link")) or None,
            reasoning=_as_str(site_record.get("reasoning")) or None,
        ))

    total = len(matched_sites) + candidate_registry.counts.total
    headline = (
        f"{total} sites discovered ({candidate_registry.counts.approved} approved)"
        if total
        else "No discoveries yet — run LandIntel."
    )

    return LandIntelSummary(
        status=(
            "completed" if total > 0 else "idle"
        ),
        headline=headline,
        counts=LandIntelCounts.model_validate({
            "totalSites": total,
            "matchedNamedSites": len(matched_sites),
            "supplementalSites": 0,
            "stagedCandidates": candidate_registry.counts.total,
            "approvedCandidates": candidate_registry.counts.approved,
        }),
        querySummaries=[],
        matchedSites=matched_sites,
        supplementalSites=[],
        providerAvailability=[],
    )


def build_anchored_summary(
    *,
    meta: ScenarioMeta,
    financial: FinancialProjection,
    land_intel: LandIntelSummary,
    tribunal_summary: TribunalSummary,
    provenance: ProvenanceSummary,
) -> AnchoredSummary:
    verdict_lower = (tribunal_summary.verdict or "").lower()
    badge = (
        "proceed"
        if verdict_lower == "proceed"
        else "conditional" if verdict_lower == "conditional"
        else "halt" if verdict_lower == "halt"
        else "analysis"
    )
    next_actions: list[str] = []
    if tribunal_summary.status != "completed":
        next_actions.append("Run tribunal review")
    if land_intel.counts.approved_candidates == 0 and land_intel.counts.staged_candidates > 0:
        next_actions.append("Approve staged LandIntel candidates")
    if not next_actions:
        next_actions.append("Review investment memo")

    return AnchoredSummary(
        executiveSummary=(
            f"Anchored run for {meta.city_name} (POI={meta.anchor_node_id or 'n/a'}) — "
            f"ROI P50 {financial.stochastic_roi.P50:.1f}%, CAPEX "
            f"€{financial.projected_capex_eur / 1e6:.1f}M."
        ),
        whyAnchored=(
            f"Anchored single-site mode selected. Coverage radius "
            f"{meta.coverage_radius_m / 1000:.1f} km."
        ),
        landIntelDelta=land_intel.headline,
        tribunalDelta=(
            tribunal_summary.verdict or tribunal_summary.consensus_status or "pending"
        ),
        recommendationBadge=badge,
        nextActions=next_actions,
    )


def build_quality_signals(
    bundle: Mapping[str, Any],
) -> QualitySignals | None:
    site_dashboard = _record(bundle.get("site_dashboard_quality"))
    if not site_dashboard:
        return None
    return QualitySignals(
        discoveryConfidence=_as_number(site_dashboard.get("discovery_confidence")),
        financialAssumptionConfidence=_as_number(
            site_dashboard.get("financial_assumption_confidence")
        ),
        spatialGraphConfidence=_as_number(site_dashboard.get("spatial_graph_confidence")),
        tribunalConfidence=_as_number(site_dashboard.get("tribunal_confidence")),
        overallResultConfidence=_as_number(
            site_dashboard.get("overall_result_confidence")
        ),
        executionStatus=_as_str(site_dashboard.get("execution_status"), "unknown"),
        resultQualityStatus=_as_str(
            site_dashboard.get("result_quality_status"), "unknown"
        ),
        basis=site_dashboard.get("basis"),
    )


# ---------------------------------------------------------------------------
# Top-level entry point
# ---------------------------------------------------------------------------


def build_dashboard_payload_dto(
    *,
    bundle: Mapping[str, Any],
    llm_status: Mapping[str, Any] | None = None,
) -> DashboardPayload:
    """Compose the full typed DashboardPayload from a raw run bundle.

    The ``bundle`` shape matches the existing ``get_dashboard_raw`` output
    (the same dict the legacy ``/api/v1/dashboard`` endpoint returns).
    The typed endpoint passes that dict here unchanged.
    """
    master_plan = _record(bundle.get("master_plan"))
    business_case_projection = _record(bundle.get("business_case_projection"))
    pareto = _record(bundle.get("sensitivity_pareto"))
    topo = _record(bundle.get("topological_insights"))
    business_context = _record(bundle.get("business_context"))
    run_manifest = _record(bundle.get("run_manifest"))
    run_status = _record(bundle.get("run_status"))
    agent_reports = _record(bundle.get("agent_reports"))
    verdict = _record(bundle.get("investment_verdict"))
    transcript_raw = bundle.get("debate_transcript")
    candidate_registry_raw = bundle.get("maps_candidate_registry")
    final_memo = bundle.get("final_memo")
    poi_registry = _record(bundle.get("poi_registry"))

    city_name = _as_str(bundle.get("city_name"))
    city_slug = _as_str(bundle.get("city_slug"))
    run_ref = _as_str(bundle.get("run_ref"), "none")

    meta = build_meta(
        city_name=city_name,
        city_slug=city_slug,
        run_ref=run_ref,
        master_plan=master_plan,
        topo=topo,
    )
    financial = build_financial(
        master_plan=master_plan,
        business_case_projection=business_case_projection,
        pareto=pareto,
    )
    pricing = build_pricing(
        business_context=business_context,
        master_plan=master_plan,
    )
    cognitive = build_cognitive(
        agent_reports=agent_reports,
        verdict=verdict,
        transcript=transcript_raw if isinstance(transcript_raw, list) else None,
    )
    candidate_registry = build_candidate_registry(candidate_registry_raw)
    tribunal_summary = build_tribunal_summary(
        agent_reports=agent_reports,
        verdict=verdict,
        final_memo=_as_str(final_memo) if final_memo else None,
    )
    land_intel = build_land_intel(
        poi_registry=poi_registry,
        candidate_registry=candidate_registry,
        llm_status=llm_status or {},
    )
    provenance = build_provenance(
        bundle=bundle,
        run_manifest=run_manifest,
        candidate_registry=candidate_registry,
    )
    run_stages = build_run_stages(
        run_status=run_status,
        land_intel=land_intel,
        tribunal_summary=tribunal_summary,
    )
    anchored_summary = build_anchored_summary(
        meta=meta,
        financial=financial,
        land_intel=land_intel,
        tribunal_summary=tribunal_summary,
        provenance=provenance,
    )
    quality_signals = build_quality_signals(bundle)

    return DashboardPayload(
        meta=meta,
        mapPoints=[],
        mapArcs=[],
        pricing=pricing,
        financial=financial,
        cognitive=cognitive,
        temporalPhases=[],
        devex=None,
        # Phase-2 — the gas-upgrading transformer lives in the frontend
        # (CSV parser). The backend ships defaults so the contract is
        # always valid; the BFF/legacy loader can overwrite this block
        # with the parsed values until the Python port lands.
        gasUpgrading=GasUpgradingContext(
            techNote="Servicing / site-works context; overwritten by the BFF/legacy loader when parsed values are available",
        ),
        runStages=run_stages,
        provenance=provenance,
        anchoredSummary=anchored_summary,
        landintel=land_intel,
        tribunalSummary=tribunal_summary,
        candidateRegistry=candidate_registry,
        qualitySignals=quality_signals,
        generatedAt=datetime.now(UTC).isoformat().replace("+00:00", "Z"),
        partial=True,
    )
