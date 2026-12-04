"""Site-scoped preview, dashboard, and what-if helpers for anchored runs."""
from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from src.agentic_layer.land_heuristics import infer_land_plan
from src.api.scenario_registry import (
    GLOBAL_DEFAULT_OPERATING_PROFILE,
    get_scenario_definition,
    list_scenarios,
    resolve_site_operating_profile,
)
from src.config.settings import build_anchor_bbox


def _now_iso() -> str:
    return datetime.now(UTC).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def _parse_market_graph(raw_section: str) -> dict[str, Any]:
    """Parse '(A) -[REL]-> (B)' lines into a structured market graph."""
    import re
    triplets = []
    pattern = re.compile(r'\((.+?)\)\s*-\[(.+?)\]->\s*\((.+?)\)')
    for line in raw_section.splitlines():
        m = pattern.search(line)
        if m:
            triplets.append({"subject": m.group(1).strip(), "predicate": m.group(2).strip(), "object": m.group(3).strip(), "raw": m.group(0)})
    return {"triplets": triplets, "rawSection": raw_section}


def _support_state(ok: bool, *, degraded: bool = False) -> str:
    if ok and not degraded:
        return "supported"
    if ok and degraded:
        return "degraded"
    return "unsupported"


def _derive_support_tier(
    *,
    physical_coverage: str,
    discovery_coverage: str,
    knowledge_coverage: str,
    commercial_coverage: str,
) -> str:
    if physical_coverage != "supported":
        return "physical_only"
    if discovery_coverage == knowledge_coverage == commercial_coverage == "supported":
        return "full_supported"
    if discovery_coverage in {"supported", "degraded"}:
        return "degraded_supported"
    return "physical_only"


def assess_site_coverage(
    *,
    scenario_id: str | None,
    site: dict[str, Any],
    provider_health: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    operating_profile = resolve_site_operating_profile(scenario_id, site)
    provider_health = list(provider_health or [])
    google_ready = any(
        item.get("provider") == "Google Places" and str(item.get("status", "")).lower() in {"ready", "completed", "ok"}
        for item in provider_health
    )
    web_ready = any(
        "Search" in str(item.get("provider", "")) and str(item.get("status", "")).lower() in {"ready", "completed", "ok"}
        for item in provider_health
    )
    knowledge_mode = str(operating_profile.get("knowledgeMode", GLOBAL_DEFAULT_OPERATING_PROFILE["knowledgeMode"]))
    has_strong_commercial = str(operating_profile.get("commercialSupport", "degraded")) == "strong"
    discovery_coverage = _support_state(google_ready or web_ready, degraded=not google_ready and web_ready)
    knowledge_coverage = _support_state(True, degraded=knowledge_mode != "regional_ground_truth")
    commercial_coverage = _support_state(True, degraded=not has_strong_commercial)
    physical_coverage = "supported"

    degradation_codes: list[str] = []
    warnings: list[str] = []
    if discovery_coverage != "supported":
        degradation_codes.append("MAPS_PROVIDER_UNAVAILABLE")
        warnings.append("Maps sourcing is degraded. Discovery may rely on web evidence and deterministic templates.")
    if knowledge_mode != "regional_ground_truth":
        degradation_codes.append("RAG_EXTRAPOLATION_ONLY")
        warnings.append("Historical knowledge is being transferred from prior documents, not treated as local ground truth.")
    if not has_strong_commercial:
        degradation_codes.append("GEO_UNSUPPORTED_COMMERCIAL")
        warnings.append("Commercial inputs are using the global default operating profile for this geography.")

    return {
        "supportTier": _derive_support_tier(
            physical_coverage=physical_coverage,
            discovery_coverage=discovery_coverage,
            knowledge_coverage=knowledge_coverage,
            commercial_coverage=commercial_coverage,
        ),
        "physicalCoverage": physical_coverage,
        "discoveryCoverage": discovery_coverage,
        "knowledgeCoverage": knowledge_coverage,
        "commercialCoverage": commercial_coverage,
        "degradationCodes": degradation_codes,
        "warnings": warnings,
        "operatingProfile": operating_profile,
    }


def build_site_preview_response(
    *,
    scenario_id: str | None,
    site: dict[str, Any],
    search_radius_km: float,
    provider_health: list[dict[str, Any]] | None = None,
    enable_rag: bool = True,
) -> dict[str, Any]:
    bbox = build_anchor_bbox((float(site["lat"]), float(site["lon"])), radius_km=float(search_radius_km))
    coverage = assess_site_coverage(scenario_id=scenario_id, site=site, provider_health=provider_health)
    scenario = get_scenario_definition(scenario_id)
    discovery_plan = infer_land_plan(
        anchor_site={"lat": float(site["lat"]), "lon": float(site["lon"])},
        radius_km=float(search_radius_km),
        locality_label=str(site.get("label", "")).strip() or scenario.default_anchor_label or "Anchored site",
        enable_rag=enable_rag,
    )
    return {
        "site": {
            "label": str(site.get("label", "")).strip() or scenario.default_anchor_label or "Anchored site",
            "lat": float(site["lat"]),
            "lon": float(site["lon"]),
            "sourceType": str(site.get("source_type", "manual_coordinates")),
            "sourceValue": str(site.get("source_value", "")),
            "searchRadiusKm": float(search_radius_km),
            "bbox": bbox,
        },
        "coverage": coverage,
        "discoveryPlan": discovery_plan,
        "providers": provider_health or [],
        "presetOptions": list_scenarios(),
        "generatedAt": _now_iso(),
    }


def _provider_health_lookup(items: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    return {str(item.get("provider", "")): item for item in items}


def _site_from_run_bundle(bundle: dict[str, Any]) -> dict[str, Any]:
    site_meta = dict(bundle.get("site", {}))
    anchor_input = dict(site_meta.get("anchorInput") or {})
    return {
        "label": site_meta.get("anchorLabel") or "Anchored site",
        "lat": float(anchor_input.get("lat", 0.0) or 0.0),
        "lon": float(anchor_input.get("lon", 0.0) or 0.0),
        "sourceType": "manual_coordinates",
        "sourceValue": "",
        "searchRadiusKm": float(site_meta.get("searchRadiusKm") or 0.0),
        "bbox": site_meta.get("bbox"),
    }


def _extract_map_data(bundle: dict[str, Any]) -> dict[str, Any]:
    master_plan = bundle.get("master_plan") or {}
    poi_registry = bundle.get("poi_registry") or {}
    selected_site = (master_plan.get("selected_site") or {}) if isinstance(master_plan, dict) else {}
    sources = []
    for site in poi_registry.get("named_sites", []) if isinstance(poi_registry, dict) else []:
        if not isinstance(site, dict):
            continue
        sources.append(
            {
                "id": str(site.get("source_id") or site.get("node_id") or ""),
                "name": str(site.get("name", "")).strip(),
                "category": str(site.get("category", "unknown")),
                "lat": float(site.get("wgs84_lat", 0.0) or 0.0),
                "lon": float(site.get("wgs84_lon", 0.0) or 0.0),
                "capacityTons": float(site.get("capacity", 0.0) or 0.0),
                "provider": str(site.get("source_file", "")),
                "landIntelDiscovered": bool(site.get("land_intel_discovered", False)),
                "mapsCandidatePromoted": bool(site.get("maps_candidate_promoted", False)),
            }
        )
    facilities = []
    for facility in master_plan.get("facilities", []) if isinstance(master_plan, dict) else []:
        if not isinstance(facility, dict):
            continue
        facilities.append(
            {
                "nodeId": str(facility.get("node_id", "")),
                "name": str(facility.get("display_name", "")),
                "lat": float(facility.get("wgs84_lat", 0.0) or 0.0),
                "lon": float(facility.get("wgs84_lon", 0.0) or 0.0),
                "role": str(facility.get("facility_type", "satellite")),
                "rank": facility.get("rank"),
            }
        )
    anchor = {
        "nodeId": str(selected_site.get("node_id", "")),
        "inputLat": float(selected_site.get("input_wgs84_lat", 0.0) or 0.0),
        "inputLon": float(selected_site.get("input_wgs84_lon", 0.0) or 0.0),
        "snappedLat": float(selected_site.get("snapped_wgs84_lat", 0.0) or 0.0),
        "snappedLon": float(selected_site.get("snapped_wgs84_lon", 0.0) or 0.0),
        "nearestNamedSiteName": selected_site.get("nearest_named_site_name"),
        "distanceToNamedSiteKm": selected_site.get("distance_to_named_site_km"),
    }
    return {"anchor": anchor, "sources": sources, "facilities": facilities}


def _extract_discovery(bundle: dict[str, Any]) -> dict[str, Any]:
    candidate_registry = bundle.get("maps_candidate_registry") or {}
    run_manifest = bundle.get("run_manifest") or {}
    if not isinstance(candidate_registry, dict):
        candidate_registry = {}
    return {
        "status": candidate_registry.get("status"),
        "counts": candidate_registry.get("counts", {}),
        "provider": candidate_registry.get("provider", {}),
        "providerHealth": candidate_registry.get("provider_health", []),
        "inventoryFallback": candidate_registry.get("inventory_fallback", {}),
        "inventoryFallbackUsed": candidate_registry.get("inventory_fallback_used", False),
        "discoveryPlan": candidate_registry.get("discovery_plan", {}),
        "graphPreflight": run_manifest.get("graph_preflight", {}),
        "candidates": candidate_registry.get("candidates", []),
        "querySummaries": candidate_registry.get("query_summaries", []),
    }


def _extract_site_development(bundle: dict[str, Any]) -> dict[str, Any]:
    projection = ((bundle.get("business_case_projection") or {}).get("site_development_projection", {})) if isinstance(bundle.get("business_case_projection"), dict) else {}
    facilities = projection.get("facility_predictions", []) if isinstance(projection, dict) else []
    accepted_volume = 0.0
    rejected_volume = 0.0
    limiting = []
    for item in facilities:
        if not isinstance(item, dict):
            continue
        accepted_volume += float(
            item.get("captured_primary_tons", 0.0) or 0.0
        ) + float(
            item.get("captured_secondary_tons", 0.0) or 0.0
        )
        if bool(float(item.get("blended_n_kg_ton", 0.0) or 0.0) > 6.5):
            limiting.append("Nitrogen-loading constraint flagged on this parcel blend.")
    return {
        "estimatedGdv": projection.get("estimated_gdv"),
        "developmentPotentialScore": projection.get("development_potential_score"),
        "acceptedVolumeTons": accepted_volume,
        "rejectedVolumeTons": rejected_volume,
        "toxicityConstraints": limiting,
        "facilityPredictions": facilities,
    }


def _artifact_index(bundle: dict[str, Any]) -> list[dict[str, Any]]:
    paths = bundle.get("paths", {})
    artifacts = []
    if isinstance(paths, dict):
        for key, value in paths.items():
            if isinstance(value, str):
                artifacts.append({"artifactId": key, "path": value, "exists": Path(value).exists()})
    return artifacts


def _number(value: Any) -> float | None:
    try:
        if value in (None, ""):
            return None
        return float(value)
    except Exception:
        return None


def _clamp_confidence(value: float) -> float:
    return max(0.0, min(1.0, float(value)))


def _quality_status(score: float) -> str:
    if score >= 0.80:
        return "high_confidence"
    if score >= 0.55:
        return "medium_confidence"
    if score >= 0.30:
        return "fallback"
    return "insufficient_evidence"


def _build_quality_signals(
    *,
    workflow_state: str,
    discovery: dict[str, Any],
    business_case_projection: dict[str, Any],
    run_manifest: dict[str, Any],
    investment_verdict: dict[str, Any],
    final_memo: Any,
    master_plan: dict[str, Any],
    topological_insights: Any,
) -> dict[str, Any]:
    counts = discovery.get("counts", {}) if isinstance(discovery, dict) else {}
    total_candidates = int(counts.get("total_candidates", 0) or 0)
    provider_candidates = int(counts.get("provider_candidates", 0) or 0)
    synthetic_candidates = int(counts.get("synthetic_candidates", 0) or 0)
    inventory_used = bool(discovery.get("inventoryFallbackUsed") or discovery.get("inventoryFallback", {}).get("inventory_fallback_used"))

    if total_candidates <= 0:
        discovery_confidence = 0.15
    elif provider_candidates > 0:
        discovery_confidence = 0.82
    elif synthetic_candidates > 0:
        discovery_confidence = 0.28
    elif inventory_used:
        discovery_confidence = 0.55
    else:
        discovery_confidence = 0.45

    pricing_context = business_case_projection.get("pricing_context", {}) if isinstance(business_case_projection, dict) else {}
    site_development_projection = business_case_projection.get("site_development_projection", {}) if isinstance(business_case_projection, dict) else {}
    rag_assisted = bool(pricing_context.get("rag_assisted") or site_development_projection.get("rag_assisted"))
    source_confidence = _number(site_development_projection.get("source_confidence") if isinstance(site_development_projection, dict) else None)
    financial_confidence = 0.72 if rag_assisted else 0.42
    if source_confidence is not None:
        financial_confidence = (financial_confidence + _clamp_confidence(source_confidence)) / 2.0
    if not business_case_projection:
        financial_confidence = 0.20

    graph_preflight = run_manifest.get("graph_preflight", {}) if isinstance(run_manifest, dict) else {}
    graph_status = str(graph_preflight.get("status", "")).lower()
    expected_backend = str(graph_preflight.get("expectedBackend") or graph_preflight.get("expected_backend") or "").lower()
    if master_plan and topological_insights:
        spatial_confidence = 0.86
    elif master_plan:
        spatial_confidence = 0.74
    elif graph_status in {"ready", "ok"} or "cache" in expected_backend:
        spatial_confidence = 0.62
    else:
        spatial_confidence = 0.35

    if isinstance(investment_verdict, dict) and investment_verdict.get("recommendation") and final_memo:
        tribunal_confidence = 0.78
    elif final_memo:
        tribunal_confidence = 0.58
    else:
        tribunal_confidence = 0.20

    overall = _clamp_confidence(
        discovery_confidence * 0.30
        + financial_confidence * 0.30
        + spatial_confidence * 0.25
        + tribunal_confidence * 0.15
    )
    execution_status = "completed" if str(workflow_state).lower() in {"completed", "attached", "success"} or bool(master_plan) else str(workflow_state or "unknown")
    return {
        "discoveryConfidence": round(_clamp_confidence(discovery_confidence), 3),
        "financialAssumptionConfidence": round(_clamp_confidence(financial_confidence), 3),
        "spatialGraphConfidence": round(_clamp_confidence(spatial_confidence), 3),
        "tribunalConfidence": round(_clamp_confidence(tribunal_confidence), 3),
        "overallResultConfidence": round(overall, 3),
        "executionStatus": execution_status,
        "resultQualityStatus": _quality_status(overall),
        "basis": {
            "providerCandidates": provider_candidates,
            "inventoryFallbackUsed": inventory_used,
            "syntheticCandidates": synthetic_candidates,
            "ragAssisted": rag_assisted,
            "topologyBackendExpected": graph_preflight.get("expectedBackend") or graph_preflight.get("expected_backend"),
            "tribunalMemoAvailable": bool(final_memo),
        },
    }


def _money_label(value: Any) -> str:
    amount = _number(value)
    if amount is None:
        return "VAN pendiente"
    if abs(amount) >= 1_000_000:
        return f"EUR {amount / 1_000_000:.1f}M"
    if abs(amount) >= 1_000:
        return f"EUR {amount / 1_000:.0f}K"
    return f"EUR {amount:.0f}"


def _pct_label(value: Any) -> str:
    pct = _number(value)
    return "IRR pendiente" if pct is None else f"{pct:.1f}%"


def _category_label(category: str) -> str:
    normalized = str(category or "").strip().lower()
    if normalized == "primary":
        return "primary land parcel"
    if normalized == "secondary":
        return "secondary land parcel"
    return normalized.replace("_", " ") or "land parcel"


def _sensitivity_narratives(sensitivity: Any) -> list[str]:
    if not isinstance(sensitivity, dict) or not sensitivity:
        return ["Financial sensitivity analysis not yet available for this run."]
    narratives: list[str] = []
    candidate_items: list[tuple[str, float]] = []
    for key, value in sensitivity.items():
        if isinstance(value, (int, float)):
            candidate_items.append((str(key), abs(float(value))))
        elif isinstance(value, dict):
            for nested_key, nested_value in value.items():
                if isinstance(nested_value, (int, float)):
                    candidate_items.append((f"{key}.{nested_key}", abs(float(nested_value))))
    for key, _magnitude in sorted(candidate_items, key=lambda item: item[1], reverse=True)[:3]:
        label = key.replace("_", " ").replace(".", " / ")
        narratives.append(f"The driver '{label}' is one of the factors with the greatest impact on the economic case.")
    return narratives or ["Sensitivity analysis exists but exposes no simple numeric drivers to summarise."]


def _build_explainability(
    *,
    site: dict[str, Any],
    map_data: dict[str, Any],
    optimizer: dict[str, Any],
    asset: dict[str, Any],
    business_case: dict[str, Any],
    discovery: dict[str, Any],
    tribunal: dict[str, Any],
) -> dict[str, Any]:
    sources = [item for item in map_data.get("sources", []) if isinstance(item, dict)]
    facilities = [item for item in map_data.get("facilities", []) if isinstance(item, dict)]
    source_counts: dict[str, int] = {}
    for source in sources:
        category = _category_label(str(source.get("category", "")))
        source_counts[category] = source_counts.get(category, 0) + 1

    summary = business_case.get("summary", {}) if isinstance(business_case, dict) else {}
    dcf = business_case.get("dcf_analysis", {}) if isinstance(business_case, dict) else {}
    financial = optimizer.get("financialProjection", {}) if isinstance(optimizer, dict) else {}
    npv = summary.get("npv_eur", dcf.get("npv_eur", financial.get("npv_eur")))
    irr = dcf.get("irr_pct", financial.get("irr_pct", summary.get("post_tax_roi_pct")))
    accepted_tons = asset.get("acceptedVolumeTons") or financial.get("total_site_value")
    provider = discovery.get("provider", {}) if isinstance(discovery, dict) else {}
    candidate_counts = discovery.get("counts", {}) if isinstance(discovery, dict) else {}
    staged_candidates = int(candidate_counts.get("total_candidates", 0) or 0)
    approved_candidates = int(candidate_counts.get("approved", 0) or 0)
    verdict = tribunal.get("recommendation") or "pending"

    mix_text = ", ".join(f"{count} {category} sources" for category, count in sorted(source_counts.items())) or "available land sources"
    executive_summary = (
        f"{site.get('label', 'Anchor site')} evaluated as initial hub. "
        f"Current case shows {_money_label(npv)} NPV, {_pct_label(irr)} return and "
        f"{float(accepted_tons or 0):,.0f} tonnes captured annually."
    )
    bullets = [
        f"The optimiser starts from the anchor mill and builds the network around {mix_text}.",
        "The model prioritises routes that protect capturable volume before expanding satellites.",
        f"LandIntel has prepared {staged_candidates} external candidates; {approved_candidates} are ready to be promoted to the optimiser.",
        f"The tribunal marks the decision as {verdict}; the final recommendation must not be separated from its objections.",
    ]
    if source_counts.get("secondary land parcel", 0) > 0:
        bullets.append(
            f"The model connected {source_counts['secondary land parcel']} secondary land parcels to round out the assembly and protect NPV."
        )
    if source_counts.get("primary land parcel", 0) > 0:
        bullets.append("Primary land parcels provide the core buildable area that anchors the development scheme.")

    roadmap = optimizer.get("temporalRoadmap", []) if isinstance(optimizer, dict) else []
    facility_cards = []
    for index, facility in enumerate(facilities[:6]):
        phase = roadmap[index].get("phase") if index < len(roadmap) and isinstance(roadmap[index], dict) else f"Phase {index + 1}"
        role = str(facility.get("role", "satellite")).replace("_", " ").title()
        n_primary = source_counts.get("primary land parcel", 0)
        n_secondary = source_counts.get("secondary land parcel", 0)
        source_summary = ", ".join(filter(None, [
            f"{n_primary} primary land parcels" if n_primary else "",
            f"{n_secondary} secondary land parcels" if n_secondary else "",
        ])) or "available land parcels"
        facility_cards.append(
            {
                "facilityName": facility.get("name") or facility.get("nodeId") or f"Facility {index + 1}",
                "phase": phase,
                "captures": f"Captures part of {source_summary} within the operational radius.",
                "whyItMatters": "Reduces logistics distance and converts dispersed volume into a fundable portfolio.",
                "businessImpact": f"Acts as {role} to sustain {_money_label(npv)} portfolio NPV.",
            }
        )

    next_actions = []
    if staged_candidates and approved_candidates == 0:
        next_actions.append("Approve the best LandIntel candidates before re-launching the pipeline.")
    elif approved_candidates > 0:
        next_actions.append("Re-launch the anchored pipeline to quantify the delta of the approved candidates.")
    else:
        next_actions.append("Run a LandIntel Maps Sweep with an external provider before closing the commercial narrative.")
    if not tribunal.get("recommendation"):
        next_actions.append("Run the tribunal on this exact run to generate the memo and objections.")
    else:
        next_actions.append("Use the tribunal memo as the decision package for the investment committee.")

    return {
        "executiveSummary": executive_summary,
        "whyThisNetwork": {
            "headline": "The network is built outward from the anchor mill towards the sources that best protect volume, chemistry, and NPV.",
            "bullets": bullets,
            "facilityCards": facility_cards,
        },
        "sensitivityNarratives": _sensitivity_narratives(business_case.get("sensitivity_pareto") if isinstance(business_case, dict) else {}),
        "nextBestActions": next_actions,
        "sourceProviderSummary": {
            "externalMapsProvider": provider.get("provider"),
            "providerStatus": provider.get("status"),
            "inventoryFallbackUsed": bool((discovery.get("inventoryFallback", {}) if isinstance(discovery, dict) else {}).get("inventory_fallback_used")),
        },
    }


def build_site_dashboard_response(bundle: dict[str, Any]) -> dict[str, Any]:
    provider_health = list(((bundle.get("discovery") or {}).get("providerHealth", [])) if isinstance(bundle.get("discovery"), dict) else [])
    site = _site_from_run_bundle(bundle)
    run_manifest = bundle.get("run_manifest") or {}
    run_status = bundle.get("run_status") or {}
    workflow_state = str(
        (run_manifest or {}).get("workflow_state")
        or (run_status or {}).get("workflow_state")
        or (run_status or {}).get("state")
        or (run_manifest or {}).get("status")
        or ""
    )
    provider_overrides = dict((run_manifest or {}).get("provider_overrides", {})) if isinstance(run_manifest, dict) else {}
    contract_site = dict(provider_overrides.get("site", {}))
    if contract_site:
        site["sourceType"] = str(contract_site.get("source_type", site.get("sourceType", "manual_coordinates")))
        site["sourceValue"] = str(contract_site.get("source_value", site.get("sourceValue", "")))
        site["label"] = str(contract_site.get("label", site.get("label", "Anchored site")))
    coverage = assess_site_coverage(
        scenario_id=(run_manifest or {}).get("scenario_id"),
        site={"lat": site["lat"], "lon": site["lon"], "label": site["label"]},
        provider_health=provider_health,
    )
    if isinstance(provider_overrides.get("coverageAssessment"), dict):
        coverage = {**coverage, **dict(provider_overrides["coverageAssessment"])}
    artifacts = _artifact_index(bundle)
    business_case_projection = bundle.get("business_case_projection") or {}
    investment_verdict = bundle.get("investment_verdict") or {}
    semantic_audit = bundle.get("semantic_audit") or {}
    policy_decisions = bundle.get("policy_decisions") or []
    master_plan = bundle.get("master_plan") or {}
    financial_projection = (master_plan.get("financial_projection") or {}) if isinstance(master_plan, dict) else {}
    pricing_context = (business_case_projection.get("pricing_context") or financial_projection.get("pricing_context") or {}) if isinstance(business_case_projection, dict) else {}
    discovery = _extract_discovery(bundle)
    quality_signals = _build_quality_signals(
        workflow_state=workflow_state,
        discovery=discovery,
        business_case_projection=business_case_projection if isinstance(business_case_projection, dict) else {},
        run_manifest=run_manifest if isinstance(run_manifest, dict) else {},
        investment_verdict=investment_verdict if isinstance(investment_verdict, dict) else {},
        final_memo=bundle.get("final_memo"),
        master_plan=master_plan if isinstance(master_plan, dict) else {},
        topological_insights=bundle.get("topological_insights"),
    )
    map_data = _extract_map_data(bundle)
    asset = _extract_site_development(bundle)
    optimizer = {
        "status": workflow_state or "unknown",
        "executionMode": master_plan.get("execution_mode") if isinstance(master_plan, dict) else None,
        "selectedSite": master_plan.get("selected_site") if isinstance(master_plan, dict) else None,
        "financialProjection": financial_projection,
        "temporalRoadmap": master_plan.get("temporal_roadmap", []) if isinstance(master_plan, dict) else [],
    }
    business_case = {
        "summary": business_case_projection.get("summary", {}) if isinstance(business_case_projection, dict) else {},
        "pricingContext": pricing_context,
        "siteDevelopmentProjection": business_case_projection.get("site_development_projection", {}) if isinstance(business_case_projection, dict) else {},
        "sensitivityPareto": business_case_projection.get("sensitivity_pareto", {}) if isinstance(business_case_projection, dict) else {},
        "sensitivity_pareto": business_case_projection.get("sensitivity_pareto", {}) if isinstance(business_case_projection, dict) else {},
        "dcf": business_case_projection.get("dcf_analysis", {}) if isinstance(business_case_projection, dict) else {},
        "dcf_analysis": business_case_projection.get("dcf_analysis", {}) if isinstance(business_case_projection, dict) else {},
    }
    debate_transcript_raw = bundle.get("debate_transcript")
    _maps_registry = bundle.get("maps_candidate_registry") or {}
    _market_dynamics_raw = (
        _maps_registry.get("market_dynamics_section", "")
        if isinstance(_maps_registry, dict)
        else ""
    ) or ""
    tribunal = {
        "recommendation": investment_verdict.get("recommendation") if isinstance(investment_verdict, dict) else None,
        "consensusReached": investment_verdict.get("consensus_reached") if isinstance(investment_verdict, dict) else None,
        "roundsCompleted": investment_verdict.get("rounds_completed") if isinstance(investment_verdict, dict) else None,
        "cfoFinalPosition": investment_verdict.get("cfo_final_position") if isinstance(investment_verdict, dict) else None,
        "riskFinalPosition": investment_verdict.get("risk_final_position") if isinstance(investment_verdict, dict) else None,
        "audit": semantic_audit if isinstance(semantic_audit, dict) else {},
        "policyDecisions": policy_decisions if isinstance(policy_decisions, list) else [],
        "memo": bundle.get("final_memo"),
        "debateTranscript": debate_transcript_raw if isinstance(debate_transcript_raw, list) else None,
        "fieldOperationsTasks": investment_verdict.get("field_operations_tasks", []) if isinstance(investment_verdict, dict) else [],
        "marketGraph": _parse_market_graph(_market_dynamics_raw) if _market_dynamics_raw else None,
    }
    # TD-004 — surface scenario identity in the dashboard response so the
    # frontend never has to hardcode `cityName`/`citySlug`. The scenario
    # registry is the single source of truth; the legacy hardcoded strings
    # in `siteDashboardAdapter.ts` are now derived from these fields.
    scenario_id = (run_manifest or {}).get("scenario_id") if isinstance(run_manifest, dict) else None
    scenario_definition = get_scenario_definition(scenario_id)
    return {
        "runRef": bundle.get("run_ref"),
        "status": workflow_state or "unknown",
        "scenarioId": scenario_definition.scenario_id,
        "cityName": scenario_definition.city_name,
        "citySlug": scenario_definition.city_slug,
        "site": site,
        "coverage": coverage,
        "providers": provider_health,
        "provenance": {
            "providerOverrides": provider_overrides,
            "artifacts": artifacts,
            "knownDegradations": coverage.get("degradationCodes", []),
            "operatingProfile": coverage.get("operatingProfile", {}),
            "externalMapsProvider": (discovery.get("provider", {}) if isinstance(discovery, dict) else {}).get("provider"),
            "inventoryFallbackUsed": bool((discovery.get("inventoryFallback", {}) if isinstance(discovery, dict) else {}).get("inventory_fallback_used")),
            "graphPreflight": (bundle.get("run_manifest") or {}).get("graph_preflight", {}),
            "topologyBackendExpected": ((bundle.get("run_manifest") or {}).get("graph_preflight") or {}).get("expectedBackend"),
            "providerHealth": provider_health,
        },
        "qualitySignals": quality_signals,
        "discovery": discovery,
        "map": map_data,
        "optimizer": optimizer,
        "asset": asset,
        "businessCase": business_case,
        "tribunal": tribunal,
        "explainability": _build_explainability(
            site=site,
            map_data=map_data,
            optimizer=optimizer,
            asset=asset,
            business_case=business_case,
            discovery=discovery,
            tribunal=tribunal,
        ),
        "runTrace": bundle.get("runTrace"),
        "whatIfCapabilities": {
            "enabled": True,
            "supportedInputs": [
                "servicing_cost_delta_eur_sqm",
                "capex_delta_pct",
                "electricity_price_delta_eur_mwh",
                "carbon_price_delta_eur_ton",
                "asset_availability_delta_pct",
                "prompt",
            ],
        },
        "generatedAt": _now_iso(),
    }


def _float_or_zero(value: Any) -> float:
    try:
        return float(value or 0.0)
    except Exception:
        return 0.0


def parse_what_if_prompt(prompt: str) -> dict[str, float]:
    lowered = str(prompt or "").lower()
    deltas: dict[str, float] = {}
    import re

    number_match = re.search(r"([+-]?\d+(?:[.,]\d+)?)", lowered)
    if not number_match:
        return deltas
    value = float(number_match.group(1).replace(",", "."))
    if "servicing cost" in lowered:
        deltas["servicing_cost_delta_eur_sqm"] = value
    if "capex" in lowered:
        deltas["capex_delta_pct"] = value
    if "electricity" in lowered:
        deltas["electricity_price_delta_eur_mwh"] = value
    if "carbon" in lowered or "co2" in lowered:
        deltas["carbon_price_delta_eur_ton"] = value
    if "asset" in lowered or "availability" in lowered or "%" in lowered:
        deltas.setdefault("asset_availability_delta_pct", value)
    return deltas


def simulate_site_what_if(dashboard: dict[str, Any], payload: dict[str, Any]) -> dict[str, Any]:
    business_case = dict(dashboard.get("businessCase", {}))
    summary = dict(business_case.get("summary", {}))
    pricing = dict(business_case.get("pricingContext", {}))
    prompt = str(payload.get("prompt", "")).strip()
    prompt_deltas = parse_what_if_prompt(prompt) if prompt else {}
    # TD-012 — strip the orchestration flag (`fullRerun`) before
    # propagating deltas. The flag controls the HTTP-layer decision to
    # queue a full pipeline job; it must never look like a simulation
    # input parameter.
    merged = {
        **prompt_deltas,
        **{
            key: value
            for key, value in payload.items()
            if key not in ("prompt", "fullRerun", "full_rerun")
        },
    }

    base_npv = _float_or_zero(summary.get("npv_eur"))
    base_irr = _float_or_zero(summary.get("irr_pct") or dashboard.get("optimizer", {}).get("financialProjection", {}).get("post_tax_roi_pct"))
    base_payback = _float_or_zero(summary.get("payback_years") or dashboard.get("optimizer", {}).get("financialProjection", {}).get("payback_years") or 0.0)
    servicing_delta = _float_or_zero(merged.get("servicing_cost_delta_eur_sqm"))
    capex_delta_pct = _float_or_zero(merged.get("capex_delta_pct"))
    electricity_delta = _float_or_zero(merged.get("electricity_price_delta_eur_mwh"))
    carbon_delta = _float_or_zero(merged.get("carbon_price_delta_eur_ton"))
    asset_delta_pct = _float_or_zero(merged.get("asset_availability_delta_pct"))

    impact = (
        (servicing_delta * 180000.0)
        - (capex_delta_pct / 100.0 * max(abs(base_npv), 1_000_000.0) * 0.35)
        + (electricity_delta * 45000.0)
        + (carbon_delta * 15000.0)
        + (asset_delta_pct / 100.0 * max(abs(base_npv), 1_000_000.0) * 0.22)
    )
    npv = base_npv + impact
    irr = base_irr + (impact / max(abs(base_npv), 1_000_000.0) * 12.0)
    payback = max(0.5, base_payback - (impact / max(abs(base_npv), 1_000_000.0) * 0.8)) if base_payback else 0.0
    verdict = "PROCEED" if npv > 0 and irr >= 15.0 else "CONDITIONAL" if npv > -5_000_000 else "HALT"
    risk_spread = {
        "baseNpvEur": base_npv,
        "scenarioNpvEur": npv,
        "npvDeltaEur": npv - base_npv,
        "irrDeltaPct": irr - base_irr,
    }
    # TD-012 — make the partial nature of this simulation explicit.
    # ``deterministic_partial`` covers what this routine actually does:
    # a fast micro-sensitivity on the current business case state, with
    # NO Monte Carlo, NO ALNS rebuild, NO LandIntel rerun. The UI uses
    # this flag to render a "sensitivity preview" badge so the analyst
    # never mistakes the output for a full rerun's verdict.
    return {
        "simulationMode": "deterministic_partial",
        "modeNotes": (
            "Fast micro-sensitivity over the current business case state. "
            "Does NOT run Monte Carlo, rebuild ALNS, or re-run LandIntel. "
            "Use `fullRerun=true` on the request to queue a full pipeline job."
        ),
        "scenarioInput": merged,
        "parsedFromPrompt": prompt_deltas,
        "kpis": {
            "npvEur": npv,
            "irrPct": irr,
            "paybackYears": payback,
            "electricityPriceEurMwh": _float_or_zero(pricing.get("electricity_price_eur_mwh")) + electricity_delta,
            "carbonPriceEurTon": _float_or_zero(pricing.get("co2_price_eur_ton")) + carbon_delta,
        },
        "riskSpread": risk_spread,
        "verdictDelta": {
            "previous": dashboard.get("tribunal", {}).get("recommendation"),
            "current": verdict,
        },
        "generatedAt": _now_iso(),
    }
