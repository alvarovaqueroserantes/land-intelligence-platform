"""TD-005 — Pydantic response models for the dashboard payload.

These models formalize the contract between the FastAPI backend and the
Next.js frontend, replacing the runtime-only TypeScript transformations
in ``frontend/src/lib/transformers.ts``.

Field names use ``camelCase`` (matching the frontend ``DashboardPayload``)
so the JSON wire format is identical to today's frontend-produced
``DashboardPayload`` object. The Pydantic models therefore double as:

  1. Server-side validation of every emitted payload (catches drift at
     build time).
  2. Single source of truth for non-frontend API consumers (e.g. MCP
     tools, partner integrations) — they no longer need to re-implement
     the transformation logic.
  3. OpenAPI schema docs the BFF/frontend can compile against.

The Pydantic models intentionally treat several fields as ``Optional`` so
the incremental migration (Phase 1: contract + key transformations
in Python; Phase 2: port the remaining map/temporal/devex pieces) does
not break existing callers — Phase-2 fields land as ``None`` until they
are populated.
"""
from __future__ import annotations

from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field


# ---------------------------------------------------------------------------
# Type aliases (mirror frontend literal unions)
# ---------------------------------------------------------------------------

AssetCategory = Literal["primary", "secondary", "port"]
FacilityRole = Literal["master_hub", "satellite"]
VerdictType = Literal["PROCEED", "CONDITIONAL", "HALT"]
RunStageHealth = Literal[
    "idle", "ready", "running", "completed", "degraded", "error"
]
AgentStatus = Literal["ok", "warning", "critical"]
DiscoveryApprovalState = Literal[
    "pending_review", "approved", "rejected", "needs_review"
]
SatelliteMatchLabel = Literal["likely_present", "uncertain", "absent"]
SeasonalityMethod = Literal["category_prior", "kg_blended", "default", "degraded"]


# ---------------------------------------------------------------------------
# Geospatial atoms
# ---------------------------------------------------------------------------


class MapPoint(BaseModel):
    """One land parcel / asset POI or selected facility on the map."""

    model_config = ConfigDict(extra="ignore")

    node_id: str = Field(alias="nodeId")
    name: str
    lat: float
    lon: float
    category: str  # union of AssetCategory | FacilityRole
    capacity_tons: Optional[float] = Field(default=None, alias="capacityTons")
    is_discovery_candidate: Optional[bool] = Field(
        default=None, alias="isDiscoveryCandidate"
    )
    facility_type: Optional[str] = Field(default=None, alias="facilityType")
    is_inside_sez: Optional[bool] = Field(default=None, alias="isInsideSez")
    is_tda_anchor: Optional[bool] = Field(default=None, alias="isTdaAnchor")
    captured_primary_tons: Optional[float] = Field(default=None, alias="capturedPrimaryTons")
    captured_secondary_tons: Optional[float] = Field(default=None, alias="capturedSecondaryTons")
    estimated_gdv: Optional[float] = Field(
        default=None, alias="estimatedGdv"
    )
    post_tax_roi_pct: Optional[float] = Field(default=None, alias="postTaxRoiPct")
    rank: Optional[int] = None


class MapArc(BaseModel):
    """Directed arc on the map (parcel→facility or facility→port)."""

    model_config = ConfigDict(extra="ignore")

    source_node_id: str = Field(alias="sourceNodeId")
    target_node_id: str = Field(alias="targetNodeId")
    source_lat: float = Field(alias="sourceLat")
    source_lon: float = Field(alias="sourceLon")
    target_lat: float = Field(alias="targetLat")
    target_lon: float = Field(alias="targetLon")
    arc_type: Literal["parcel_to_facility", "facility_to_port"] = Field(
        alias="arcType"
    )
    weight_tons: float = Field(alias="weightTons")


# ---------------------------------------------------------------------------
# Temporal roadmap
# ---------------------------------------------------------------------------


class TemporalPhase(BaseModel):
    model_config = ConfigDict(extra="ignore")

    phase: str
    description: str
    hub_node_id: str = Field(alias="hubNodeId")
    facilities_deployed: List[str] = Field(alias="facilitiesDeployed")
    cumulative_node_ids: List[str] = Field(alias="cumulativeNodeIds")


# ---------------------------------------------------------------------------
# Financial / KPI
# ---------------------------------------------------------------------------


class StochasticBand(BaseModel):
    P10: float = 0.0
    P50: float = 0.0
    P90: float = 0.0


class PricingContext(BaseModel):
    model_config = ConfigDict(extra="ignore", populate_by_name=True)

    electricity_price_eur_mwh: float = Field(default=175.0, alias="electricityPriceEurMwh")
    co2_price_eur_ton: float = Field(default=85.0, alias="co2PriceEurTon")
    heat_price_eur_mwh: float = Field(default=35.0, alias="heatPriceEurMwh")
    corporate_tax_rate_pct: float = Field(default=17.0, alias="corporateTaxRatePct")
    rag_assisted: bool = Field(default=False, alias="ragAssisted")
    primary_servicing_cost_eur_sqm: Optional[float] = Field(
        default=None, alias="primaryGateFeeEurTon"
    )
    secondary_servicing_cost_eur_sqm: Optional[float] = Field(
        default=None, alias="secondaryGateFeeEurTon"
    )


class DCFCashFlowYear(BaseModel):
    model_config = ConfigDict(extra="ignore")

    year: int
    label: str
    phase: Literal["DEVEX", "CAPEX", "Operations"]
    net_cf: float = Field(alias="netCf")
    discounted_cf: float = Field(alias="discountedCf")
    cumulative_pv: float = Field(alias="cumulativePv")


class FinancialProjection(BaseModel):
    model_config = ConfigDict(extra="ignore", populate_by_name=True)

    total_site_value: float = Field(default=0.0, alias="totalSiteValue")
    estimated_gdv: float = Field(default=0.0, alias="estimatedGdv")
    projected_capex_eur: float = Field(default=0.0, alias="projectedCapexEur")
    projected_opex_eur: float = Field(default=0.0, alias="projectedOpexEur")
    projected_revenue_eur: float = Field(default=0.0, alias="projectedRevenueEur")
    post_tax_roi_pct: float = Field(default=0.0, alias="postTaxRoiPct")
    post_tax_profit_eur: float = Field(default=0.0, alias="postTaxProfitEur")
    stochastic_roi: StochasticBand = Field(
        default_factory=StochasticBand, alias="stochasticRoi"
    )
    stochastic_capex: StochasticBand = Field(
        default_factory=StochasticBand, alias="stochasticCapex"
    )
    site_development_score: float = Field(
        default=0.0, alias="siteDevelopmentScore"
    )
    marketability_band: str = Field(default="standard", alias="marketabilityBand")
    irr_pct: Optional[float] = Field(default=None, alias="irrPct")
    npv_eur: Optional[float] = Field(default=None, alias="npvEur")
    payback_years: Optional[float] = Field(default=None, alias="paybackYears")
    stochastic_irr: Optional[StochasticBand] = Field(default=None, alias="stochasticIrr")
    stochastic_npv: Optional[StochasticBand] = Field(default=None, alias="stochasticNpv")
    cash_flow_series: Optional[List[DCFCashFlowYear]] = Field(
        default=None, alias="cashFlowSeries"
    )


# ---------------------------------------------------------------------------
# DEVEX & gas upgrading
# ---------------------------------------------------------------------------


class DevexLineItem(BaseModel):
    activity: str
    cost_eur: float = Field(alias="costEur")


class DevexSchedule(BaseModel):
    model_config = ConfigDict(extra="ignore", populate_by_name=True)

    total_devex_eur: float = Field(default=0.0, alias="totalDevexEur")
    internal_cost_eur: float = Field(default=0.0, alias="internalCostEur")
    external_cost_eur: float = Field(default=0.0, alias="externalCostEur")
    items: List[DevexLineItem] = Field(default_factory=list)
    source: str = ""


class GasUpgradingContext(BaseModel):
    model_config = ConfigDict(extra="ignore", populate_by_name=True)

    upgrading_capex_eur: Optional[float] = Field(default=None, alias="upgradingCapexEur")
    upgrading_opex_eur_yearly: Optional[float] = Field(
        default=None, alias="upgradingOpexEurYearly"
    )
    gas_upgrading_equipment_eur: Optional[float] = Field(
        default=None, alias="gasUpgradingEquipmentEur"
    )
    thiopaq_eur: Optional[float] = Field(default=None, alias="thiopaqEur")
    h2s_threshold_ppm: int = Field(default=4, alias="h2sThresholdPpm")
    tech_note: str = Field(default="", alias="techNote")


# ---------------------------------------------------------------------------
# Tribunal / cognitive board
# ---------------------------------------------------------------------------


class FieldOperationsTask(BaseModel):
    target: str
    coordinates: str
    action: str


class AgentVerdict(BaseModel):
    model_config = ConfigDict(extra="ignore", populate_by_name=True)

    agent_name: str = Field(alias="agentName")
    recommendation: str = "CONDITIONAL"  # VerdictType, kept loose for compat
    summary: str = ""
    status: str = "warning"  # AgentStatus, kept loose for compat


class DebateRound(BaseModel):
    model_config = ConfigDict(extra="ignore", populate_by_name=True)

    round: int = 0
    role: Literal["cfo", "risk"] = "cfo"
    recommendation: str = "PROCEED"
    argument_snippet: str = Field(default="", alias="argumentSnippet")
    data_citations: List[str] = Field(default_factory=list, alias="dataCitations")
    field_operations_tasks: List[FieldOperationsTask] = Field(
        default_factory=list, alias="fieldOperationsTasks"
    )


class InvestmentVerdictModel(BaseModel):
    model_config = ConfigDict(extra="ignore", populate_by_name=True)

    consensus: str = "CONDITIONAL"
    consensus_reached: bool = Field(default=False, alias="consensusReached")
    rounds_completed: int = Field(default=0, alias="roundsCompleted")
    cfo_final_position: str = Field(default="PROCEED", alias="cfoFinalPosition")
    risk_final_position: str = Field(default="HALT", alias="riskFinalPosition")
    field_operations_tasks: List[FieldOperationsTask] = Field(
        default_factory=list, alias="fieldOperationsTasks"
    )


class MarketRelationTriplet(BaseModel):
    subject: str
    predicate: str
    object: str
    raw: str


class MarketGraphModel(BaseModel):
    model_config = ConfigDict(extra="ignore", populate_by_name=True)

    triplets: List[MarketRelationTriplet] = Field(default_factory=list)
    raw_section: str = Field(default="", alias="rawSection")


class CognitiveBoardModel(BaseModel):
    model_config = ConfigDict(extra="ignore", populate_by_name=True)

    cfo_agent: AgentVerdict = Field(alias="cfoAgent")
    risk_agent: AgentVerdict = Field(alias="riskAgent")
    logistics_agent: AgentVerdict = Field(alias="logisticsAgent")
    chemistry_agent: AgentVerdict = Field(alias="chemistryAgent")
    investment_verdict: InvestmentVerdictModel = Field(alias="investmentVerdict")
    debate_transcript: List[DebateRound] = Field(
        default_factory=list, alias="debateTranscript"
    )
    market_graph: Optional[MarketGraphModel] = Field(default=None, alias="marketGraph")


# ---------------------------------------------------------------------------
# Scenario metadata
# ---------------------------------------------------------------------------


class SelectedSiteMeta(BaseModel):
    model_config = ConfigDict(extra="ignore", populate_by_name=True)

    execution_mode: Optional[str] = Field(default=None, alias="executionMode")
    anchor_mode: Optional[str] = Field(default=None, alias="anchorMode")
    node_id: str = Field(default="", alias="nodeId")
    input_wgs84_lat: float = Field(default=0.0, alias="inputWgs84Lat")
    input_wgs84_lon: float = Field(default=0.0, alias="inputWgs84Lon")
    snapped_wgs84_lat: float = Field(default=0.0, alias="snappedWgs84Lat")
    snapped_wgs84_lon: float = Field(default=0.0, alias="snappedWgs84Lon")
    display_name: str = Field(default="", alias="displayName")
    site_context_label: str = Field(default="", alias="siteContextLabel")
    nearest_named_site_name: Optional[str] = Field(
        default=None, alias="nearestNamedSiteName"
    )
    nearest_named_site_category: Optional[str] = Field(
        default=None, alias="nearestNamedSiteCategory"
    )
    distance_to_named_site_km: Optional[float] = Field(
        default=None, alias="distanceToNamedSiteKm"
    )
    anchor_poi_id: Optional[str] = Field(default=None, alias="anchorPoiId")


class ScenarioMeta(BaseModel):
    model_config = ConfigDict(extra="ignore", populate_by_name=True)

    city_name: str = Field(alias="cityName")
    city_slug: str = Field(alias="citySlug")
    run_ref: str = Field(alias="runRef")
    total_facilities: int = Field(default=0, alias="totalFacilities")
    topological_void_radius_km: float = Field(
        default=0.0, alias="topologicalVoidRadiusKm"
    )
    anchor_node_id: str = Field(default="", alias="anchorNodeId")
    execution_mode: Optional[str] = Field(default=None, alias="executionMode")
    coverage_radius_m: float = Field(default=15000.0, alias="coverageRadiusM")
    transport_cost_eur_per_ton_km: Optional[float] = Field(
        default=None, alias="transportCostEurPerTonKm"
    )
    selected_site: Optional[SelectedSiteMeta] = Field(default=None, alias="selectedSite")
    elevation_data_source: Literal["real", "synthetic"] = Field(
        default="synthetic", alias="elevationDataSource"
    )
    elevation_source_counts: Optional[Dict[str, int]] = Field(
        default=None, alias="elevationSourceCounts"
    )


# ---------------------------------------------------------------------------
# Run stages + provenance
# ---------------------------------------------------------------------------


class RunStageStatus(BaseModel):
    model_config = ConfigDict(extra="ignore", populate_by_name=True)

    stage: Literal["pipeline", "landintel", "tribunal"]
    label: str
    status: str  # RunStageHealth
    detail: str
    updated_at: Optional[str] = Field(default=None, alias="updatedAt")
    degraded_reason: Optional[str] = Field(default=None, alias="degradedReason")


class ProviderAvailability(BaseModel):
    model_config = ConfigDict(extra="ignore", populate_by_name=True)

    provider: str
    configured: bool = False
    status: str = "idle"  # RunStageHealth
    message: str = ""


class AnchorSnap(BaseModel):
    model_config = ConfigDict(extra="ignore", populate_by_name=True)

    node_id: str = Field(default="", alias="nodeId")
    lat: float = 0.0
    lon: float = 0.0
    nearest_named_site_name: Optional[str] = Field(
        default=None, alias="nearestNamedSiteName"
    )


class AnchorInput(BaseModel):
    lat: float = 0.0
    lon: float = 0.0


class GraphPreflight(BaseModel):
    model_config = ConfigDict(extra="ignore", populate_by_name=True)

    status: Optional[str] = None
    expected_backend: Optional[str] = Field(default=None, alias="expectedBackend")
    fallback_backend: Optional[str] = Field(default=None, alias="fallbackBackend")
    reason: Optional[str] = None
    cache_reuse_possible: Optional[bool] = Field(
        default=None, alias="cacheReusePossible"
    )


class ProvenanceSummary(BaseModel):
    model_config = ConfigDict(extra="ignore", populate_by_name=True)

    evidence_mode: str = Field(default="canonical only", alias="evidenceMode")
    optimizer_input_mode: str = Field(default="default", alias="optimizerInputMode")
    anchor_input: Optional[AnchorInput] = Field(default=None, alias="anchorInput")
    anchor_snap: Optional[AnchorSnap] = Field(default=None, alias="anchorSnap")
    artifacts_used: List[str] = Field(default_factory=list, alias="artifactsUsed")
    provider_availability: List[ProviderAvailability] = Field(
        default_factory=list, alias="providerAvailability"
    )
    known_degradations: List[str] = Field(
        default_factory=list, alias="knownDegradations"
    )
    provider_health: Optional[List[ProviderAvailability]] = Field(
        default=None, alias="providerHealth"
    )
    graph_preflight: Optional[GraphPreflight] = Field(
        default=None, alias="graphPreflight"
    )
    topology_backend_expected: Optional[str] = Field(
        default=None, alias="topologyBackendExpected"
    )


# ---------------------------------------------------------------------------
# Discovery / LandIntel / candidate registry
# ---------------------------------------------------------------------------


class DiscoveryQuerySummary(BaseModel):
    model_config = ConfigDict(extra="ignore", populate_by_name=True)

    query: str = ""
    candidate_count: int = Field(default=0, alias="candidateCount")
    provider_status: str = Field(default="", alias="providerStatus")
    message: Optional[str] = None
    poi_provider: Optional[str] = Field(default=None, alias="poiProvider")
    poi_provider_status: Optional[str] = Field(default=None, alias="poiProviderStatus")
    poi_provider_message: Optional[str] = Field(default=None, alias="poiProviderMessage")
    web_search_provider: Optional[str] = Field(default=None, alias="webSearchProvider")
    web_search_status: Optional[str] = Field(default=None, alias="webSearchStatus")
    web_search_message: Optional[str] = Field(default=None, alias="webSearchMessage")
    web_search_primary_provider: Optional[str] = Field(
        default=None, alias="webSearchPrimaryProvider"
    )
    web_search_primary_status: Optional[str] = Field(
        default=None, alias="webSearchPrimaryStatus"
    )
    web_search_primary_message: Optional[str] = Field(
        default=None, alias="webSearchPrimaryMessage"
    )
    web_search_fallback_provider: Optional[str] = Field(
        default=None, alias="webSearchFallbackProvider"
    )
    fallback_provider: Optional[str] = Field(default=None, alias="fallbackProvider")
    fallback_status: Optional[str] = Field(default=None, alias="fallbackStatus")
    fallback_message: Optional[str] = Field(default=None, alias="fallbackMessage")
    provider_attempts: Optional[List[Dict[str, Any]]] = Field(
        default=None, alias="providerAttempts"
    )


class DiscoverySite(BaseModel):
    model_config = ConfigDict(extra="ignore", populate_by_name=True)

    source_id: str = Field(alias="sourceId")
    name: str
    category: str
    lat: float = 0.0
    lon: float = 0.0
    distance_km: Optional[float] = Field(default=None, alias="distanceKm")
    matched_queries: List[str] = Field(default_factory=list, alias="matchedQueries")
    source_type: str = Field(default="", alias="sourceType")
    confidence: Optional[float] = None
    priority: Optional[str] = None
    approval_state: Optional[str] = Field(default=None, alias="approvalState")
    evidence_link: Optional[str] = Field(default=None, alias="evidenceLink")
    reasoning: Optional[str] = None


class LandIntelCounts(BaseModel):
    model_config = ConfigDict(extra="ignore", populate_by_name=True)

    total_sites: int = Field(default=0, alias="totalSites")
    matched_named_sites: int = Field(default=0, alias="matchedNamedSites")
    supplemental_sites: int = Field(default=0, alias="supplementalSites")
    staged_candidates: int = Field(default=0, alias="stagedCandidates")
    approved_candidates: int = Field(default=0, alias="approvedCandidates")


class LandIntelSummary(BaseModel):
    model_config = ConfigDict(extra="ignore", populate_by_name=True)

    status: str = "idle"  # RunStageHealth
    headline: str = ""
    counts: LandIntelCounts = Field(default_factory=LandIntelCounts)
    query_summaries: List[DiscoveryQuerySummary] = Field(
        default_factory=list, alias="querySummaries"
    )
    matched_sites: List[DiscoverySite] = Field(
        default_factory=list, alias="matchedSites"
    )
    supplemental_sites: List[DiscoverySite] = Field(
        default_factory=list, alias="supplementalSites"
    )
    provider_availability: List[ProviderAvailability] = Field(
        default_factory=list, alias="providerAvailability"
    )


class VerificationBlock(BaseModel):
    model_config = ConfigDict(extra="ignore", populate_by_name=True)

    satellite_match: SatelliteMatchLabel = Field(alias="satelliteMatch")
    detected_footprint_m2: Optional[float] = Field(
        default=None, alias="detectedFootprintM2"
    )
    image_id: str = Field(default="", alias="imageId")
    captured_at: Optional[str] = Field(default=None, alias="capturedAt")
    thumbnail_url: Optional[str] = Field(default=None, alias="thumbnailUrl")
    verification_method: Literal["satellite_vlm", "offline_default", "degraded"] = (
        Field(alias="verificationMethod")
    )
    notes: Optional[str] = None


class SeasonalityProfile(BaseModel):
    model_config = ConfigDict(extra="ignore", populate_by_name=True)

    monthly_index: List[float] = Field(alias="monthlyIndex")
    confidence: float = 0.0
    verification_method: SeasonalityMethod = Field(
        default="default", alias="verificationMethod"
    )
    peak_month: int = Field(default=1, alias="peakMonth")
    trough_month: int = Field(default=1, alias="troughMonth")
    category: str = ""
    country_iso2: Optional[str] = Field(default=None, alias="countryIso2")
    notes: Optional[str] = None


class DiscoveryCandidate(BaseModel):
    model_config = ConfigDict(extra="ignore", populate_by_name=True)

    candidate_id: str = Field(alias="candidateId")
    company_name: str = Field(alias="companyName")
    category: str = ""
    location_label: str = Field(default="", alias="locationLabel")
    lat: Optional[float] = None
    lon: Optional[float] = None
    estimated_gdv: Optional[float] = Field(
        default=None, alias="estimatedWasteTonsMonthly"
    )
    land_relevance: Optional[float] = Field(default=None, alias="wasteRelevance")
    confidence: Optional[float] = None
    priority: str = "medium"
    approval_state: str = Field(default="pending_review", alias="approvalState")
    source_type: str = Field(default="", alias="sourceType")
    provider: str = ""
    evidence_link: Optional[str] = Field(default=None, alias="evidenceLink")
    matched_queries: List[str] = Field(default_factory=list, alias="matchedQueries")
    treatability: Optional[str] = None
    handling_difficulty: Optional[str] = Field(default=None, alias="handlingDifficulty")
    reasoning: str = ""
    verification: Optional[VerificationBlock] = None
    demand_seasonality: Optional[SeasonalityProfile] = Field(
        default=None, alias="demandSeasonality"
    )


class CandidateRegistryCounts(BaseModel):
    total: int = 0
    approved: int = 0
    rejected: int = 0
    needs_review: int = Field(default=0, alias="needsReview")
    pending_review: int = Field(default=0, alias="pendingReview")

    model_config = ConfigDict(extra="ignore", populate_by_name=True)


class CandidateRegistrySchemaVersion(BaseModel):
    model_config = ConfigDict(extra="ignore", populate_by_name=True)

    accepted: bool
    observed: Optional[str] = None
    reason: Optional[str] = None
    known_versions: Optional[List[str]] = Field(default=None, alias="knownVersions")


class CandidateRegistrySummary(BaseModel):
    model_config = ConfigDict(extra="ignore", populate_by_name=True)

    status: str = "idle"
    generated_at: Optional[str] = Field(default=None, alias="generatedAt")
    provider_message: Optional[str] = Field(default=None, alias="providerMessage")
    candidates: List[DiscoveryCandidate] = Field(default_factory=list)
    counts: CandidateRegistryCounts = Field(default_factory=CandidateRegistryCounts)
    schema_version: Optional[CandidateRegistrySchemaVersion] = Field(
        default=None, alias="schemaVersion"
    )


# ---------------------------------------------------------------------------
# Tribunal / anchored summaries / quality signals
# ---------------------------------------------------------------------------


class TribunalSummary(BaseModel):
    model_config = ConfigDict(extra="ignore", populate_by_name=True)

    status: str = "idle"
    verdict: Optional[str] = None
    consensus_status: str = Field(default="", alias="consensusStatus")
    cfo_position: Optional[str] = Field(default=None, alias="cfoPosition")
    risk_position: Optional[str] = Field(default=None, alias="riskPosition")
    top_objections: List[str] = Field(default_factory=list, alias="topObjections")
    memo_available: bool = Field(default=False, alias="memoAvailable")
    memo_snippet: Optional[str] = Field(default=None, alias="memoSnippet")
    last_updated: Optional[str] = Field(default=None, alias="lastUpdated")


class AnchoredSummary(BaseModel):
    model_config = ConfigDict(extra="ignore", populate_by_name=True)

    executive_summary: str = Field(default="", alias="executiveSummary")
    why_anchored: str = Field(default="", alias="whyAnchored")
    land_intel_delta: str = Field(default="", alias="landIntelDelta")
    tribunal_delta: str = Field(default="", alias="tribunalDelta")
    recommendation_badge: Literal["analysis", "proceed", "conditional", "halt"] = Field(
        default="analysis", alias="recommendationBadge"
    )
    next_actions: List[str] = Field(default_factory=list, alias="nextActions")


class QualitySignals(BaseModel):
    model_config = ConfigDict(extra="ignore", populate_by_name=True)

    discovery_confidence: float = Field(default=0.0, alias="discoveryConfidence")
    financial_assumption_confidence: float = Field(
        default=0.0, alias="financialAssumptionConfidence"
    )
    spatial_graph_confidence: float = Field(default=0.0, alias="spatialGraphConfidence")
    tribunal_confidence: float = Field(default=0.0, alias="tribunalConfidence")
    overall_result_confidence: float = Field(
        default=0.0, alias="overallResultConfidence"
    )
    execution_status: str = Field(default="unknown", alias="executionStatus")
    result_quality_status: str = Field(default="unknown", alias="resultQualityStatus")
    basis: Optional[Dict[str, Any]] = None


# ---------------------------------------------------------------------------
# Top-level DashboardPayload
# ---------------------------------------------------------------------------


class DashboardPayload(BaseModel):
    """The full dashboard payload (TD-005).

    This is the formal contract for ``GET /api/v1/dashboard/typed``.
    Phase-1 fields (meta, financial, pricing, landintel, tribunalSummary,
    provenance, candidateRegistry, anchoredSummary, qualitySignals,
    cognitive, runStages) are fully populated by the backend.

    Phase-2 fields (mapPoints, mapArcs, temporalPhases, devex,
    gasUpgrading) are nullable / optional during the rollout window so
    the BFF can keep populating them from the legacy ``transformers.ts``
    until the Python port lands. Once Phase 2 completes, these become
    required.
    """

    model_config = ConfigDict(extra="ignore", populate_by_name=True)

    meta: ScenarioMeta
    map_points: List[MapPoint] = Field(default_factory=list, alias="mapPoints")
    map_arcs: List[MapArc] = Field(default_factory=list, alias="mapArcs")
    pricing: PricingContext = Field(default_factory=PricingContext)
    financial: FinancialProjection = Field(default_factory=FinancialProjection)
    cognitive: CognitiveBoardModel
    temporal_phases: List[TemporalPhase] = Field(
        default_factory=list, alias="temporalPhases"
    )
    devex: Optional[DevexSchedule] = None
    gas_upgrading: GasUpgradingContext = Field(
        default_factory=GasUpgradingContext, alias="gasUpgrading"
    )
    run_stages: List[RunStageStatus] = Field(default_factory=list, alias="runStages")
    provenance: ProvenanceSummary = Field(default_factory=ProvenanceSummary)
    anchored_summary: AnchoredSummary = Field(
        default_factory=AnchoredSummary, alias="anchoredSummary"
    )
    land_intel: LandIntelSummary = Field(
        default_factory=LandIntelSummary, alias="landintel"
    )
    tribunal_summary: TribunalSummary = Field(
        default_factory=TribunalSummary, alias="tribunalSummary"
    )
    candidate_registry: CandidateRegistrySummary = Field(
        default_factory=CandidateRegistrySummary, alias="candidateRegistry"
    )
    quality_signals: Optional[QualitySignals] = Field(
        default=None, alias="qualitySignals"
    )
    generated_at: str = Field(default="", alias="generatedAt")
    # TD-005 — explicit migration flag. While Phase 2 fields are still
    # delegated to the frontend transformer, the backend marks the payload
    # as `partial=True`. Once map/temporal/devex/gas porting completes,
    # this flips to `False`.
    partial: bool = True
