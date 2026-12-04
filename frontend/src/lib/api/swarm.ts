import { fetchJson } from './errors';

/**
 * Autonomous Asset-Class Swarm — insight types + fetcher.
 *
 * Mirrors the FastAPI `GET /api/v1/swarm/insights` contract. The swarm is an
 * experimental, off-by-default feature: it runs desks in `shadow` mode (no
 * spend) unless explicitly enabled, so the UI must surface that posture
 * prominently.
 */

export type DeskAction =
  | 'planned'
  | 'enqueued'
  | 'skipped_budget'
  | 'skipped_disabled'
  | 'error';

export interface DeskCycleReport {
  assetClass: string;
  regionLabel: string;
  countryIso2: string;
  mode: string;
  specialist: string | null;
  kgPriorCount: number;
  kgPriorNames: string[];
  plannedQueryCount: number;
  estimatedCostUnits: number;
  spendAllowed: boolean;
  action: DeskAction;
  jobId: string | null;
  notes: string[];
  startedAt: string | null;
  finishedAt: string | null;
  /** Candidates discovered by this desk's run (existed on the wire, was missing here). */
  candidatesDiscovered: number;
  /** GA-optimized portfolio sites this desk produced. */
  portfolioSites: number;
  /** Owner/geo clusters found. */
  clustersCount: number;
  /** Highest arbitrage spread (EUR) this desk surfaced. */
  topArbitrageSpreadEur: number;
  /** Parcels eligible for IBS/DfMA/SNI government fast-track planning. */
  fastTrackEligibleCount: number;
  /** Housing-demand regime across the scanned area. */
  macroRegimeDemand: 'hot' | 'neutral' | 'cold';
  /** Whether the macro regime deems the market feasible. */
  macroFeasible: boolean;
  /** WACC adjustment applied for the macro regime, in basis points. */
  waccAdjBps: number;
  /** Top portfolio sites (opaque row objects, rendered elsewhere). */
  topPortfolioSites: Record<string, unknown>[];
  /** Top arbitrage rows (opaque row objects, rendered elsewhere). */
  topArbitrage: Record<string, unknown>[];
}

export interface SwarmCycleReport {
  cycleId: string;
  mode: string;
  enabled: boolean;
  startedAt: string;
  finishedAt: string | null;
  cellsTotal: number;
  desksRun: number;
  totalEstimatedCostUnits: number;
  totalKgPriors: number;
  budgetRemainingUnits: number;
  lessonsIngested: number;
  activeGatv2Version: string | null;
  /** True when the daily $ kill-switch tripped and the cycle was skipped without spending. */
  paused: boolean;
  /** USD spent so far for the current UTC day. */
  spentUsdToday: number;
  reports: DeskCycleReport[];
}

export interface SwarmInsightsResponse {
  enabled: boolean;
  mode: 'shadow' | 'live';
  assetClasses: string[];
  countryIso2: string;
  dailyBudgetUnits: number;
  intervalSeconds: number;
  cycleCount: number;
  latest: SwarmCycleReport | null;
  cycles: SwarmCycleReport[];
}

/**
 * Defensive narrowing of a single desk report — guarantees every field (old
 * and the land-economics additions) exists with the right type even if an
 * older backend omits some. `num` / `strArray` are hoisted function
 * declarations defined later in this module, so they resolve at call time.
 */
function normalizeDeskReport(raw: Partial<DeskCycleReport> | null | undefined): DeskCycleReport {
  const r = (raw ?? {}) as Partial<DeskCycleReport>;
  return {
    assetClass: typeof r.assetClass === 'string' ? r.assetClass : '',
    regionLabel: typeof r.regionLabel === 'string' ? r.regionLabel : '',
    countryIso2: typeof r.countryIso2 === 'string' ? r.countryIso2 : '',
    mode: typeof r.mode === 'string' ? r.mode : 'shadow',
    specialist: typeof r.specialist === 'string' ? r.specialist : null,
    kgPriorCount: num(r.kgPriorCount),
    kgPriorNames: strArray(r.kgPriorNames),
    plannedQueryCount: num(r.plannedQueryCount),
    estimatedCostUnits: num(r.estimatedCostUnits),
    spendAllowed: !!r.spendAllowed,
    action: typeof r.action === 'string' ? (r.action as DeskAction) : 'planned',
    jobId: typeof r.jobId === 'string' ? r.jobId : null,
    notes: strArray(r.notes),
    startedAt: typeof r.startedAt === 'string' ? r.startedAt : null,
    finishedAt: typeof r.finishedAt === 'string' ? r.finishedAt : null,
    candidatesDiscovered: num(r.candidatesDiscovered),
    portfolioSites: num(r.portfolioSites),
    clustersCount: num(r.clustersCount),
    topArbitrageSpreadEur: num(r.topArbitrageSpreadEur),
    fastTrackEligibleCount: num(r.fastTrackEligibleCount),
    macroRegimeDemand:
      r.macroRegimeDemand === 'hot' || r.macroRegimeDemand === 'cold'
        ? r.macroRegimeDemand
        : 'neutral',
    macroFeasible: r.macroFeasible ?? true,
    waccAdjBps: num(r.waccAdjBps),
    topPortfolioSites: Array.isArray(r.topPortfolioSites) ? r.topPortfolioSites : [],
    topArbitrage: Array.isArray(r.topArbitrage) ? r.topArbitrage : [],
  };
}

/**
 * Defensive narrowing of a single cycle report — guarantees the alert-relevant
 * fields (`paused`, `spentUsdToday`) exist even if an older backend omits them.
 * Forwarded verbatim otherwise; the upstream contract is already camelCase.
 */
function normalizeCycle(raw: Partial<SwarmCycleReport> | null | undefined): SwarmCycleReport | null {
  if (!raw || typeof raw !== 'object') return null;
  return {
    cycleId: typeof raw.cycleId === 'string' ? raw.cycleId : '',
    mode: typeof raw.mode === 'string' ? raw.mode : 'shadow',
    enabled: !!raw.enabled,
    startedAt: typeof raw.startedAt === 'string' ? raw.startedAt : '',
    finishedAt: typeof raw.finishedAt === 'string' ? raw.finishedAt : null,
    cellsTotal: typeof raw.cellsTotal === 'number' ? raw.cellsTotal : 0,
    desksRun: typeof raw.desksRun === 'number' ? raw.desksRun : 0,
    totalEstimatedCostUnits:
      typeof raw.totalEstimatedCostUnits === 'number' ? raw.totalEstimatedCostUnits : 0,
    totalKgPriors: typeof raw.totalKgPriors === 'number' ? raw.totalKgPriors : 0,
    budgetRemainingUnits:
      typeof raw.budgetRemainingUnits === 'number' ? raw.budgetRemainingUnits : 0,
    lessonsIngested: typeof raw.lessonsIngested === 'number' ? raw.lessonsIngested : 0,
    activeGatv2Version:
      typeof raw.activeGatv2Version === 'string' ? raw.activeGatv2Version : null,
    paused: !!raw.paused,
    spentUsdToday: typeof raw.spentUsdToday === 'number' ? raw.spentUsdToday : 0,
    reports: Array.isArray(raw.reports) ? raw.reports.map(normalizeDeskReport) : [],
  };
}

export async function getSwarmInsights(limit = 50): Promise<SwarmInsightsResponse> {
  const payload = await fetchJson<Partial<SwarmInsightsResponse>>(
    `/api/swarm-insights?limit=${encodeURIComponent(String(limit))}`,
    undefined,
    'Could not load swarm insights',
  );
  const cycles = Array.isArray(payload.cycles)
    ? payload.cycles
        .map((c) => normalizeCycle(c))
        .filter((c): c is SwarmCycleReport => c !== null)
    : [];
  return {
    enabled: payload.enabled ?? false,
    mode: payload.mode === 'live' ? 'live' : 'shadow',
    assetClasses: Array.isArray(payload.assetClasses) ? payload.assetClasses : [],
    countryIso2: payload.countryIso2 ?? '',
    dailyBudgetUnits: payload.dailyBudgetUnits ?? 0,
    intervalSeconds: payload.intervalSeconds ?? 0,
    cycleCount: payload.cycleCount ?? 0,
    latest: normalizeCycle(payload.latest),
    cycles,
  };
}

/* -------------------------------------------------------------------------- */
/* Flow-1 "Swarm Map" — candidate GeoJSON                                     */
/* -------------------------------------------------------------------------- */

/** Per-feature properties returned by `GET /api/v1/swarm/candidates`. */
export interface SwarmCandidateProperties {
  entityId: string | null;
  name: string | null;
  entityType: string | null;
  assetClass: string | null;
  countryIso2: string | null;
  latitude: number | null;
  longitude: number | null;
  locality: string | null;
  region: string | null;
  formattedAddress: string | null;
  placeId: string | null;
  volumeTpdKnown: number | null;
  industryLabel: string | null;
  // Optional KG-node passthrough fields emitted by the backend candidate_map.py
  // (src/runtime/swarm/candidate_map.py). NOT rendered anywhere on the land
  // cockpit — kept on the type only to match the wire contract verbatim so the
  // defensive narrower never drops them. The land economics fields below carry
  // the operator-facing data (`investmentScore` is the surfaced score).
  estimatedGdv: number | null;
  valuationCitation: string | null;
  website: string | null;
  phone: string | null;
  evidenceUrl: string | null;
  landRelevanceScore: number | null;
  confidenceScore: number | null;
  assessmentSummary: string | null;
  // Coordinate provenance: 'google_geocoding' | 'google_geocoding_name' | 'h3_cell_centroid'.
  // 'h3_cell_centroid' is an ~8km approximate fallback (no real geocode), so the map flags it.
  geocodeSource: string | null;
  rating: number | null;
  reviewsCount: number | null;
  // M6 geo-context (present only when enriched).
  elevationM: number | null;
  airQualityAqi: number | null;
  solarYearlyKwh: number | null;
  // LandIntel parcel economics — present only when the KG entity carries them
  // (else `null`, so cockpit columns/popup rows degrade gracefully).
  areaSqm: number | null;
  pricePerSqm: number | null;
  totalAskingPrice: number | null;
  currency: string | null;
  currentZoningType: string | null;
  terrainSlopePct: number | null;
  floodRiskRating: string | null;
  distanceToMotorwayM: number | null;
  distanceToPortM: number | null;
  ownerName: string | null;
  rezoningProbability: string | null;
  investmentScore: number | null;
  gdv: number | null;
  viability: number | null;
  nonlinearViability: number | null;
  firstSeenRun: string | null;
  lastSeenRun: string | null;
  // SpatialArbitrageAgent (stage 20)
  arbitrageTier: string | null;
  arbitrageSpreadEur: number | null;
  arbitrageZScore: number | null;
  // RegulatoryZoningFastTrackAgent (stage 15)
  fastTrackEligible: boolean | null;
  fastTrackProgram: string | null;
  fastTrackTimelineMonths: number | null;
  fastTrackTimeSavingMonths: number | null;
  fastTrackGfaBonusPct: number | null;
  // UtilityInfrastructureAgent (stage 16)
  utilityPower: string | null;
  utilityWater: string | null;
  utilitySewage: string | null;
  utilityTelecom: string | null;
  utilityConnectionCostEur: number | null;
  // TitleAndEncumbranceAgent (stage 14)
  titleType: string | null;
  titleClean: boolean | null;
  titleTenureYearsRemaining: number | null;
  titleModularBankable: boolean | null;
  // TODPremiumAnalystAgent (stage 10)
  todPremiumFactor: number | null;
  todNearestStation: string | null;
  todWalkTimeMinutes: number | null;
  // StreetViewAuditAgent (stage 12)
  streetViewScore: number | null;
  streetViewTruckAccess: boolean | null;
  // CompetitorSiteAgent (stage 19)
  moatScore: number | null;
  competitorDensityScore: number | null;
  // ModularClusteringAgent (stage 18)
  clusterId: string | null;
  clusterParcelCount: number | null;
  // FinancingStructureAgent (stage 22)
  equityIrrPct: number | null;
  waccPct: number | null;
  dscr: number | null;
  grantCaptureEur: number | null;
  // MacroRegimeAgent (stage 1)
  macroRegimeDemand: string | null;
  macroFeasible: boolean | null;
}

/** Google Maps deep-link for a candidate — by place_id when known, else lat/lon.
 * Pure (no map deps) so both the map popup and the Report tab share one source. */
export function swarmGoogleMapsUrl(p: SwarmCandidateProperties): string | null {
  if (p.placeId) {
    return `https://www.google.com/maps/search/?api=1&query=${encodeURIComponent(
      p.name ?? '',
    )}&query_place_id=${encodeURIComponent(p.placeId)}`;
  }
  if (p.latitude != null && p.longitude != null) {
    return `https://www.google.com/maps/search/?api=1&query=${p.latitude},${p.longitude}`;
  }
  return null;
}

/** A single geocoded candidate as a GeoJSON Point feature. */
export interface SwarmCandidateFeature {
  type: 'Feature';
  geometry: { type: 'Point'; coordinates: [number, number] };
  properties: SwarmCandidateProperties;
}

/** Compact facet counts so the map can render a legend without a 2nd call. */
export interface SwarmCandidatesSummary {
  total: number;
  byAssetClass: Record<string, number>;
  byCountry: Record<string, number>;
}

/** The full GeoJSON FeatureCollection payload. */
export interface SwarmCandidatesResponse {
  type: 'FeatureCollection';
  features: SwarmCandidateFeature[];
  summary: SwarmCandidatesSummary;
}

export interface GetSwarmCandidatesParams {
  assetClass?: string;
  country?: string;
  limit?: number;
}

const EMPTY_SUMMARY: SwarmCandidatesSummary = { total: 0, byAssetClass: {}, byCountry: {} };

/** Defensive narrowing of the upstream GeoJSON — drops malformed features. */
function normalizeCandidates(payload: Partial<SwarmCandidatesResponse>): SwarmCandidatesResponse {
  const features = Array.isArray(payload.features)
    ? payload.features.filter(
        (f): f is SwarmCandidateFeature =>
          !!f &&
          f.type === 'Feature' &&
          !!f.geometry &&
          f.geometry.type === 'Point' &&
          Array.isArray(f.geometry.coordinates) &&
          f.geometry.coordinates.length === 2 &&
          Number.isFinite(f.geometry.coordinates[0]) &&
          Number.isFinite(f.geometry.coordinates[1]),
      )
    : [];
  const summary = payload.summary ?? EMPTY_SUMMARY;
  return {
    type: 'FeatureCollection',
    features,
    summary: {
      total: typeof summary.total === 'number' ? summary.total : features.length,
      byAssetClass: summary.byAssetClass ?? {},
      byCountry: summary.byCountry ?? {},
    },
  };
}

export async function getSwarmCandidates(
  { assetClass, country, limit = 5000 }: GetSwarmCandidatesParams = {},
): Promise<SwarmCandidatesResponse> {
  const params = new URLSearchParams();
  if (assetClass) params.set('asset_class', assetClass);
  if (country) params.set('country', country);
  params.set('limit', String(limit));
  const payload = await fetchJson<Partial<SwarmCandidatesResponse>>(
    `/api/swarm-candidates?${params.toString()}`,
    undefined,
    'Could not load swarm candidates',
  );
  return normalizeCandidates(payload);
}

/* -------------------------------------------------------------------------- */
/* LandIntel "Voids" overlay — `GET /api/v1/swarm/voids`                      */
/* -------------------------------------------------------------------------- */

/** Per-feature properties of a topological void polygon (probable vacant land). */
export interface SwarmVoidProperties {
  voidPolygonId: string | null;
  rank: number | null;
  centroidLat: number | null;
  centroidLon: number | null;
  radiusM: number | null;
  persistenceSnr: number | null;
  method: string | null;
  h3Cells: string[];
  catalystAnchorIds: string[];
}

/** A void polygon as a GeoJSON Polygon (circle approx) or Point geometry. */
export interface SwarmVoidFeature {
  type: 'Feature';
  geometry:
    | { type: 'Polygon'; coordinates: number[][][] }
    | { type: 'Point'; coordinates: [number, number] };
  properties: SwarmVoidProperties;
}

/** Provenance of the latest land run whose voids are being shown. */
export interface SwarmVoidsSummary {
  total: number;
  runRef: string | null;
  countryIso2: string | null;
  regionLabel: string | null;
  assetClass: string | null;
}

export interface SwarmVoidsResponse {
  type: 'FeatureCollection';
  features: SwarmVoidFeature[];
  summary: SwarmVoidsSummary;
}

const EMPTY_VOIDS_SUMMARY: SwarmVoidsSummary = {
  total: 0,
  runRef: null,
  countryIso2: null,
  regionLabel: null,
  assetClass: null,
};

/** Defensive narrowing of the upstream voids GeoJSON — drops malformed
 *  features so the overlay never throws on a partial/empty backend. */
function normalizeVoids(payload: Partial<SwarmVoidsResponse>): SwarmVoidsResponse {
  const features = Array.isArray(payload.features)
    ? payload.features.filter(
        (f): f is SwarmVoidFeature =>
          !!f &&
          f.type === 'Feature' &&
          !!f.geometry &&
          (f.geometry.type === 'Polygon' || f.geometry.type === 'Point') &&
          Array.isArray(f.geometry.coordinates),
      )
    : [];
  const summary = payload.summary ?? EMPTY_VOIDS_SUMMARY;
  return {
    type: 'FeatureCollection',
    features,
    summary: {
      total: typeof summary.total === 'number' ? summary.total : features.length,
      runRef: typeof summary.runRef === 'string' ? summary.runRef : null,
      countryIso2: typeof summary.countryIso2 === 'string' ? summary.countryIso2 : null,
      regionLabel: typeof summary.regionLabel === 'string' ? summary.regionLabel : null,
      assetClass: typeof summary.assetClass === 'string' ? summary.assetClass : null,
    },
  };
}

/** Exposed for unit tests — the pure narrowing without a fetch. */
export const __normalizeSwarmVoidsForTest = normalizeVoids;

export async function getSwarmVoids(): Promise<SwarmVoidsResponse> {
  const payload = await fetchJson<Partial<SwarmVoidsResponse>>(
    '/api/swarm-voids',
    undefined,
    'Could not load swarm voids',
  );
  return normalizeVoids(payload);
}

/* -------------------------------------------------------------------------- */
/* Mission Control (M5) — `GET /api/v1/swarm/telemetry`                        */
/* -------------------------------------------------------------------------- */

/** Swarm runtime posture: enable state, mode, fan-out, and target country. */
export interface SwarmPosture {
  enabled: boolean;
  mode: 'shadow' | 'live';
  assetClasses: string[];
  countryIso2: string;
  regionSource: string;
  regionConcurrency: number;
  deskConcurrency: number;
  subagentDag: boolean;
}

/** Cost-unit ledger: ceiling vs spent vs remaining. */
export interface SwarmSpendUnits {
  ceiling: number;
  spent: number;
  remaining: number;
}

/** USD ledger: ceiling vs spent, plus a per-provider dollar envelope. */
export interface SwarmSpendUsd {
  ceiling: number;
  spent: number;
  byProvider: Record<string, number>;
}

/** Full spend posture: unit + USD ledgers, LLM totals, and kill-switch state. */
export interface SwarmSpend {
  units: SwarmSpendUnits;
  usd: SwarmSpendUsd;
  llmCostUsd: number;
  llmCalls: number;
  killSwitchTripped: boolean;
}

/** Per-provider model mix: cost + call share (0..1). */
export interface SwarmModelMixEntry {
  provider: string;
  calls: number;
  costUsd: number;
  costShare: number;
  callShare: number;
}

/**
 * Inner telemetry bucket from `get_llm_metrics_snapshot()` — these fields stay
 * snake_case because they are forwarded verbatim from the Python snapshot.
 */
export interface SwarmTelemetryBucket {
  calls: number;
  failures: number;
  input_tokens: number;
  output_tokens: number;
  cost_usd: number;
  latency_ms_avg: number;
  latency_ms_p50: number;
  latency_ms_p95: number;
  latency_ms_p99: number;
}

/** Throughput rollup: cycles, coverage, desks, and KG size. */
export interface SwarmThroughput {
  cycleCount: number;
  desksRun: number;
  regionsCovered: number;
  continentsCovered: string[];
  kgEntities: number;
}

/** One planned/executed sub-agent within a desk. */
export interface SwarmSubAgent {
  role: string;
  provider: string;
  model: string;
  tier: string;
  estimatedCostUnits: number;
  dependsOn: string[];
  notes: string[];
}

/** An asset-class desk within a region for the current cycle. */
export interface SwarmAgentDesk {
  assetClass: string | null;
  action: DeskAction | string | null;
  specialist: string | null;
  estimatedCostUnits: number;
  subAgents: SwarmSubAgent[];
}

/** A region node holding one or more desks. */
export interface SwarmAgentRegion {
  regionLabel: string;
  desks: SwarmAgentDesk[];
}

/** The live agent tree: Swarm Master → regions → desks → sub-agents. */
export interface SwarmAgentTree {
  cycleId: string | null;
  mode: string | null;
  startedAt: string | null;
  regions: SwarmAgentRegion[];
}

/** Full Mission Control telemetry payload (`GET /api/v1/swarm/telemetry`). */
export interface SwarmTelemetry {
  posture: SwarmPosture;
  spend: SwarmSpend;
  modelMix: SwarmModelMixEntry[];
  byRole: Record<string, SwarmTelemetryBucket>;
  byRegion: Record<string, SwarmTelemetryBucket>;
  throughput: SwarmThroughput;
  agentTree: SwarmAgentTree;
  cycleCount: number;
}

const EMPTY_POSTURE: SwarmPosture = {
  enabled: false,
  mode: 'shadow',
  assetClasses: [],
  countryIso2: '',
  regionSource: '',
  regionConcurrency: 0,
  deskConcurrency: 0,
  subagentDag: false,
};

const EMPTY_SPEND: SwarmSpend = {
  units: { ceiling: 0, spent: 0, remaining: 0 },
  usd: { ceiling: 0, spent: 0, byProvider: {} },
  llmCostUsd: 0,
  llmCalls: 0,
  killSwitchTripped: false,
};

const EMPTY_AGENT_TREE: SwarmAgentTree = {
  cycleId: null,
  mode: null,
  startedAt: null,
  regions: [],
};

function num(v: unknown, fallback = 0): number {
  return typeof v === 'number' && Number.isFinite(v) ? v : fallback;
}

function strArray(v: unknown): string[] {
  return Array.isArray(v) ? v.filter((x): x is string => typeof x === 'string') : [];
}

function normalizeBuckets(v: unknown): Record<string, SwarmTelemetryBucket> {
  if (!v || typeof v !== 'object') return {};
  const out: Record<string, SwarmTelemetryBucket> = {};
  for (const [key, raw] of Object.entries(v as Record<string, unknown>)) {
    const r = (raw ?? {}) as Record<string, unknown>;
    out[key] = {
      calls: num(r.calls),
      failures: num(r.failures),
      input_tokens: num(r.input_tokens),
      output_tokens: num(r.output_tokens),
      cost_usd: num(r.cost_usd),
      latency_ms_avg: num(r.latency_ms_avg),
      latency_ms_p50: num(r.latency_ms_p50),
      latency_ms_p95: num(r.latency_ms_p95),
      latency_ms_p99: num(r.latency_ms_p99),
    };
  }
  return out;
}

function normalizeModelMix(v: unknown): SwarmModelMixEntry[] {
  if (!Array.isArray(v)) return [];
  return v
    .filter((e): e is Record<string, unknown> => !!e && typeof e === 'object')
    .map((e) => ({
      provider: typeof e.provider === 'string' ? e.provider : 'unknown',
      calls: num(e.calls),
      costUsd: num(e.costUsd),
      costShare: num(e.costShare),
      callShare: num(e.callShare),
    }));
}

function normalizeSubAgents(v: unknown): SwarmSubAgent[] {
  if (!Array.isArray(v)) return [];
  return v
    .filter((s): s is Record<string, unknown> => !!s && typeof s === 'object')
    .map((s) => ({
      role: typeof s.role === 'string' ? s.role : 'unknown',
      provider: typeof s.provider === 'string' ? s.provider : '',
      model: typeof s.model === 'string' ? s.model : '',
      tier: typeof s.tier === 'string' ? s.tier : '',
      estimatedCostUnits: num(s.estimatedCostUnits),
      dependsOn: strArray(s.dependsOn),
      notes: strArray(s.notes),
    }));
}

function normalizeAgentTree(v: unknown): SwarmAgentTree {
  if (!v || typeof v !== 'object') return EMPTY_AGENT_TREE;
  const tree = v as Record<string, unknown>;
  const regions = Array.isArray(tree.regions)
    ? tree.regions
        .filter((r): r is Record<string, unknown> => !!r && typeof r === 'object')
        .map((r) => ({
          regionLabel: typeof r.regionLabel === 'string' ? r.regionLabel : 'unknown',
          desks: Array.isArray(r.desks)
            ? r.desks
                .filter((d): d is Record<string, unknown> => !!d && typeof d === 'object')
                .map((d) => ({
                  assetClass: typeof d.assetClass === 'string' ? d.assetClass : null,
                  action: typeof d.action === 'string' ? d.action : null,
                  specialist: typeof d.specialist === 'string' ? d.specialist : null,
                  estimatedCostUnits: num(d.estimatedCostUnits),
                  subAgents: normalizeSubAgents(d.subAgents),
                }))
            : [],
        }))
    : [];
  return {
    cycleId: typeof tree.cycleId === 'string' ? tree.cycleId : null,
    mode: typeof tree.mode === 'string' ? tree.mode : null,
    startedAt: typeof tree.startedAt === 'string' ? tree.startedAt : null,
    regions,
  };
}

/** Defensive narrowing of the upstream telemetry — never throws on gaps. */
function normalizeTelemetry(payload: Partial<SwarmTelemetry>): SwarmTelemetry {
  const posture = (payload.posture ?? {}) as Partial<SwarmPosture>;
  const spend = (payload.spend ?? {}) as Partial<SwarmSpend>;
  const spendUnits = (spend.units ?? {}) as Partial<SwarmSpendUnits>;
  const spendUsd = (spend.usd ?? {}) as Partial<SwarmSpendUsd>;
  const throughput = (payload.throughput ?? {}) as Partial<SwarmThroughput>;

  return {
    posture: {
      enabled: posture.enabled ?? EMPTY_POSTURE.enabled,
      mode: posture.mode === 'live' ? 'live' : 'shadow',
      assetClasses: strArray(posture.assetClasses),
      countryIso2: posture.countryIso2 ?? EMPTY_POSTURE.countryIso2,
      regionSource: posture.regionSource ?? EMPTY_POSTURE.regionSource,
      regionConcurrency: num(posture.regionConcurrency),
      deskConcurrency: num(posture.deskConcurrency),
      subagentDag: posture.subagentDag ?? EMPTY_POSTURE.subagentDag,
    },
    spend: {
      units: {
        ceiling: num(spendUnits.ceiling),
        spent: num(spendUnits.spent),
        remaining: num(spendUnits.remaining),
      },
      usd: {
        ceiling: num(spendUsd.ceiling),
        spent: num(spendUsd.spent),
        byProvider:
          spendUsd.byProvider && typeof spendUsd.byProvider === 'object'
            ? (spendUsd.byProvider as Record<string, number>)
            : {},
      },
      llmCostUsd: num(spend.llmCostUsd),
      llmCalls: num(spend.llmCalls),
      killSwitchTripped: spend.killSwitchTripped ?? EMPTY_SPEND.killSwitchTripped,
    },
    modelMix: normalizeModelMix(payload.modelMix),
    byRole: normalizeBuckets(payload.byRole),
    byRegion: normalizeBuckets(payload.byRegion),
    throughput: {
      cycleCount: num(throughput.cycleCount),
      desksRun: num(throughput.desksRun),
      regionsCovered: num(throughput.regionsCovered),
      continentsCovered: strArray(throughput.continentsCovered),
      kgEntities: num(throughput.kgEntities),
    },
    agentTree: normalizeAgentTree(payload.agentTree),
    cycleCount: num(payload.cycleCount),
  };
}

export async function fetchSwarmTelemetry(limit = 50): Promise<SwarmTelemetry> {
  const payload = await fetchJson<Partial<SwarmTelemetry>>(
    `/api/swarm-telemetry?limit=${encodeURIComponent(String(limit))}`,
    undefined,
    'Could not load swarm telemetry',
  );
  return normalizeTelemetry(payload);
}

/* -------------------------------------------------------------------------- */
/* Run launcher (Phase C) — start / stop / status                             */
/* -------------------------------------------------------------------------- */

/** Discovery LLM family for a run. */
export type SwarmProvider = 'claude' | 'deepseek';

/** Geo/API provider tier — Google (paid) or Free/OSM (zero-cost). */
export type SwarmGeoProvider = 'google' | 'free';

/** Web search provider — tiered swarm selectable from cockpit. */
export type SwarmWebSearchProvider = 'deepseek_ddg' | 'brave' | 'tavily' | 'serper';

/** Web search provider with metadata for multi-select UI. */
export interface WebSearchProviderOption {
  value: SwarmWebSearchProvider;
  label: string;
  description: string;
  cost: string;
  requiresKey: boolean;
}

/** All available web search providers with metadata. */
export const WEB_SEARCH_PROVIDERS: WebSearchProviderOption[] = [
  { value: 'tavily', label: 'Tavily', description: 'AI-optimized real-time search', cost: 'Free tier (1k/mo)', requiresKey: true },
  { value: 'brave', label: 'Brave', description: 'Independent privacy-first index', cost: '$5/1k queries', requiresKey: true },
  { value: 'serper', label: 'Serper', description: 'Google SERP via API', cost: '$0.30/1k queries', requiresKey: true },
  { value: 'deepseek_ddg', label: 'DDG (Free)', description: 'DuckDuckGo — zero cost, always available', cost: 'Free', requiresKey: false },
];

/** Cockpit launch request — focus the autonomous walk on chosen countries
 *  with chosen provider families. Mirrors FastAPI `SwarmRunRequest`. */
export interface SwarmRunRequest {
  /** ISO-3166-1 alpha-2 codes (≥1). */
  countries: string[];
  provider: SwarmProvider;
  /** Geo provider tier: 'google' (paid, full signal) | 'free' (OSM/Overpass, zero-cost). Default 'free'. */
  geoProvider?: SwarmGeoProvider;
  /** Ordered web search providers — first available wins, cascades down. */
  webSearchProviders?: SwarmWebSearchProvider[];
  /** Default 'shadow' (shadow plans only, spends nothing). */
  mode?: 'shadow' | 'live';
  /** Wall-clock stop in hours. Default 12. `0` means unlimited / no time cap. */
  hours?: number;
  /** Auto-stop once the discovery walk is exhausted (no new regions/candidates). */
  stopWhenExhausted?: boolean;
  /** H3 discovery depth (int 2–6, default 2). 2 = Coarse (~365km cells), 3 = Balanced (~140km), 4 = Deep (~50km, richer + costlier). */
  regionResolution?: number;
  /** Per-run money fuse in USD (0–10000, default 50). `0` = uncapped; the daemon pauses the day cleanly when spend hits it. */
  usdCeiling?: number;
}

export interface SwarmRunResponse {
  started: boolean;
  daemonPid?: number;
  workerPids?: number[];
  countries?: string[];
  provider?: SwarmProvider;
  mode?: string;
  maxHours?: number;
  regionsReset?: number;
  startedAt?: string;
  error?: string;
}

export interface SwarmRunStatus {
  running: boolean;
  daemonPid: number | null;
  workerPids: number[];
  posture: Record<string, unknown>;
}

export async function startSwarmRun(req: SwarmRunRequest): Promise<SwarmRunResponse> {
  return fetchJson<SwarmRunResponse>(
    '/api/swarm-run',
    {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(req),
    },
    'Could not start the swarm run',
  );
}

export async function stopSwarmRun(): Promise<{ stopped: boolean }> {
  return fetchJson<{ stopped: boolean }>(
    '/api/swarm-stop',
    { method: 'POST' },
    'Could not stop the swarm run',
  );
}

export async function getSwarmRunStatus(): Promise<SwarmRunStatus> {
  const payload = await fetchJson<Partial<SwarmRunStatus>>(
    '/api/swarm-run-status',
    undefined,
    'Could not load swarm run status',
  );
  return {
    running: !!payload.running,
    daemonPid: typeof payload.daemonPid === 'number' ? payload.daemonPid : null,
    workerPids: Array.isArray(payload.workerPids) ? payload.workerPids : [],
    posture:
      payload.posture && typeof payload.posture === 'object'
        ? (payload.posture as Record<string, unknown>)
        : {},
  };
}

/* -------------------------------------------------------------------------- */
/* Monitor · History — `GET /api/v1/swarm/sessions`                           */
/* -------------------------------------------------------------------------- */

/** Lifecycle status of one operator-launched run session. */
export type SwarmSessionStatus = 'running' | 'stopped' | 'ended';

/**
 * One past-or-active run session, as returned by `GET /api/v1/swarm/sessions`.
 * Mirrors `src/runtime/swarm/sessions.py::swarm_sessions`. `durationSeconds` and
 * `candidatesDiscovered` are honestly `null` when not derivable → render "—".
 */
export interface SwarmSession {
  sessionId: string;
  status: SwarmSessionStatus;
  startedAt: string;
  stoppedAt: string | null;
  durationSeconds: number | null;
  countries: string[];
  provider: string;
  mode: string;
  maxHours: number | null;
  daemonPid: number | null;
  regionsReset: number;
  cycles: number;
  desksRun: number;
  regionsCovered: number;
  geoEnriched: number;
  usdSpent: number;
  candidatesDiscovered: number | null;
}

export interface SwarmSessionsResponse {
  sessions: SwarmSession[];
  count: number;
}

/** Number that stays `null` when absent (so the UI can render "—"). */
function numOrNull(v: unknown): number | null {
  return typeof v === 'number' && Number.isFinite(v) ? v : null;
}

/**
 * Defensive narrowing of a single session record — guarantees every field
 * exists and is the right type even if an older backend omits some. Skips a
 * record without a usable `sessionId` (the caller filters out `null`).
 */
function normalizeSession(raw: unknown): SwarmSession | null {
  if (!raw || typeof raw !== 'object') return null;
  const r = raw as Record<string, unknown>;
  const sessionId = typeof r.sessionId === 'string' ? r.sessionId : '';
  if (!sessionId) return null;
  const status: SwarmSessionStatus =
    r.status === 'running' || r.status === 'stopped' || r.status === 'ended'
      ? r.status
      : 'ended';
  return {
    sessionId,
    status,
    startedAt: typeof r.startedAt === 'string' ? r.startedAt : '',
    stoppedAt: typeof r.stoppedAt === 'string' ? r.stoppedAt : null,
    durationSeconds: numOrNull(r.durationSeconds),
    countries: strArray(r.countries),
    provider: typeof r.provider === 'string' ? r.provider : '',
    mode: typeof r.mode === 'string' ? r.mode : 'shadow',
    maxHours: numOrNull(r.maxHours),
    daemonPid: numOrNull(r.daemonPid),
    regionsReset: num(r.regionsReset),
    cycles: num(r.cycles),
    desksRun: num(r.desksRun),
    regionsCovered: num(r.regionsCovered),
    geoEnriched: num(r.geoEnriched),
    usdSpent: num(r.usdSpent),
    candidatesDiscovered: numOrNull(r.candidatesDiscovered),
  };
}

/** Exposed for unit tests — the pure record narrowing without a fetch. */
export const __normalizeSwarmSessionForTest = normalizeSession;

export async function getSwarmSessions(limit = 50): Promise<SwarmSessionsResponse> {
  const payload = await fetchJson<Partial<SwarmSessionsResponse>>(
    `/api/swarm-sessions?limit=${encodeURIComponent(String(limit))}`,
    undefined,
    'Could not load swarm sessions',
  );
  const sessions = Array.isArray(payload.sessions)
    ? payload.sessions
        .map((s) => normalizeSession(s))
        .filter((s): s is SwarmSession => s !== null)
    : [];
  return { sessions, count: sessions.length };
}

/* -------------------------------------------------------------------------- */
/* LLM Wiki (Self-Improving Memory / Drift layer)                             */
/* GET /api/swarm-wiki        — index of all compiled wiki entries             */
/* GET /api/swarm-wiki-entry/[section]/[name] — single entry Markdown         */
/* POST /api/swarm-wiki-consolidate — trigger the Drift consolidation daemon   */
/* -------------------------------------------------------------------------- */

/** A single compiled wiki entry on disk. */
export interface SwarmWikiEntry {
  section: string;
  name: string;
  path: string;
  sizeBytes: number;
  modifiedAt: string;
}

/** Index response from `GET /api/swarm-wiki`. */
export interface SwarmWikiIndex {
  entries: SwarmWikiEntry[];
  count: number;
}

/** Full content response for a single wiki entry. */
export interface SwarmWikiContent {
  section: string;
  name: string;
  content: string;
}

/** Summary returned after triggering a consolidation run. */
export interface SwarmConsolidationResult {
  status: 'success' | 'skipped';
  reason?: string;
  started_at?: string;
  finished_at?: string;
  sections_compiled?: string[];
  entities_pruned?: number;
  raw_items_processed?: number;
}

function normalizeWikiEntry(raw: unknown): SwarmWikiEntry | null {
  if (!raw || typeof raw !== 'object') return null;
  const r = raw as Record<string, unknown>;
  const section = typeof r.section === 'string' ? r.section : '';
  const name = typeof r.name === 'string' ? r.name : '';
  if (!name) return null;
  return {
    section,
    name,
    path: typeof r.path === 'string' ? r.path : `${section}/${name}.md`,
    sizeBytes: typeof r.sizeBytes === 'number' ? r.sizeBytes : Number(r.sizeBytes ?? 0),
    modifiedAt: typeof r.modifiedAt === 'string' ? r.modifiedAt : '',
  };
}

/** Fetch the LLM-Wiki index — all synthesised entries (section + name pairs). */
export async function getSwarmWikiIndex(): Promise<SwarmWikiIndex> {
  const payload = await fetchJson<Partial<SwarmWikiIndex>>(
    '/api/swarm-wiki',
    undefined,
    'Could not load swarm wiki index',
  );
  const entries = Array.isArray(payload.entries)
    ? payload.entries.map(normalizeWikiEntry).filter((e): e is SwarmWikiEntry => e !== null)
    : [];
  return { entries, count: entries.length };
}

/** Fetch the Markdown content of one specific wiki entry. */
export async function getSwarmWikiEntry(
  section: string,
  name: string,
): Promise<SwarmWikiContent> {
  const payload = await fetchJson<Partial<SwarmWikiContent>>(
    `/api/swarm-wiki-entry/${encodeURIComponent(section)}/${encodeURIComponent(name)}`,
    undefined,
    `Could not load wiki entry ${section}/${name}`,
  );
  return {
    section: typeof payload.section === 'string' ? payload.section : section,
    name: typeof payload.name === 'string' ? payload.name : name,
    content: typeof payload.content === 'string' ? payload.content : '',
  };
}

/** Trigger the overnight consolidation daemon manually. */
export async function triggerSwarmConsolidation(
  force = false,
): Promise<SwarmConsolidationResult> {
  const payload = await fetchJson<Partial<SwarmConsolidationResult>>(
    `/api/swarm-wiki-consolidate?force=${force}`,
    { method: 'POST' },
    'Could not trigger wiki consolidation',
  );
  return {
    status: payload.status === 'skipped' ? 'skipped' : 'success',
    reason: typeof payload.reason === 'string' ? payload.reason : undefined,
    started_at: typeof payload.started_at === 'string' ? payload.started_at : undefined,
    finished_at: typeof payload.finished_at === 'string' ? payload.finished_at : undefined,
    sections_compiled: Array.isArray(payload.sections_compiled)
      ? payload.sections_compiled
      : undefined,
    entities_pruned:
      typeof payload.entities_pruned === 'number' ? payload.entities_pruned : undefined,
    raw_items_processed:
      typeof payload.raw_items_processed === 'number' ? payload.raw_items_processed : undefined,
  };
}

export const __normalizeWikiEntryForTest = normalizeWikiEntry;

/* -------------------------------------------------------------------------- */
/* Land Runs — GET /api/v1/swarm/land-runs[/latest|/{ref}/portfolio]          */
/* -------------------------------------------------------------------------- */

/** One row in the land-runs index — a compact summary of a completed run. */
export interface LandRunIndexEntry {
  runRef: string;
  countryIso2: string;
  regionLabel: string;
  assetClass: string;
  candidates: number;
  activeCandidates: number;
  clusters: number;
  portfolioSites: number;
  macroRegimeDemand: 'hot' | 'neutral' | 'cold';
  topArbitrageSpreadEur: number;
  fastTrackEligibleCount: number;
  stagesPassed: number;
  aborted: boolean;
  timestamp: string;
}

/** Response of `GET /api/v1/swarm/land-runs` — the index plus a rollup summary. */
export interface LandRunsResponse {
  runs: LandRunIndexEntry[];
  total: number;
  summary: {
    totalRuns: number;
    totalCandidates: number;
    totalPortfolioSites: number;
    totalClusters: number;
    countriesCovered: string[];
    bestArbitrageSpreadEur: number;
    recentRuns: LandRunIndexEntry[];
  };
}

/** Response of `GET /api/v1/swarm/land-runs/{ref}/portfolio` — the full portfolio bundle. */
export interface LandRunPortfolio {
  runRef: string;
  countryIso2: string;
  regionLabel: string;
  assetClass: string;
  optimalPortfolio: Record<string, unknown>[];
  portfolioSummary: Record<string, unknown>;
  clusters: Record<string, unknown>[];
  arbitrageMatrix: Record<string, unknown>[];
  macroRegime: Record<string, unknown>;
  demandProfile: Record<string, unknown>;
  counts: Record<string, number>;
}

const EMPTY_LAND_RUNS_SUMMARY: LandRunsResponse['summary'] = {
  totalRuns: 0,
  totalCandidates: 0,
  totalPortfolioSites: 0,
  totalClusters: 0,
  countriesCovered: [],
  bestArbitrageSpreadEur: 0,
  recentRuns: [],
};

/** Defensive narrowing of one land-run index entry — drops a record without a `runRef`. */
function normalizeLandRunEntry(raw: unknown): LandRunIndexEntry | null {
  if (!raw || typeof raw !== 'object') return null;
  const r = raw as Record<string, unknown>;
  const runRef = typeof r.runRef === 'string' ? r.runRef : '';
  if (!runRef) return null;
  return {
    runRef,
    countryIso2: typeof r.countryIso2 === 'string' ? r.countryIso2 : '',
    regionLabel: typeof r.regionLabel === 'string' ? r.regionLabel : '',
    assetClass: typeof r.assetClass === 'string' ? r.assetClass : '',
    candidates: num(r.candidates),
    activeCandidates: num(r.activeCandidates),
    clusters: num(r.clusters),
    portfolioSites: num(r.portfolioSites),
    macroRegimeDemand:
      r.macroRegimeDemand === 'hot' || r.macroRegimeDemand === 'cold'
        ? r.macroRegimeDemand
        : 'neutral',
    topArbitrageSpreadEur: num(r.topArbitrageSpreadEur),
    fastTrackEligibleCount: num(r.fastTrackEligibleCount),
    stagesPassed: num(r.stagesPassed),
    aborted: !!r.aborted,
    timestamp: typeof r.timestamp === 'string' ? r.timestamp : '',
  };
}

/** Exposed for unit tests — the pure entry narrowing without a fetch. */
export const __normalizeLandRunEntryForTest = normalizeLandRunEntry;

function rec(v: unknown): Record<string, unknown> {
  return v && typeof v === 'object' ? (v as Record<string, unknown>) : {};
}

function recArray(v: unknown): Record<string, unknown>[] {
  return Array.isArray(v) ? v.filter((x): x is Record<string, unknown> => !!x && typeof x === 'object') : [];
}

export async function getLandRuns(
  opts: { limit?: number; country?: string; assetClass?: string } = {},
): Promise<LandRunsResponse> {
  const { limit = 20, country, assetClass } = opts;
  const params = new URLSearchParams();
  params.set('limit', String(limit));
  if (country) params.set('country', country);
  if (assetClass) params.set('asset_class', assetClass);
  const payload = await fetchJson<Partial<LandRunsResponse>>(
    `/api/swarm-land-runs?${params.toString()}`,
    undefined,
    'Could not load land runs',
  );
  const runs = Array.isArray(payload.runs)
    ? payload.runs.map(normalizeLandRunEntry).filter((r): r is LandRunIndexEntry => r !== null)
    : [];
  const s = (payload.summary ?? {}) as Partial<LandRunsResponse['summary']>;
  return {
    runs,
    total: num(payload.total, runs.length),
    summary: {
      totalRuns: num(s.totalRuns, EMPTY_LAND_RUNS_SUMMARY.totalRuns),
      totalCandidates: num(s.totalCandidates),
      totalPortfolioSites: num(s.totalPortfolioSites),
      totalClusters: num(s.totalClusters),
      countriesCovered: strArray(s.countriesCovered),
      bestArbitrageSpreadEur: num(s.bestArbitrageSpreadEur),
      recentRuns: Array.isArray(s.recentRuns)
        ? s.recentRuns.map(normalizeLandRunEntry).filter((r): r is LandRunIndexEntry => r !== null)
        : [],
    },
  };
}

export async function getLatestLandRun(
  opts: { country?: string; assetClass?: string } = {},
): Promise<LandRunIndexEntry | null> {
  const { country, assetClass } = opts;
  const params = new URLSearchParams();
  if (country) params.set('country', country);
  if (assetClass) params.set('asset_class', assetClass);
  const qs = params.toString();
  const payload = await fetchJson<unknown>(
    `/api/swarm-land-runs/latest${qs ? `?${qs}` : ''}`,
    undefined,
    'Could not load the latest land run',
  );
  return normalizeLandRunEntry(payload);
}

export async function getLandRunPortfolio(runRef: string): Promise<LandRunPortfolio> {
  const payload = await fetchJson<Partial<LandRunPortfolio>>(
    `/api/swarm-land-runs/${encodeURIComponent(runRef)}/portfolio`,
    undefined,
    'Could not load the land-run portfolio',
  );
  const counts = rec(payload.counts);
  return {
    runRef: typeof payload.runRef === 'string' ? payload.runRef : runRef,
    countryIso2: typeof payload.countryIso2 === 'string' ? payload.countryIso2 : '',
    regionLabel: typeof payload.regionLabel === 'string' ? payload.regionLabel : '',
    assetClass: typeof payload.assetClass === 'string' ? payload.assetClass : '',
    optimalPortfolio: recArray(payload.optimalPortfolio),
    portfolioSummary: rec(payload.portfolioSummary),
    clusters: recArray(payload.clusters),
    arbitrageMatrix: recArray(payload.arbitrageMatrix),
    macroRegime: rec(payload.macroRegime),
    demandProfile: rec(payload.demandProfile),
    counts: Object.fromEntries(
      Object.entries(counts).map(([k, v]) => [k, num(v)] as const),
    ),
  };
}

