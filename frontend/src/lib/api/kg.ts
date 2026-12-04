import { fetchJson } from './errors';

/**
 * Cross-run Knowledge Graph — types + fetchers for the /swarm Graph tab.
 *
 * Mirrors the FastAPI contract:
 *   • `GET /api/v1/kg/graph`  → `{ nodes, links, total, truncated }` shaped
 *     for `react-force-graph` (node `id`/`label`, links by `source`/`target`).
 *   • `GET /api/v1/kg/stats`  → headline counts + a cumulative growth series.
 *
 * Both payloads are defensively normalized (drop malformed rows, coerce
 * numbers, never throw on gaps) the same way `lib/api/swarm.ts` narrows the
 * upstream candidate GeoJSON.
 */

/* -------------------------------------------------------------------------- */
/* Canonical predicates                                                       */
/* -------------------------------------------------------------------------- */

/** The canonical KG edge predicates (upper-snake, server-side names).
 *  Mirrors the backend `GRAPHRAG_PREDICATES` land-domain set. */
export const KG_PREDICATES = [
  'OWNS',
  'LISTED_BY',
  'ANCHORED_BY',
  'NEAR',
  'WITHIN',
  'ADJACENT_TO',
  'REZONING_CANDIDATE_OF',
] as const;

export type KgPredicate = (typeof KG_PREDICATES)[number];

/** Short human label for a predicate (for chips/legends). */
export const KG_PREDICATE_LABEL: Record<string, string> = {
  OWNS: 'Owns',
  LISTED_BY: 'Listed by',
  ANCHORED_BY: 'Anchored by',
  NEAR: 'Near',
  WITHIN: 'Within',
  ADJACENT_TO: 'Adjacent to',
  REZONING_CANDIDATE_OF: 'Rezoning candidate of',
};

/* -------------------------------------------------------------------------- */
/* `GET /api/v1/kg/graph`                                                      */
/* -------------------------------------------------------------------------- */

/** One KG entity, rendered as a force-graph node. */
export interface KgNode {
  id: string;
  label: string | null;
  assetClass: string | null;
  country: string | null;
  /** Sub-national region (state/province). Drives region clustering + hulls. */
  region: string | null;
  /** Locality (city/town). Finer-grained territory than region. */
  locality: string | null;
  entityType: string | null;
  degree: number;
  lat: number | null;
  lon: number | null;
  relevance: number | null;
  confidence: number | null;
  industryLabel: string | null;
  volumeTpd: number | null;
  firstSeenRun: string | null;
  lastSeenRun: string | null;
}

/** One KG edge, rendered as a force-graph link. */
export interface KgLink {
  source: string;
  target: string;
  predicate: string;
  confidence: number;
  evidenceRunRefs: string[];
}

/** Graph-wide totals (KG size + how many matched the active filters). */
export interface KgGraphTotals {
  nodes: number;
  edges: number;
  matchedNodes: number;
}

/** Full `GET /api/v1/kg/graph` payload. */
export interface KgGraphResponse {
  nodes: KgNode[];
  links: KgLink[];
  total: KgGraphTotals;
  truncated: boolean;
}

/** The "different assumptions" knobs that drive the server-side query. */
export interface KgGraphFilters {
  /** Country ISO2 (e.g. `MY`). Empty = all. */
  country?: string;
  /** Asset class (lowercase slug). Empty = all. */
  assetClass?: string;
  /** Active predicate filter. Empty = all predicates. */
  predicates?: string[];
  /** Minimum edge confidence, 0..1. */
  minConfidence?: number;
  /** Only nodes first seen at/after this run ref. Empty = all of history. */
  sinceRun?: string;
  /** Node-count cap (default 1500, max 20000). */
  limit?: number;
  /**
   * Ego/expand mode: an entity id whose neighbourhood (within `depth` hops) the
   * backend returns unfiltered + uncapped. When set, all other filters are
   * ignored server-side. Empty = normal (filtered) mode.
   */
  focus?: string;
  /** Ego-net radius in hops (1..3). Only meaningful alongside `focus`. */
  depth?: number;
}

const EMPTY_GRAPH: KgGraphResponse = {
  nodes: [],
  links: [],
  total: { nodes: 0, edges: 0, matchedNodes: 0 },
  truncated: false,
};

function numOrNull(v: unknown): number | null {
  return typeof v === 'number' && Number.isFinite(v) ? v : null;
}

function num(v: unknown, fallback = 0): number {
  return typeof v === 'number' && Number.isFinite(v) ? v : fallback;
}

function strOrNull(v: unknown): string | null {
  return typeof v === 'string' ? v : null;
}

function strArray(v: unknown): string[] {
  return Array.isArray(v) ? v.filter((x): x is string => typeof x === 'string') : [];
}

/** Drops malformed nodes (no string `id`) and coerces every numeric field. */
function normalizeNode(raw: unknown): KgNode | null {
  if (!raw || typeof raw !== 'object') return null;
  const r = raw as Record<string, unknown>;
  if (typeof r.id !== 'string' || r.id.length === 0) return null;
  return {
    id: r.id,
    label: strOrNull(r.label),
    assetClass: strOrNull(r.assetClass),
    country: strOrNull(r.country),
    region: strOrNull(r.region),
    locality: strOrNull(r.locality),
    entityType: strOrNull(r.entityType),
    degree: num(r.degree),
    lat: numOrNull(r.lat),
    lon: numOrNull(r.lon),
    relevance: numOrNull(r.relevance),
    confidence: numOrNull(r.confidence),
    industryLabel: strOrNull(r.industryLabel),
    volumeTpd: numOrNull(r.volumeTpd),
    firstSeenRun: strOrNull(r.firstSeenRun),
    lastSeenRun: strOrNull(r.lastSeenRun),
  };
}

/** Drops links missing string endpoints. */
function normalizeLink(raw: unknown): KgLink | null {
  if (!raw || typeof raw !== 'object') return null;
  const r = raw as Record<string, unknown>;
  if (typeof r.source !== 'string' || typeof r.target !== 'string') return null;
  return {
    source: r.source,
    target: r.target,
    predicate: typeof r.predicate === 'string' ? r.predicate.toUpperCase() : 'UNKNOWN',
    confidence: num(r.confidence),
    evidenceRunRefs: strArray(r.evidenceRunRefs),
  };
}

/** Defensive narrowing of the upstream graph — never throws on gaps. */
export function normalizeKgGraph(payload: Partial<KgGraphResponse> | null | undefined): KgGraphResponse {
  if (!payload || typeof payload !== 'object') return EMPTY_GRAPH;
  const nodes = Array.isArray(payload.nodes)
    ? payload.nodes.map(normalizeNode).filter((n): n is KgNode => n !== null)
    : [];
  // Only keep edges whose endpoints survived node normalization, so the force
  // graph never references a missing node (which crashes the d3 simulation).
  const keep = new Set(nodes.map((n) => n.id));
  const links = Array.isArray(payload.links)
    ? payload.links
        .map(normalizeLink)
        .filter((l): l is KgLink => l !== null && keep.has(l.source) && keep.has(l.target))
    : [];
  const total = (payload.total ?? {}) as Partial<KgGraphTotals>;
  return {
    nodes,
    links,
    total: {
      nodes: num(total.nodes, nodes.length),
      edges: num(total.edges, links.length),
      matchedNodes: num(total.matchedNodes, nodes.length),
    },
    truncated: !!payload.truncated,
  };
}

/**
 * Map the cockpit filter knobs to the BFF query string. Empty/default values
 * are omitted so the URL only carries the operator's active assumptions.
 * Exported so the hook and its unit test share one source of truth.
 */
export function kgGraphQueryString(filters: KgGraphFilters = {}): string {
  const params = new URLSearchParams();
  if (filters.country) params.set('country', filters.country);
  if (filters.assetClass) params.set('asset_class', filters.assetClass);
  if (filters.predicates && filters.predicates.length > 0) {
    params.set('predicates', filters.predicates.join(','));
  }
  if (typeof filters.minConfidence === 'number' && filters.minConfidence > 0) {
    params.set('min_confidence', String(filters.minConfidence));
  }
  if (filters.sinceRun) params.set('since_run', filters.sinceRun);
  if (typeof filters.limit === 'number' && Number.isFinite(filters.limit)) {
    params.set('limit', String(filters.limit));
  }
  // Ego/expand mode. `focus` switches the backend to neighbourhood mode (it
  // ignores the other knobs there); `depth` only travels when a focus is set.
  if (filters.focus) {
    params.set('focus', filters.focus);
    if (typeof filters.depth === 'number' && Number.isFinite(filters.depth)) {
      params.set('depth', String(filters.depth));
    }
  }
  return params.toString();
}

export async function getKgGraph(filters: KgGraphFilters = {}): Promise<KgGraphResponse> {
  const qs = kgGraphQueryString(filters);
  const payload = await fetchJson<Partial<KgGraphResponse>>(
    `/api/kg-graph${qs ? `?${qs}` : ''}`,
    undefined,
    'Could not load the knowledge graph',
  );
  return normalizeKgGraph(payload);
}

/**
 * Fetch the ego network of a single entity (click-to-expand): the focus node +
 * every node within `depth` hops + their interconnecting edges, unfiltered and
 * uncapped. Thin wrapper over `getKgGraph` in ego mode. An unknown id resolves
 * to an empty graph (the backend echoes `{ ..., focus }`).
 */
export async function fetchKgNeighbors(entityId: string, depth = 1): Promise<KgGraphResponse> {
  return getKgGraph({ focus: entityId, depth });
}

/* -------------------------------------------------------------------------- */
/* `GET /api/v1/kg/stats`                                                      */
/* -------------------------------------------------------------------------- */

/** One point in the cumulative growth series (one per first-seen run ref). */
export interface KgGrowthPoint {
  runRef: string;
  cumulativeNodes: number;
}

/** Headline KG stats for the Graph-tab control rail + growth sparkline. */
export interface KgStats {
  entityCount: number;
  edgeCount: number;
  byAssetClass: Record<string, number>;
  byCountry: Record<string, number>;
  byPredicate: Record<string, number>;
  byEntityType: Record<string, number>;
  growth: KgGrowthPoint[];
}

const EMPTY_STATS: KgStats = {
  entityCount: 0,
  edgeCount: 0,
  byAssetClass: {},
  byCountry: {},
  byPredicate: {},
  byEntityType: {},
  growth: [],
};

function normalizeCounts(v: unknown): Record<string, number> {
  if (!v || typeof v !== 'object') return {};
  const out: Record<string, number> = {};
  for (const [key, raw] of Object.entries(v as Record<string, unknown>)) {
    if (typeof raw === 'number' && Number.isFinite(raw)) out[key] = raw;
  }
  return out;
}

function normalizeGrowth(v: unknown): KgGrowthPoint[] {
  if (!Array.isArray(v)) return [];
  return v
    .filter((p): p is Record<string, unknown> => !!p && typeof p === 'object')
    .map((p) => ({
      runRef: typeof p.runRef === 'string' ? p.runRef : '',
      cumulativeNodes: num(p.cumulativeNodes),
    }))
    .filter((p) => p.runRef.length > 0);
}

/** Defensive narrowing of the upstream stats — never throws on gaps. */
export function normalizeKgStats(payload: Partial<KgStats> | null | undefined): KgStats {
  if (!payload || typeof payload !== 'object') return EMPTY_STATS;
  return {
    entityCount: num(payload.entityCount),
    edgeCount: num(payload.edgeCount),
    byAssetClass: normalizeCounts(payload.byAssetClass),
    byCountry: normalizeCounts(payload.byCountry),
    byPredicate: normalizeCounts(payload.byPredicate),
    byEntityType: normalizeCounts(payload.byEntityType),
    growth: normalizeGrowth(payload.growth),
  };
}

export async function getKgStats(): Promise<KgStats> {
  const payload = await fetchJson<Partial<KgStats>>(
    '/api/kg-stats',
    undefined,
    'Could not load knowledge-graph stats',
  );
  return normalizeKgStats(payload);
}
