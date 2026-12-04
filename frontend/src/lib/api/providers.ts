/**
 * Backbone observability — the provider layer as two cockpit surfaces:
 *   • `GET /api/providers-routing`     → the tiered model-router matrix
 *   • `GET /api/providers-health-live` → per-provider rolling-window health
 *
 * Both are pure reads over the shipped provider layer (no keys, no mutation).
 * Every payload is narrowed defensively so an older/partial backend never
 * crashes the Backbone panel.
 */
import { fetchJson } from './errors';

/* -------------------------------------------------------------------------- */
/* Types                                                                      */
/* -------------------------------------------------------------------------- */

/** One model candidate within a role's tier (cheap → premium ordering). */
export interface RoutingCandidate {
  provider: string;
  id: string;
  inPerMtok: number;
  outPerMtok: number;
  rpm: number;
  keyPresent: boolean;
  order: number;
}

/** A role → tier → ordered candidates row of the routing matrix. */
export interface RoutingRow {
  role: string;
  tier: string;
  candidates: RoutingCandidate[];
  /** Present only when the tier is mis-configured (surfaced, not thrown). */
  error?: string;
}

/** The full model-router matrix + the additive provider-layer v2 block. */
export interface RoutingMatrix {
  cascadeEnabled: boolean;
  defaultTier: string;
  roles: RoutingRow[];
  providerLayer: Record<string, unknown>;
}

/** One provider's rolling-window health snapshot. */
export interface ProviderHealthRow {
  provider: string;
  successes: number;
  failures: number;
  total: number;
  failureRate: number;
}

export interface ProviderHealthLive {
  windowSize: number;
  providers: ProviderHealthRow[];
}

/** Health tier derived from the failure rate (drives the StatusPill variant). */
export type ProviderHealthLevel = 'ready' | 'warming' | 'down';

/** Map a rolling failure rate → a health level. Quiet providers read `ready`. */
export function healthLevel(row: ProviderHealthRow): ProviderHealthLevel {
  if (row.total === 0) return 'ready';
  if (row.failureRate < 0.1) return 'ready';
  if (row.failureRate < 0.5) return 'warming';
  return 'down';
}

/* -------------------------------------------------------------------------- */
/* Defensive narrowing                                                        */
/* -------------------------------------------------------------------------- */

function isRecord(v: unknown): v is Record<string, unknown> {
  return !!v && typeof v === 'object' && !Array.isArray(v);
}

function asString(v: unknown, fallback = ''): string {
  return typeof v === 'string' ? v : fallback;
}

function asNumber(v: unknown, fallback = 0): number {
  return typeof v === 'number' && Number.isFinite(v) ? v : fallback;
}

function normalizeCandidate(raw: unknown, order: number): RoutingCandidate | null {
  if (!isRecord(raw)) return null;
  const provider = asString(raw.provider);
  const id = asString(raw.id);
  if (!provider || !id) return null;
  return {
    provider,
    id,
    inPerMtok: asNumber(raw.inPerMtok),
    outPerMtok: asNumber(raw.outPerMtok),
    rpm: asNumber(raw.rpm),
    keyPresent: raw.keyPresent === true,
    order: asNumber(raw.order, order),
  };
}

function normalizeRoutingRow(raw: unknown): RoutingRow | null {
  if (!isRecord(raw)) return null;
  const role = asString(raw.role);
  if (!role) return null;
  const candidates = Array.isArray(raw.candidates)
    ? raw.candidates
        .map((c, i) => normalizeCandidate(c, i))
        .filter((c): c is RoutingCandidate => c !== null)
    : [];
  const row: RoutingRow = { role, tier: asString(raw.tier), candidates };
  if (typeof raw.error === 'string' && raw.error) row.error = raw.error;
  return row;
}

export function normalizeRoutingMatrix(raw: unknown): RoutingMatrix {
  const r = isRecord(raw) ? raw : {};
  return {
    cascadeEnabled: r.cascadeEnabled === true,
    defaultTier: asString(r.defaultTier),
    roles: Array.isArray(r.roles)
      ? r.roles.map(normalizeRoutingRow).filter((x): x is RoutingRow => x !== null)
      : [],
    providerLayer: isRecord(r.providerLayer) ? r.providerLayer : {},
  };
}

function normalizeHealthRow(raw: unknown): ProviderHealthRow | null {
  if (!isRecord(raw)) return null;
  const provider = asString(raw.provider);
  if (!provider) return null;
  return {
    provider,
    successes: asNumber(raw.successes),
    failures: asNumber(raw.failures),
    total: asNumber(raw.total),
    failureRate: asNumber(raw.failureRate),
  };
}

export function normalizeProviderHealthLive(raw: unknown): ProviderHealthLive {
  const r = isRecord(raw) ? raw : {};
  return {
    windowSize: asNumber(r.windowSize, 50),
    providers: Array.isArray(r.providers)
      ? r.providers.map(normalizeHealthRow).filter((x): x is ProviderHealthRow => x !== null)
      : [],
  };
}

/* Exposed for unit tests — pure narrowing without a fetch. */
export const __test = {
  normalizeRoutingMatrix,
  normalizeProviderHealthLive,
  healthLevel,
};

/* -------------------------------------------------------------------------- */
/* Fetchers                                                                   */
/* -------------------------------------------------------------------------- */

export async function getProviderRouting(): Promise<RoutingMatrix> {
  const payload = await fetchJson<unknown>(
    '/api/providers-routing',
    undefined,
    'Could not load the model-router matrix',
  );
  return normalizeRoutingMatrix(payload);
}

export async function getProviderHealthLive(): Promise<ProviderHealthLive> {
  const payload = await fetchJson<unknown>(
    '/api/providers-health-live',
    undefined,
    'Could not load provider health',
  );
  return normalizeProviderHealthLive(payload);
}
