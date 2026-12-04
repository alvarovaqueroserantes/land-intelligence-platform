/**
 * Backbone feature-flag matrix — `GET /api/system-flags`.
 *
 * A read-only view over the backend's canonical backbone-flag registry
 * (`src/runtime/backbone_flags.py`): grouped descriptors + effective state.
 * The cockpit renders which backbone capabilities are active and which stay
 * operator-gated (and whether they need provider keys).
 */
import { fetchJson } from './errors';

/* -------------------------------------------------------------------------- */
/* Types                                                                      */
/* -------------------------------------------------------------------------- */

export type FlagGroup =
  | 'governance'
  | 'safe-mutation'
  | 'provider-layer'
  | 'native-tools'
  | 'observability';

export interface SystemFlag {
  key: string;
  label: string;
  description: string;
  group: string;
  /** The canonical default when the env var is unset. */
  default: boolean;
  /** The current effective value. */
  value: boolean;
  /** Whether flipping this on needs provider keys (real LLM path). */
  needsKeys: boolean;
  /** `env` (set out-of-band) vs `runtime` (cockpit-toggleable). */
  scope: string;
  toggleable: boolean;
}

export interface SystemFlags {
  groups: string[];
  flags: SystemFlag[];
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

function normalizeFlag(raw: unknown): SystemFlag | null {
  if (!isRecord(raw)) return null;
  const key = asString(raw.key);
  if (!key) return null;
  return {
    key,
    label: asString(raw.label) || key,
    description: asString(raw.description),
    group: asString(raw.group) || 'observability',
    default: raw.default === true,
    value: raw.value === true,
    needsKeys: raw.needsKeys === true,
    scope: asString(raw.scope) || 'env',
    toggleable: raw.toggleable === true,
  };
}

export function normalizeSystemFlags(raw: unknown): SystemFlags {
  const r = isRecord(raw) ? raw : {};
  const flags = Array.isArray(r.flags)
    ? r.flags.map(normalizeFlag).filter((f): f is SystemFlag => f !== null)
    : [];
  const groups = Array.isArray(r.groups)
    ? r.groups.filter((g): g is string => typeof g === 'string' && g.length > 0)
    : Array.from(new Set(flags.map((f) => f.group)));
  return { groups, flags };
}

/* Exposed for unit tests — pure narrowing without a fetch. */
export const __test = { normalizeSystemFlags };

/* -------------------------------------------------------------------------- */
/* Fetcher                                                                    */
/* -------------------------------------------------------------------------- */

export async function getSystemFlags(): Promise<SystemFlags> {
  const payload = await fetchJson<unknown>(
    '/api/system-flags',
    undefined,
    'Could not load the feature-flag matrix',
  );
  return normalizeSystemFlags(payload);
}
