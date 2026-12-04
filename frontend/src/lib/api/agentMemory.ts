/**
 * Agent Platform — long-term memory (Phase 4).
 *
 * Mirrors the merged FastAPI contract proxied by the BFF under
 * `/api/assistant-memory[...]`:
 *   • `GET    /api/v1/assistant/memory`        → core profile + long-term notes
 *   • `POST   /api/v1/assistant/memory`        → add a memory (pin to core?)
 *   • `DELETE /api/v1/assistant/memory/{id}`   → forget a memory
 *
 * Defensive narrowing throughout (like `lib/api/conversations.ts`). Memory is
 * OFF by default server-side (`REOS_AGENT_MEMORY=0`); the `enabled` flag drives
 * the surface's disabled state.
 */
import { fetchJson } from './errors';

/* -------------------------------------------------------------------------- */
/* Types                                                                      */
/* -------------------------------------------------------------------------- */

/** One stored memory — a fact the agent keeps about the user / project. */
export interface MemoryItem {
  id: string;
  text: string;
  /** Free-form category the backend assigns (e.g. "preference", "fact"). */
  kind: string;
  /** Where it came from (e.g. "user", "auto"). */
  source: string;
  createdAt: string;
}

/** The `GET /memory` snapshot — two groups. */
export interface MemorySnapshot {
  enabled: boolean;
  namespace: string;
  /** Always-in-context profile facts. */
  core: MemoryItem[];
  /** Retrieved-on-demand long-term notes. */
  longTerm: MemoryItem[];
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

function normalizeItem(raw: unknown): MemoryItem | null {
  if (!isRecord(raw)) return null;
  const id = asString(raw.id);
  const text = asString(raw.text);
  if (!id || !text) return null;
  return {
    id,
    text,
    kind: asString(raw.kind),
    source: asString(raw.source),
    createdAt: asString(raw.created_at) || asString(raw.createdAt),
  };
}

function normalizeList(v: unknown): MemoryItem[] {
  if (!Array.isArray(v)) return [];
  return v.map(normalizeItem).filter((m): m is MemoryItem => m !== null);
}

export function normalizeMemorySnapshot(raw: unknown): MemorySnapshot {
  const r = isRecord(raw) ? raw : {};
  return {
    enabled: r.enabled === true,
    namespace: asString(r.namespace),
    core: normalizeList(r.core),
    longTerm: normalizeList(r.longTerm),
  };
}

export function normalizeMemoryItem(raw: unknown): MemoryItem | null {
  if (!isRecord(raw)) return null;
  return normalizeItem(raw.memory ?? raw);
}

/* Exposed for unit tests — the pure narrowing without a fetch. */
export const __test = { normalizeMemorySnapshot, normalizeMemoryItem };

/* -------------------------------------------------------------------------- */
/* Fetchers                                                                   */
/* -------------------------------------------------------------------------- */

const BASE = '/api/assistant-memory';

/** Load the agent's memory (core profile + long-term notes). */
export async function getMemory(): Promise<MemorySnapshot> {
  const payload = await fetchJson<unknown>(BASE, undefined, 'Could not load memory');
  return normalizeMemorySnapshot(payload);
}

/** Add a memory; `core` pins it to the always-in-context profile. */
export async function addMemory(text: string, core: boolean): Promise<MemoryItem | null> {
  const payload = await fetchJson<{ memory?: unknown }>(
    BASE,
    {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ text, core }),
    },
    'Could not add the memory',
  );
  return normalizeMemoryItem(payload);
}

/** Forget a memory by id. */
export async function deleteMemory(id: string): Promise<boolean> {
  const payload = await fetchJson<{ deleted?: unknown }>(
    `${BASE}/${encodeURIComponent(id)}`,
    { method: 'DELETE' },
    'Could not forget the memory',
  );
  return payload?.deleted === true;
}
