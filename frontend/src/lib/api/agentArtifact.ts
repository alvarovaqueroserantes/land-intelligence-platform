/**
 * Agent Platform — interactive (refreshable) artifacts (Phase 5 generative UI).
 *
 * Mirrors `POST /api/v1/assistant/artifact` proxied by the BFF under
 * `/api/assistant-artifact`: a read-only artifact tool + params → a fresh
 * artifact the cockpit swaps in place. The returned artifact reuses the same
 * union the chat renders (`narrowArtifactEvent`), so the inline controls can
 * regenerate a chart / map / table / subgraph without a renderer change.
 *
 * `ARTIFACT_TOOLS` is the allow-list of refreshable tools + their control
 * surface; a stored/streamed artifact carries a `provenance` hint
 * (`{tool, params}`) so the renderer knows whether to show controls.
 */
import { fetchJson } from './errors';
import { narrowArtifactEvent, type AssistantArtifact } from './assistant';

/* -------------------------------------------------------------------------- */
/* Tool-provenance metadata (carried on an artifact)                          */
/* -------------------------------------------------------------------------- */

/** The tool + params that produced an artifact (for in-place refresh). */
export interface ArtifactProvenance {
  tool: string;
  params: Record<string, unknown>;
}

/** Pull the `{tool, params}` provenance hint off a raw artifact payload, if any. */
export function readArtifactProvenance(raw: unknown): ArtifactProvenance | null {
  if (!raw || typeof raw !== 'object') return null;
  const r = raw as Record<string, unknown>;
  const tool = typeof r.tool === 'string' ? r.tool : null;
  if (!tool || !(tool in ARTIFACT_TOOLS)) return null;
  const params =
    r.params && typeof r.params === 'object' && !Array.isArray(r.params)
      ? (r.params as Record<string, unknown>)
      : {};
  return { tool, params };
}

/* -------------------------------------------------------------------------- */
/* Refreshable tool catalog (the control surface)                            */
/* -------------------------------------------------------------------------- */

/** A control the inline artifact toolbar can render. */
export type ArtifactControl =
  | {
      kind: 'select';
      param: string;
      label: string;
      options: ReadonlyArray<{ value: string; label: string }>;
    }
  | {
      kind: 'country';
      param: string;
      label: string;
    }
  | {
      kind: 'assetClass';
      param: string;
      label: string;
    };

export interface ArtifactToolSpec {
  controls: ArtifactControl[];
}

const DIMENSION_OPTIONS = [
  { value: 'country', label: 'Country' },
  { value: 'assetClass', label: 'Asset class' },
  { value: 'predicate', label: 'Predicate' },
  { value: 'entityType', label: 'Entity type' },
] as const;

const COUNTRY_FILTER: ArtifactControl = { kind: 'country', param: 'country', label: 'Country' };
const ASSET_CLASS_FILTER: ArtifactControl = {
  kind: 'assetClass',
  param: 'assetClass',
  label: 'Asset class',
};

/** Read-only tools the cockpit can re-run inline + the controls they expose. */
export const ARTIFACT_TOOLS: Record<string, ArtifactToolSpec> = {
  chart_kg_distribution: {
    controls: [{ kind: 'select', param: 'dimension', label: 'Dimension', options: DIMENSION_OPTIONS }],
  },
  chart_kg_growth: { controls: [] },
  entities_map: { controls: [COUNTRY_FILTER, ASSET_CLASS_FILTER] },
  compare_entities: { controls: [COUNTRY_FILTER, ASSET_CLASS_FILTER] },
  kg_subgraph: { controls: [COUNTRY_FILTER, ASSET_CLASS_FILTER] },
  kg_query_artifact: { controls: [COUNTRY_FILTER, ASSET_CLASS_FILTER] },
};

/** True when a tool name is a refreshable artifact tool. */
export function isRefreshableTool(tool: string | null | undefined): boolean {
  return !!tool && tool in ARTIFACT_TOOLS;
}

/* -------------------------------------------------------------------------- */
/* Fetcher                                                                    */
/* -------------------------------------------------------------------------- */

export interface ArtifactResult {
  ok: boolean;
  artifact: AssistantArtifact | null;
  summary: string;
  error: string | null;
}

const BASE = '/api/assistant-artifact';

/** Re-run a read-only artifact tool with params → a fresh artifact (or error). */
export async function generateArtifact(
  tool: string,
  params: Record<string, unknown>,
): Promise<ArtifactResult> {
  const payload = await fetchJson<Record<string, unknown>>(
    BASE,
    {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ tool, params }),
    },
    'Could not refresh the artifact',
  );
  const ok = payload?.ok === true;
  const artifact = ok ? narrowArtifactEvent(payload.artifact) : null;
  return {
    ok: ok && artifact !== null,
    artifact,
    summary: typeof payload?.summary === 'string' ? payload.summary : '',
    error: typeof payload?.error === 'string' ? payload.error : null,
  };
}
