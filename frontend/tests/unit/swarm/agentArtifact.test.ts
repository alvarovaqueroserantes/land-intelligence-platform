/**
 * Agent Platform — interactive (refreshable) artifacts (Phase 5): provenance
 * reading, the refreshable-tool catalog, and the generate fetcher.
 */
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import {
  ARTIFACT_TOOLS,
  generateArtifact,
  isRefreshableTool,
  readArtifactProvenance,
} from '@/lib/api/agentArtifact';
import { readArtifactProvenanceHint } from '@/lib/api/assistant';

function jsonResponse(body: unknown, status = 200): Response {
  return new Response(JSON.stringify(body), {
    status,
    headers: { 'Content-Type': 'application/json' },
  });
}

describe('readArtifactProvenance', () => {
  it('reads a {tool, params} hint for a known refreshable tool', () => {
    const p = readArtifactProvenance({ type: 'chart', tool: 'chart_kg_distribution', params: { dimension: 'country' } });
    expect(p).toEqual({ tool: 'chart_kg_distribution', params: { dimension: 'country' } });
  });

  it('returns null for an unknown tool or a missing tool', () => {
    expect(readArtifactProvenance({ tool: 'not_a_tool' })).toBeNull();
    expect(readArtifactProvenance({ type: 'chart' })).toBeNull();
    expect(readArtifactProvenance(null)).toBeNull();
  });

  it('defaults params to {} when absent', () => {
    expect(readArtifactProvenance({ tool: 'chart_kg_growth' })).toEqual({
      tool: 'chart_kg_growth',
      params: {},
    });
  });
});

describe('readArtifactProvenanceHint (assistant SSE)', () => {
  it('extracts a tool hint regardless of whether the tool is in the catalog', () => {
    // The SSE-side hint reader is catalog-agnostic; the renderer gates on the
    // catalog. This keeps a future tool's hint intact end-to-end.
    expect(readArtifactProvenanceHint({ tool: 'entities_map', params: { country: 'MY' } })).toEqual({
      tool: 'entities_map',
      params: { country: 'MY' },
    });
    expect(readArtifactProvenanceHint({ title: 'no tool' })).toBeNull();
  });
});

describe('isRefreshableTool + ARTIFACT_TOOLS', () => {
  it('recognizes the six read-only tools', () => {
    for (const tool of [
      'chart_kg_distribution',
      'chart_kg_growth',
      'entities_map',
      'compare_entities',
      'kg_subgraph',
      'kg_query_artifact',
    ]) {
      expect(isRefreshableTool(tool)).toBe(true);
      expect(ARTIFACT_TOOLS[tool]).toBeDefined();
    }
    expect(isRefreshableTool('launch_discovery_run')).toBe(false);
    expect(isRefreshableTool(null)).toBe(false);
  });

  it('chart_kg_distribution exposes a dimension select; growth has no controls', () => {
    expect(ARTIFACT_TOOLS.chart_kg_distribution.controls[0]).toMatchObject({
      kind: 'select',
      param: 'dimension',
    });
    expect(ARTIFACT_TOOLS.chart_kg_growth.controls).toEqual([]);
    expect(ARTIFACT_TOOLS.entities_map.controls.map((c) => c.param)).toEqual(['country', 'assetClass']);
  });
});

describe('generateArtifact', () => {
  beforeEach(() => vi.restoreAllMocks());
  afterEach(() => vi.restoreAllMocks());

  it('POSTs tool + params and narrows the returned artifact', async () => {
    const spy = vi.spyOn(globalThis, 'fetch').mockResolvedValue(
      jsonResponse({
        ok: true,
        summary: 'KG by asset class',
        artifact: { type: 'chart', chartKind: 'bar', title: 'By asset class', series: [{ label: 'industrial_land', value: 9 }] },
      }),
    );
    const out = await generateArtifact('chart_kg_distribution', { dimension: 'assetClass' });
    const [url, init] = spy.mock.calls[0];
    expect(String(url)).toBe('/api/assistant-artifact');
    expect(JSON.parse((init as RequestInit).body as string)).toEqual({
      tool: 'chart_kg_distribution',
      params: { dimension: 'assetClass' },
    });
    expect(out.ok).toBe(true);
    expect(out.artifact?.type).toBe('chart');
    expect(out.summary).toBe('KG by asset class');
  });

  it('returns ok:false with an error when the tool failed', async () => {
    vi.spyOn(globalThis, 'fetch').mockResolvedValue(jsonResponse({ ok: false, error: 'No entities' }));
    const out = await generateArtifact('entities_map', { country: 'ZZ' });
    expect(out.ok).toBe(false);
    expect(out.error).toBe('No entities');
    expect(out.artifact).toBeNull();
  });
});
