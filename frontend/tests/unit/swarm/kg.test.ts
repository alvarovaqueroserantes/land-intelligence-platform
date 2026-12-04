/**
 * PR2 — `lib/api/kg.ts` normalizers + query-string builder.
 *
 * The Graph tab trusts the backend contract but must not crash on partial /
 * malformed payloads, and the filter→query-string mapping is the load-bearing
 * link between the control rail and the server-side filtering.
 */
import { describe, expect, it } from 'vitest';
import {
  kgGraphQueryString,
  normalizeKgGraph,
  normalizeKgStats,
  KG_PREDICATES,
} from '@/lib/api/kg';

describe('kgGraphQueryString', () => {
  it('omits empty/default knobs entirely', () => {
    expect(kgGraphQueryString({})).toBe('');
    expect(kgGraphQueryString({ assetClass: '', country: '', predicates: [], minConfidence: 0 })).toBe('');
  });

  it('maps each filter to its backend param name', () => {
    const qs = kgGraphQueryString({
      country: 'MY',
      assetClass: 'industrial_land',
      predicates: ['OWNS', 'NEAR'],
      minConfidence: 0.6,
      sinceRun: '20260601T120000Z',
      limit: 5000,
    });
    const params = new URLSearchParams(qs);
    expect(params.get('country')).toBe('MY');
    expect(params.get('asset_class')).toBe('industrial_land');
    expect(params.get('predicates')).toBe('OWNS,NEAR');
    expect(params.get('min_confidence')).toBe('0.6');
    expect(params.get('since_run')).toBe('20260601T120000Z');
    expect(params.get('limit')).toBe('5000');
  });

  it('joins predicates with a comma and drops a zero min_confidence', () => {
    const qs = kgGraphQueryString({ predicates: [...KG_PREDICATES], minConfidence: 0, limit: 1500 });
    const params = new URLSearchParams(qs);
    expect(params.get('predicates')).toBe(KG_PREDICATES.join(','));
    expect(params.has('min_confidence')).toBe(false);
    expect(params.get('limit')).toBe('1500');
  });

  it('maps ego/expand focus + depth to the backend params', () => {
    const params = new URLSearchParams(kgGraphQueryString({ focus: 'ent:42', depth: 2 }));
    expect(params.get('focus')).toBe('ent:42');
    expect(params.get('depth')).toBe('2');
  });

  it('omits depth unless a focus is set (depth alone is meaningless)', () => {
    const params = new URLSearchParams(kgGraphQueryString({ depth: 3 }));
    expect(params.has('focus')).toBe(false);
    expect(params.has('depth')).toBe(false);
  });
});

describe('normalizeKgGraph', () => {
  it('returns an empty graph for null/garbage', () => {
    const g = normalizeKgGraph(null);
    expect(g.nodes).toEqual([]);
    expect(g.links).toEqual([]);
    expect(g.total).toEqual({ nodes: 0, edges: 0, matchedNodes: 0 });
    expect(g.truncated).toBe(false);
  });

  it('drops nodes without a string id and coerces numerics', () => {
    const g = normalizeKgGraph({
      nodes: [
        { id: 'a', label: 'Alpha', degree: 3, confidence: 0.5, lat: 1.2, lon: 3.4 },
        { id: '', label: 'no id' },
        { label: 'missing id' },
        { id: 'b', degree: 'oops' as unknown as number, lat: null },
      ],
      links: [],
      truncated: true,
    } as never);
    expect(g.nodes.map((n) => n.id)).toEqual(['a', 'b']);
    expect(g.nodes[0].degree).toBe(3);
    expect(g.nodes[0].lat).toBe(1.2);
    expect(g.nodes[1].degree).toBe(0); // non-finite coerced to 0
    expect(g.nodes[1].label).toBeNull();
    expect(g.truncated).toBe(true);
  });

  it('keeps only links whose endpoints survived node normalization', () => {
    const g = normalizeKgGraph({
      nodes: [
        { id: 'a', degree: 1 },
        { id: 'b', degree: 1 },
      ],
      links: [
        { source: 'a', target: 'b', predicate: 'downstream_of', confidence: 0.9 },
        { source: 'a', target: 'ghost', predicate: 'DOWNSTREAM_OF', confidence: 0.9 },
        { source: 'a', predicate: 'DOWNSTREAM_OF' }, // missing target
      ],
    } as never);
    expect(g.links).toHaveLength(1);
    expect(g.links[0].predicate).toBe('DOWNSTREAM_OF'); // upper-cased
    expect(g.links[0].confidence).toBe(0.9);
    expect(g.links[0].evidenceRunRefs).toEqual([]);
  });

  it('falls back to computed totals when the server omits them', () => {
    const g = normalizeKgGraph({
      nodes: [{ id: 'a', degree: 0 }],
      links: [],
    } as never);
    expect(g.total.nodes).toBe(1);
    expect(g.total.matchedNodes).toBe(1);
  });
});

describe('normalizeKgStats', () => {
  it('returns empty stats for null/garbage', () => {
    const s = normalizeKgStats(undefined);
    expect(s.entityCount).toBe(0);
    expect(s.byAssetClass).toEqual({});
    expect(s.growth).toEqual([]);
  });

  it('coerces counts and filters malformed growth points', () => {
    const s = normalizeKgStats({
      entityCount: 12,
      edgeCount: 7,
      byAssetClass: { industrial_land: 5, residential_land: 'x' as unknown as number },
      byCountry: { MY: 8 },
      byPredicate: { NEAR: 3 },
      byEntityType: { parcel: 9 },
      growth: [
        { runRef: 'r1', cumulativeNodes: 4 },
        { runRef: '', cumulativeNodes: 9 }, // dropped — no run ref
        { cumulativeNodes: 12 } as never, // dropped — no run ref
      ],
    } as never);
    expect(s.entityCount).toBe(12);
    expect(s.byAssetClass).toEqual({ industrial_land: 5 }); // non-numeric dropped
    expect(s.growth).toEqual([{ runRef: 'r1', cumulativeNodes: 4 }]);
  });
});
