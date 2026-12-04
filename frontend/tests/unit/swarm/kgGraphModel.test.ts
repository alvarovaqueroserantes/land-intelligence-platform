/**
 * Run A — `lib/swarm/kgGraphModel` structure engine.
 *
 * This pure module turns the flat KG node/link arrays into organised structure
 * (groups, deterministic centers, adjacency, group colors). It is the backbone
 * of the territory clustering + neighbour-focus highlighting, so it must be
 * deterministic (the layout must not jump between renders) and robust to the
 * null/sentinel attribute values that ~half the KG carries.
 */
import { describe, expect, it } from 'vitest';
import type { KgLink, KgNode } from '@/lib/api/kg';
import {
  buildAdjacency,
  buildGroups,
  endpointId,
  groupCenters,
  groupColor,
  groupKey,
  growthRunStops,
  HUB_MEMBERSHIP_PREDICATE,
  hubId,
  isHubId,
  isNodeVisibleAt,
  linkKey,
  synthesizeHubs,
  UNGROUPED_COLOR,
  UNGROUPED_KEY,
  type GroupDimension,
} from '@/lib/swarm/kgGraphModel';
import { KG_PREDICATES } from '@/lib/api/kg';
import { entityTypeColor } from '@/lib/swarm/entityTypeColors';

function node(id: string, over: Partial<KgNode> = {}): KgNode {
  return {
    id,
    label: id,
    assetClass: null,
    country: null,
    region: null,
    locality: null,
    entityType: null,
    degree: 0,
    lat: null,
    lon: null,
    relevance: null,
    confidence: null,
    industryLabel: null,
    volumeTpd: null,
    firstSeenRun: null,
    lastSeenRun: null,
    ...over,
  };
}

function link(source: string, target: string, predicate = 'ANCHORED_BY'): KgLink {
  return { source, target, predicate, confidence: 0.8, evidenceRunRefs: [] };
}

describe('groupKey', () => {
  const n = node('a', {
    country: 'MY',
    region: 'Region A',
    assetClass: 'industrial_land',
    entityType: 'parcel',
  });

  it('reads the value for each dimension', () => {
    expect(groupKey(n, 'country')).toBe('MY');
    expect(groupKey(n, 'region')).toBe('Region A');
    expect(groupKey(n, 'assetClass')).toBe('industrial_land');
    expect(groupKey(n, 'entityType')).toBe('parcel');
  });

  it('falls back to the UNGROUPED bucket for null / empty / sentinel values', () => {
    expect(groupKey(node('x'), 'country')).toBe(UNGROUPED_KEY);
    expect(groupKey(node('x', { country: '' }), 'country')).toBe(UNGROUPED_KEY);
    expect(groupKey(node('x', { country: '   ' }), 'country')).toBe(UNGROUPED_KEY);
    expect(groupKey(node('x', { country: '??' }), 'country')).toBe(UNGROUPED_KEY);
  });

  it('trims surrounding whitespace', () => {
    expect(groupKey(node('x', { region: '  Region B ' }), 'region')).toBe('Region B');
  });
});

describe('buildGroups', () => {
  const nodes = [
    node('a', { country: 'MY' }),
    node('b', { country: 'MY' }),
    node('c', { country: 'SG' }),
    node('d', {}), // → UNGROUPED
    node('e', { country: 'TH' }),
    node('f', { country: 'TH' }),
  ];

  it('buckets every node by the active dimension', () => {
    const groups = buildGroups(nodes, 'country');
    expect(groups.get('MY')?.map((n) => n.id)).toEqual(['a', 'b']);
    expect(groups.get('SG')?.map((n) => n.id)).toEqual(['c']);
    expect(groups.get('TH')?.map((n) => n.id)).toEqual(['e', 'f']);
    expect(groups.get(UNGROUPED_KEY)?.map((n) => n.id)).toEqual(['d']);
    // every node accounted for exactly once
    const total = Array.from(groups.values()).reduce((s, g) => s + g.length, 0);
    expect(total).toBe(nodes.length);
  });

  it('orders groups by count desc, ties lexicographically, UNGROUPED last', () => {
    const order = Array.from(buildGroups(nodes, 'country').keys());
    // MY(2) and TH(2) tie → lexicographic; SG(1); UNGROUPED last regardless.
    expect(order).toEqual(['MY', 'TH', 'SG', UNGROUPED_KEY]);
  });

  it('is deterministic across input orderings', () => {
    const a = Array.from(buildGroups(nodes, 'country').keys());
    const b = Array.from(buildGroups([...nodes].reverse(), 'country').keys());
    expect(a).toEqual(b);
  });
});

describe('groupCenters', () => {
  it('returns one center per group id, all inside the canvas bounds', () => {
    const ids = ['MY', 'SG', 'TH', UNGROUPED_KEY];
    const centers = groupCenters(ids, 800, 600);
    expect(Object.keys(centers).sort()).toEqual([...ids].sort());
    for (const id of ids) {
      expect(centers[id].x).toBeGreaterThanOrEqual(0);
      expect(centers[id].x).toBeLessThanOrEqual(800);
      expect(centers[id].y).toBeGreaterThanOrEqual(0);
      expect(centers[id].y).toBeLessThanOrEqual(600);
    }
  });

  it('centers a single group on the canvas center', () => {
    const centers = groupCenters(['only'], 800, 600);
    expect(centers.only).toEqual({ x: 400, y: 300 });
  });

  it('is stable for the same ids + size (no jitter between renders)', () => {
    const a = groupCenters(['MY', 'SG', 'TH'], 800, 600);
    const b = groupCenters(['MY', 'SG', 'TH'], 800, 600);
    expect(a).toEqual(b);
  });

  it('returns an empty map for no groups', () => {
    expect(groupCenters([], 800, 600)).toEqual({});
  });
});

describe('buildAdjacency', () => {
  const links = [
    link('a', 'b'),
    link('a', 'c', 'OWNS'),
    link('b', 'c'),
  ];

  it('builds undirected neighbour sets', () => {
    const { neighbors } = buildAdjacency(links);
    expect(Array.from(neighbors.get('a') ?? []).sort()).toEqual(['b', 'c']);
    expect(Array.from(neighbors.get('b') ?? []).sort()).toEqual(['a', 'c']);
    expect(Array.from(neighbors.get('c') ?? []).sort()).toEqual(['a', 'b']);
  });

  it('indexes incident links per node by source|target|predicate key', () => {
    const { linksByNode } = buildAdjacency(links);
    expect(linksByNode.get('a')?.has(linkKey('a', 'b', 'ANCHORED_BY'))).toBe(true);
    expect(linksByNode.get('a')?.has(linkKey('a', 'c', 'OWNS'))).toBe(true);
    expect(linksByNode.get('a')?.size).toBe(2);
    expect(linksByNode.get('c')?.size).toBe(2);
  });

  it('resolves endpoints whether they are ids or resolved node objects', () => {
    const resolved: KgLink = {
      source: { id: 'a' } as unknown as string,
      target: { id: 'b' } as unknown as string,
      predicate: 'ANCHORED_BY',
      confidence: 0.5,
      evidenceRunRefs: [],
    };
    const { neighbors } = buildAdjacency([resolved]);
    expect(neighbors.get('a')?.has('b')).toBe(true);
  });

  it('skips links with unresolvable endpoints', () => {
    const bad: KgLink = {
      source: { foo: 1 } as unknown as string,
      target: 'b',
      predicate: 'ANCHORED_BY',
      confidence: 0.5,
      evidenceRunRefs: [],
    };
    const { neighbors } = buildAdjacency([bad]);
    expect(neighbors.size).toBe(0);
  });
});

describe('endpointId', () => {
  it('reads ids and resolved nodes, returns null otherwise', () => {
    expect(endpointId('x')).toBe('x');
    expect(endpointId({ id: 'y' })).toBe('y');
    expect(endpointId({ noId: true })).toBeNull();
    expect(endpointId(42)).toBeNull();
    expect(endpointId(null)).toBeNull();
  });
});

describe('groupColor', () => {
  it('reuses the asset-class palette for the assetClass dimension', () => {
    expect(groupColor('assetClass', 'industrial_land')).toBe(entityTypeColor('industrial_land'));
    expect(groupColor('assetClass', 'residential_land')).toBe(entityTypeColor('residential_land'));
  });

  it('uses the neutral color for the UNGROUPED bucket on every dimension', () => {
    const dims: GroupDimension[] = ['country', 'region', 'assetClass', 'entityType'];
    for (const d of dims) expect(groupColor(d, UNGROUPED_KEY)).toBe(UNGROUPED_COLOR);
  });

  it('is deterministic for territory dimensions (same key → same color)', () => {
    expect(groupColor('country', 'MY')).toBe(groupColor('country', 'MY'));
    expect(groupColor('region', 'Region A')).toBe(groupColor('region', 'Region A'));
    // a known-good hex from the territory palette
    expect(groupColor('country', 'MY')).toMatch(/^#[0-9A-Fa-f]{6}$/);
  });
});

describe('synthesizeHubs (Run B — Connect groups overlay)', () => {
  const nodes = [
    node('a', { country: 'MY' }),
    node('b', { country: 'MY' }),
    node('c', { country: 'SG' }),
    node('d', {}), // → UNGROUPED
  ];
  const groups = buildGroups(nodes, 'country');

  it('synthesises one hub per non-ungrouped group + a membership link to every member', () => {
    const { hubs, links } = synthesizeHubs(groups, 'country');
    // MY + SG → two hubs; UNGROUPED is skipped (orphans not anchored).
    expect(hubs.map((h) => h.groupId).sort()).toEqual(['MY', 'SG']);
    const my = hubs.find((h) => h.groupId === 'MY');
    expect(my?.id).toBe(hubId('country', 'MY'));
    expect(my?.label).toBe('MY · 2');
    expect(my?.color).toBe(groupColor('country', 'MY'));
    expect(my?.memberIds.sort()).toEqual(['a', 'b']);
    // one membership link per real member (a, b, c) — none for the orphan d.
    expect(links).toHaveLength(3);
    expect(links.every((l) => l.predicate === HUB_MEMBERSHIP_PREDICATE)).toBe(true);
    expect(links.map((l) => l.target).sort()).toEqual(['a', 'b', 'c']);
    expect(links.find((l) => l.target === 'a')?.source).toBe(hubId('country', 'MY'));
  });

  it('skips the UNGROUPED bucket entirely (no fake orphan hub)', () => {
    const { hubs, links } = synthesizeHubs(groups, 'country');
    expect(hubs.some((h) => h.groupId === UNGROUPED_KEY)).toBe(false);
    expect(links.some((l) => l.target === 'd')).toBe(false);
  });

  it('uses a sentinel predicate that is NOT one of the four real predicates', () => {
    const { links } = synthesizeHubs(groups, 'country');
    expect(links[0].predicate).toBe('MEMBER_OF');
    expect(KG_PREDICATES as readonly string[]).not.toContain(HUB_MEMBERSHIP_PREDICATE);
  });

  it('produces hub ids recognised by isHubId; real ids are not', () => {
    const { hubs } = synthesizeHubs(groups, 'country');
    expect(hubs.every((h) => isHubId(h.id))).toBe(true);
    expect(isHubId('a')).toBe(false);
  });

  it('returns empty when every node is ungrouped', () => {
    const orphans = buildGroups([node('x'), node('y')], 'country');
    expect(synthesizeHubs(orphans, 'country')).toEqual({ hubs: [], links: [] });
  });
});

describe('isNodeVisibleAt (growth replay predicate)', () => {
  it('shows everything when the playhead is null (no time filter)', () => {
    expect(isNodeVisibleAt('r5', null)).toBe(true);
    expect(isNodeVisibleAt(null, null)).toBe(true);
  });

  it('shows a node iff its firstSeenRun is at/before the playhead', () => {
    expect(isNodeVisibleAt('r1', 'r3')).toBe(true); // born before
    expect(isNodeVisibleAt('r3', 'r3')).toBe(true); // born exactly at
    expect(isNodeVisibleAt('r5', 'r3')).toBe(false); // not yet born
  });

  it('always shows nodes without provenance (synthetic hubs)', () => {
    expect(isNodeVisibleAt(null, 'r3')).toBe(true);
  });
});

describe('growthRunStops', () => {
  it('returns ordered unique first-seen runs, dropping null/empty', () => {
    const stops = growthRunStops([
      node('a', { firstSeenRun: 'r3' }),
      node('b', { firstSeenRun: 'r1' }),
      node('c', { firstSeenRun: 'r1' }), // dup
      node('d', { firstSeenRun: null }), // dropped
      node('e', { firstSeenRun: '' }), // dropped
      node('f', { firstSeenRun: 'r2' }),
    ]);
    expect(stops).toEqual(['r1', 'r2', 'r3']);
  });

  it('returns an empty array for no provenance', () => {
    expect(growthRunStops([node('a'), node('b')])).toEqual([]);
  });
});
