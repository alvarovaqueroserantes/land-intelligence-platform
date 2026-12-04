/**
 * `SwarmVoids` normalizer tests — LandIntel "Voids" overlay.
 *
 * Verifies the defensive narrowing of the void-polygon GeoJSON: keeps valid
 * Polygon + Point features, drops malformed ones, and yields an empty-but-valid
 * collection so the Map overlay never throws on a partial/empty backend.
 */
import { describe, expect, it } from 'vitest';
import { __normalizeSwarmVoidsForTest as normalize } from '@/lib/api/swarm';

describe('normalizeSwarmVoids', () => {
  it('keeps valid Polygon + Point features and forwards the summary', () => {
    const out = normalize({
      type: 'FeatureCollection',
      features: [
        {
          type: 'Feature',
          geometry: { type: 'Polygon', coordinates: [[[103.7, 1.5], [20.89279, 1.5], [20.89279, 1.6], [103.7, 1.5]]] },
          properties: {
            voidPolygonId: 'v1',
            rank: 1,
            centroidLat: 1.55,
            centroidLon: 19.9901,
            radiusM: 800,
            persistenceSnr: 2.3,
            method: 'persistent_homology',
            h3Cells: ['89'],
            catalystAnchorIds: ['a1'],
          },
        },
        {
          type: 'Feature',
          geometry: { type: 'Point', coordinates: [20.57104, 1.7] },
          properties: {
            voidPolygonId: 'v2',
            rank: 2,
            centroidLat: 1.7,
            centroidLon: 20.57104,
            radiusM: null,
            persistenceSnr: 0,
            method: 'density_fallback',
            h3Cells: [],
            catalystAnchorIds: [],
          },
        },
      ],
      summary: { total: 2, runRef: 'R1', countryIso2: 'MY', regionLabel: 'Region A', assetClass: 'industrial_land' },
    });
    expect(out.features).toHaveLength(2);
    expect(out.summary).toEqual({
      total: 2,
      runRef: 'R1',
      countryIso2: 'MY',
      regionLabel: 'Region A',
      assetClass: 'industrial_land',
    });
  });

  it('drops malformed features (no geometry / unsupported type)', () => {
    // Deliberately malformed inputs — cast through `unknown` so the narrowing is
    // exercised at runtime (this is exactly the partial-backend shape it guards).
    const out = normalize({
      type: 'FeatureCollection',
      features: [
        { type: 'Feature', geometry: null, properties: {} },
        { type: 'Feature', geometry: { type: 'LineString', coordinates: [] }, properties: {} },
        null,
      ] as unknown as never,
    });
    expect(out.features).toHaveLength(0);
    expect(out.type).toBe('FeatureCollection');
  });

  it('yields an empty-but-valid collection for an empty/absent payload', () => {
    const out = normalize({});
    expect(out.type).toBe('FeatureCollection');
    expect(out.features).toEqual([]);
    expect(out.summary.total).toBe(0);
    expect(out.summary.runRef).toBeNull();
  });
});
