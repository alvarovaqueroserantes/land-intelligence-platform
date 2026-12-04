import { NextResponse } from 'next/server';
import { fetchFastApiJson } from '@/lib/server/fastapi';

export const runtime = 'nodejs';

/**
 * BFF proxy over FastAPI `GET /api/v1/swarm/voids`.
 *
 * Returns the latest LandIntel run's topological void polygons (probable
 * vacant land) as a GeoJSON FeatureCollection. On any upstream failure, returns
 * an empty-but-valid collection so the Map's Voids overlay renders nothing
 * rather than crashing (graceful offline).
 */
export async function GET(): Promise<NextResponse> {
  try {
    const upstream = await fetchFastApiJson<unknown>('/api/v1/swarm/voids');
    return NextResponse.json(upstream);
  } catch {
    return NextResponse.json({
      type: 'FeatureCollection',
      features: [],
      summary: { total: 0, runRef: null, countryIso2: null, regionLabel: null, assetClass: null },
    });
  }
}
