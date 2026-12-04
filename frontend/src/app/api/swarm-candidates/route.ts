import { NextResponse } from 'next/server';
import { fetchFastApiJson } from '@/lib/server/fastapi';

export const runtime = 'nodejs';

/**
 * BFF proxy over FastAPI `GET /api/v1/swarm/candidates`.
 *
 * Passes through optional `asset_class` + `country` filters (applied
 * server-side) and a `limit`. On any upstream failure, returns a 500 with
 * an `error` message so the hook can surface it without crashing the page.
 */
export async function GET(req: Request): Promise<NextResponse> {
  const { searchParams } = new URL(req.url);
  const assetClass = searchParams.get('asset_class');
  const country = searchParams.get('country');
  const limitRaw = searchParams.get('limit');
  const limit = limitRaw && Number.isFinite(Number(limitRaw)) ? Number(limitRaw) : 5000;

  const upstreamParams = new URLSearchParams();
  if (assetClass) upstreamParams.set('asset_class', assetClass);
  if (country) upstreamParams.set('country', country);
  upstreamParams.set('limit', String(limit));

  try {
    const upstream = await fetchFastApiJson<unknown>(
      `/api/v1/swarm/candidates?${upstreamParams.toString()}`,
    );
    return NextResponse.json(upstream);
  } catch (error) {
    return NextResponse.json(
      { error: error instanceof Error ? error.message : 'Unknown error' },
      { status: 500 },
    );
  }
}
