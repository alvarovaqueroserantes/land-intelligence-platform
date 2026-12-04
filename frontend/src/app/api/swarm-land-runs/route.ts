import { NextResponse } from 'next/server';
import { fetchFastApiJson } from '@/lib/server/fastapi';

export const runtime = 'nodejs';

/**
 * BFF proxy over FastAPI `GET /api/v1/swarm/land-runs`.
 *
 * Lists recent LandIntel land runs. Passes through optional `country` +
 * `asset_class` filters and a `limit`. On any upstream failure, returns an
 * empty-but-valid shape so the History/KPI surfaces render nothing rather
 * than crashing (graceful offline).
 */
export async function GET(req: Request): Promise<NextResponse> {
  const { searchParams } = new URL(req.url);
  const country = searchParams.get('country');
  const assetClass = searchParams.get('asset_class');
  const limitRaw = searchParams.get('limit');
  const limit = limitRaw && Number.isFinite(Number(limitRaw)) ? Number(limitRaw) : 20;

  const upstreamParams = new URLSearchParams();
  upstreamParams.set('limit', String(limit));
  if (country) upstreamParams.set('country', country);
  if (assetClass) upstreamParams.set('asset_class', assetClass);

  try {
    const upstream = await fetchFastApiJson<unknown>(
      `/api/v1/swarm/land-runs?${upstreamParams.toString()}`,
    );
    return NextResponse.json(upstream);
  } catch {
    return NextResponse.json({ runs: [], total: 0, summary: {} });
  }
}
