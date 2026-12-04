import { NextResponse } from 'next/server';
import { fetchFastApiJson } from '@/lib/server/fastapi';

export const runtime = 'nodejs';

/**
 * BFF proxy over FastAPI `GET /api/v1/swarm/land-runs/latest`.
 *
 * Returns the latest land-run index entry, optionally scoped by `country` +
 * `asset_class`. On any upstream failure (or no run yet), returns `{}` so the
 * KPI tiles degrade to zeros / "—" (graceful offline).
 */
export async function GET(req: Request): Promise<NextResponse> {
  const { searchParams } = new URL(req.url);
  const country = searchParams.get('country');
  const assetClass = searchParams.get('asset_class');

  const upstreamParams = new URLSearchParams();
  if (country) upstreamParams.set('country', country);
  if (assetClass) upstreamParams.set('asset_class', assetClass);
  const qs = upstreamParams.toString();

  try {
    const upstream = await fetchFastApiJson<unknown>(
      `/api/v1/swarm/land-runs/latest${qs ? `?${qs}` : ''}`,
    );
    return NextResponse.json(upstream);
  } catch {
    return NextResponse.json({});
  }
}
