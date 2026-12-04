import { NextResponse } from 'next/server';
import { fetchFastApiJson } from '@/lib/server/fastapi';

export const runtime = 'nodejs';

type RouteProps = { params: Promise<{ run_ref: string }> };

/**
 * BFF proxy over FastAPI `GET /api/v1/swarm/land-runs/{run_ref}/candidates`.
 *
 * Returns the run's enriched candidates (with the new per-parcel fields).
 * Passes through optional `limit`, `fastTrackOnly`, and `minArbitrageTier`
 * filters. On any upstream failure, returns an empty-but-valid shape so the
 * candidate surfaces render nothing rather than crashing (graceful offline).
 */
export async function GET(req: Request, props: RouteProps): Promise<NextResponse> {
  const { run_ref: runRef } = await props.params;
  const { searchParams } = new URL(req.url);
  const limit = searchParams.get('limit');
  const fastTrackOnly = searchParams.get('fastTrackOnly');
  const minArbitrageTier = searchParams.get('minArbitrageTier');

  const upstreamParams = new URLSearchParams();
  if (limit) upstreamParams.set('limit', limit);
  if (fastTrackOnly) upstreamParams.set('fastTrackOnly', fastTrackOnly);
  if (minArbitrageTier) upstreamParams.set('minArbitrageTier', minArbitrageTier);
  const qs = upstreamParams.toString();

  try {
    const upstream = await fetchFastApiJson<unknown>(
      `/api/v1/swarm/land-runs/${encodeURIComponent(runRef)}/candidates${qs ? `?${qs}` : ''}`,
    );
    return NextResponse.json(upstream);
  } catch {
    return NextResponse.json({ candidates: [], total: 0 });
  }
}
