import { NextResponse } from 'next/server';
import { fetchFastApiJson } from '@/lib/server/fastapi';

export const runtime = 'nodejs';

type RouteProps = { params: Promise<{ run_ref: string }> };

/**
 * BFF proxy over FastAPI `GET /api/v1/swarm/land-runs/{run_ref}/portfolio`.
 *
 * Returns the GA-optimized portfolio + arbitrage matrix + clusters + macro
 * regime for one land run. On any upstream failure, returns the empty shape so
 * portfolio surfaces render nothing rather than crashing (graceful offline).
 */
export async function GET(_req: Request, props: RouteProps): Promise<NextResponse> {
  const { run_ref: runRef } = await props.params;
  try {
    const upstream = await fetchFastApiJson<unknown>(
      `/api/v1/swarm/land-runs/${encodeURIComponent(runRef)}/portfolio`,
    );
    return NextResponse.json(upstream);
  } catch {
    return NextResponse.json({
      optimalPortfolio: [],
      portfolioSummary: {},
      clusters: [],
      arbitrageMatrix: [],
      macroRegime: {},
      demandProfile: {},
      counts: {},
    });
  }
}
