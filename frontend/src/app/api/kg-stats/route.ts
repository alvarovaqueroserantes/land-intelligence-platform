import { NextResponse } from 'next/server';
import { fetchFastApiJson } from '@/lib/server/fastapi';

export const runtime = 'nodejs';

/**
 * BFF proxy over FastAPI `GET /api/v1/kg/stats` (no params).
 *
 * Returns the headline KG counts + cumulative growth series that back the
 * Graph-tab control rail and growth sparkline. On any upstream failure returns
 * a 500 with an `error` message so the hook can surface it gracefully.
 */
export async function GET(): Promise<NextResponse> {
  try {
    const upstream = await fetchFastApiJson<unknown>('/api/v1/kg/stats');
    return NextResponse.json(upstream);
  } catch (error) {
    return NextResponse.json(
      { error: error instanceof Error ? error.message : 'Unknown error' },
      { status: 500 },
    );
  }
}
