import { type NextRequest, NextResponse } from 'next/server';
import { fetchFastApiJson } from '@/lib/server/fastapi';

export const runtime = 'nodejs';

/**
 * BFF proxy over FastAPI `POST /api/v1/swarm/wiki/consolidate`.
 *
 * Triggers the overnight Drift/Consolidation daemon manually.
 * Accepts an optional `?force=true` query-parameter to synthesise even when
 * no new logs exist.  Only accessible to operators (enforced by FastAPI RBAC).
 */
export async function POST(req: NextRequest): Promise<NextResponse> {
  const { searchParams } = new URL(req.url);
  const force = searchParams.get('force') === 'true';
  try {
    const upstream = await fetchFastApiJson<unknown>(
      `/api/v1/swarm/wiki/consolidate?force=${force}`,
      { method: 'POST' },
    );
    return NextResponse.json(upstream);
  } catch (error) {
    return NextResponse.json(
      { error: error instanceof Error ? error.message : 'Unknown error' },
      { status: 500 },
    );
  }
}
