import { NextResponse } from 'next/server';
import { fetchFastApiJson } from '@/lib/server/fastapi';

export const runtime = 'nodejs';

/**
 * BFF proxy over FastAPI `GET /api/v1/swarm/wiki`.
 *
 * Returns the full index of synthesised LLM-Wiki entries compiled by the
 * overnight Drift/Consolidation daemon.  An empty `entries` array is returned
 * safely when no consolidation has ever run.
 */
export async function GET(): Promise<NextResponse> {
  try {
    const upstream = await fetchFastApiJson<unknown>('/api/v1/swarm/wiki');
    return NextResponse.json(upstream);
  } catch (error) {
    return NextResponse.json(
      { error: error instanceof Error ? error.message : 'Unknown error' },
      { status: 500 },
    );
  }
}
