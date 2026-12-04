import { NextResponse } from 'next/server';
import { fetchFastApiJson } from '@/lib/server/fastapi';

export const runtime = 'nodejs';

/** BFF proxy over FastAPI `GET /api/v1/swarm/run-status` — daemon/worker
 *  liveness + latest cycle posture. Safe when nothing has ever run. */
export async function GET(): Promise<NextResponse> {
  try {
    const upstream = await fetchFastApiJson<unknown>('/api/v1/swarm/run-status');
    return NextResponse.json(upstream);
  } catch (error) {
    return NextResponse.json(
      { error: error instanceof Error ? error.message : 'Unknown error' },
      { status: 500 },
    );
  }
}
