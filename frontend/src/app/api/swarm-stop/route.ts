import { NextResponse } from 'next/server';
import { fetchFastApiResponse } from '@/lib/server/fastapi';

export const runtime = 'nodejs';

/** BFF proxy over FastAPI `POST /api/v1/swarm/stop` — halts the active run. */
export async function POST(): Promise<NextResponse> {
  try {
    const response = await fetchFastApiResponse('/api/v1/swarm/stop', { method: 'POST' });
    const payload = await response.json().catch(() => ({ error: 'Invalid backend response' }));
    return NextResponse.json(payload, { status: response.status });
  } catch (error) {
    return NextResponse.json(
      { stopped: false, error: error instanceof Error ? error.message : 'Unknown error' },
      { status: 500 },
    );
  }
}
