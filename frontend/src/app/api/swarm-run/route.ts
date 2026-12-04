import { NextResponse } from 'next/server';
import { fetchFastApiResponse } from '@/lib/server/fastapi';

export const runtime = 'nodejs';

/**
 * BFF proxy over FastAPI `POST /api/v1/swarm/run`.
 *
 * Starts a country-scoped, model-chosen autonomous swarm run. Forwards the
 * upstream status code verbatim (409 when a run is already active, 400 on bad
 * input) so the cockpit can surface conflicts precisely.
 */
export async function POST(req: Request): Promise<NextResponse> {
  try {
    const body = await req.text();
    const response = await fetchFastApiResponse('/api/v1/swarm/run', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body,
    });
    const payload = await response.json().catch(() => ({ error: 'Invalid backend response' }));
    return NextResponse.json(payload, { status: response.status });
  } catch (error) {
    return NextResponse.json(
      { started: false, error: error instanceof Error ? error.message : 'Unknown error' },
      { status: 500 },
    );
  }
}
