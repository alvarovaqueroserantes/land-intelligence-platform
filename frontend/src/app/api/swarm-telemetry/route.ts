import { NextResponse } from 'next/server';
import { fetchFastApiJson } from '@/lib/server/fastapi';

export const runtime = 'nodejs';

/**
 * BFF proxy over FastAPI `GET /api/v1/swarm/telemetry`.
 *
 * Passes through an optional `limit` query param (number of recent cycles).
 * On any upstream failure, returns a 500 with an `error` message so the hook
 * can surface it without crashing the page.
 */
export async function GET(req: Request): Promise<NextResponse> {
  const { searchParams } = new URL(req.url);
  const limitRaw = searchParams.get('limit');
  const limit = limitRaw && Number.isFinite(Number(limitRaw)) ? Number(limitRaw) : 50;

  try {
    const upstream = await fetchFastApiJson<unknown>(
      `/api/v1/swarm/telemetry?limit=${encodeURIComponent(String(limit))}`,
    );
    return NextResponse.json(upstream);
  } catch (error) {
    return NextResponse.json(
      { error: error instanceof Error ? error.message : 'Unknown error' },
      { status: 500 },
    );
  }
}
