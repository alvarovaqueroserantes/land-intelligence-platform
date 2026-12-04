import { NextResponse } from 'next/server';
import { fetchFastApiJson } from '@/lib/server/fastapi';

export const runtime = 'nodejs';

/**
 * BFF proxy over FastAPI `GET /api/v1/assistant/conversations/search`.
 *
 * Forwards the `q` search term + `limit`. An empty `q` short-circuits to an
 * empty result set (no upstream call). On upstream failure returns a 500 with
 * an `error` message so the sidebar hook can surface it.
 */
export async function GET(req: Request): Promise<NextResponse> {
  const { searchParams } = new URL(req.url);
  const q = (searchParams.get('q') ?? '').trim();
  const limitRaw = searchParams.get('limit');
  const limit = limitRaw && Number.isFinite(Number(limitRaw)) ? Number(limitRaw) : 50;

  if (!q) {
    return NextResponse.json({ conversations: [], query: '' });
  }

  try {
    const upstream = await fetchFastApiJson<unknown>(
      `/api/v1/assistant/conversations/search?q=${encodeURIComponent(q)}&limit=${encodeURIComponent(
        String(limit),
      )}`,
    );
    return NextResponse.json(upstream);
  } catch (error) {
    return NextResponse.json(
      { error: error instanceof Error ? error.message : 'Unknown error' },
      { status: 500 },
    );
  }
}
