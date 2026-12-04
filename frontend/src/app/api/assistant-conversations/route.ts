import { NextResponse } from 'next/server';
import { fetchFastApiJson } from '@/lib/server/fastapi';

export const runtime = 'nodejs';

/**
 * BFF proxy over FastAPI `GET /api/v1/assistant/conversations` (list) and
 * `GET /api/v1/assistant/conversations/search` (when `?q=` is present).
 *
 * Forwards `limit` (clamped to a finite number) and, for search, the `q` term.
 * On any upstream failure returns a 500 with an `error` message so the sidebar
 * hook can surface it without crashing the Assistant tab.
 */
export async function GET(req: Request): Promise<NextResponse> {
  const { searchParams } = new URL(req.url);
  const limitRaw = searchParams.get('limit');
  const limit = limitRaw && Number.isFinite(Number(limitRaw)) ? Number(limitRaw) : 50;
  const q = searchParams.get('q');

  const path = q
    ? `/api/v1/assistant/conversations/search?q=${encodeURIComponent(q)}&limit=${encodeURIComponent(
        String(limit),
      )}`
    : `/api/v1/assistant/conversations?limit=${encodeURIComponent(String(limit))}`;

  try {
    const upstream = await fetchFastApiJson<unknown>(path);
    return NextResponse.json(upstream);
  } catch (error) {
    return NextResponse.json(
      { error: error instanceof Error ? error.message : 'Unknown error' },
      { status: 500 },
    );
  }
}
