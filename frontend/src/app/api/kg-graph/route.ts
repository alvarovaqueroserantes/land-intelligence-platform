import { NextResponse } from 'next/server';
import { fetchFastApiJson } from '@/lib/server/fastapi';

export const runtime = 'nodejs';

/**
 * BFF proxy over FastAPI `GET /api/v1/kg/graph`.
 *
 * Forwards the Graph-tab "different assumptions" knobs verbatim — `country`,
 * `asset_class`, `predicates` (comma-separated), `min_confidence`, `since_run`,
 * `limit` — plus the ego/expand knobs `focus` (entity id) + `depth` (hops),
 * applied server-side. On any upstream failure returns a 500 with an `error`
 * message so the hook can surface it without crashing the page.
 */
export async function GET(req: Request): Promise<NextResponse> {
  const { searchParams } = new URL(req.url);

  const upstreamParams = new URLSearchParams();
  for (const key of ['country', 'asset_class', 'predicates', 'min_confidence', 'since_run', 'focus']) {
    const value = searchParams.get(key);
    if (value) upstreamParams.set(key, value);
  }
  for (const key of ['limit', 'depth']) {
    const raw = searchParams.get(key);
    if (raw && Number.isFinite(Number(raw))) {
      upstreamParams.set(key, String(Number(raw)));
    }
  }

  const qs = upstreamParams.toString();
  try {
    const upstream = await fetchFastApiJson<unknown>(
      `/api/v1/kg/graph${qs ? `?${qs}` : ''}`,
    );
    return NextResponse.json(upstream);
  } catch (error) {
    return NextResponse.json(
      { error: error instanceof Error ? error.message : 'Unknown error' },
      { status: 500 },
    );
  }
}
