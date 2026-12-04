import { NextResponse } from 'next/server';
import { fetchFastApiResponse } from '@/lib/server/fastapi';

export const runtime = 'nodejs';

interface ArtifactBody {
  tool?: unknown;
  params?: unknown;
}

/**
 * BFF proxy over FastAPI `POST /api/v1/assistant/artifact` — re-runs a read-only
 * artifact tool (chart/map/table/subgraph) with new params so the cockpit can
 * swap an artifact in place. Returns `{ok, artifact, summary}` (or
 * `{ok:false, error}`); the upstream status is forwarded so the inline control
 * can render a small error without a thread round-trip.
 */
export async function POST(req: Request): Promise<NextResponse> {
  const body = (await req.json().catch(() => ({}))) as ArtifactBody;
  const tool = typeof body.tool === 'string' ? body.tool : '';
  if (!tool) return NextResponse.json({ ok: false, error: 'Missing tool' }, { status: 400 });
  const params =
    body.params && typeof body.params === 'object' && !Array.isArray(body.params)
      ? body.params
      : {};

  try {
    const upstream = await fetchFastApiResponse('/api/v1/assistant/artifact', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ tool, params }),
    });
    const payload = await upstream.json().catch(() => null);
    return NextResponse.json(payload ?? { ok: false, error: 'Empty response' }, {
      status: upstream.ok ? 200 : upstream.status || 502,
    });
  } catch (error) {
    return NextResponse.json(
      { ok: false, error: error instanceof Error ? error.message : 'Unknown error' },
      { status: 502 },
    );
  }
}
