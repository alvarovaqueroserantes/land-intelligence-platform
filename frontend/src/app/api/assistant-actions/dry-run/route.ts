import { NextResponse } from 'next/server';
import { fetchFastApiResponse } from '@/lib/server/fastapi';

export const runtime = 'nodejs';

interface DryRunBody {
  ops?: unknown;
  runRef?: unknown;
  registryPath?: unknown;
}

/**
 * BFF proxy over FastAPI `POST /api/v1/assistant/changeset/dry-run` — previews a
 * change-set (per-op before/after diff + server-computed valuation deltas)
 * without any side-effects. The change-set engine is OFF by default upstream, so
 * a disabled 200 body (`{ok:false, enabled:false}`) is forwarded verbatim.
 */
export async function POST(req: Request): Promise<NextResponse> {
  const body = (await req.json().catch(() => ({}))) as DryRunBody;
  const ops = Array.isArray(body.ops) ? body.ops : [];
  const runRef = typeof body.runRef === 'string' ? body.runRef : undefined;
  const registryPath = typeof body.registryPath === 'string' ? body.registryPath : undefined;

  try {
    const upstream = await fetchFastApiResponse('/api/v1/assistant/changeset/dry-run', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ ops, runRef, registryPath }),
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
