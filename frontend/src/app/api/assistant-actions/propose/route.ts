import { NextResponse } from 'next/server';
import { fetchFastApiResponse } from '@/lib/server/fastapi';

export const runtime = 'nodejs';

interface ProposeBody {
  action?: unknown;
  params?: unknown;
}

/**
 * BFF proxy over FastAPI `POST /api/v1/assistant/actions/propose` — dry-runs an
 * action with params and returns an approval card (summary / danger /
 * reversibility / estimate / details). Never executes; safe to call freely.
 *
 * The upstream status is forwarded verbatim (e.g. a disabled-actions 200 with
 * `{ok:false, enabled:false}`) so the panel can render the right state.
 */
export async function POST(req: Request): Promise<NextResponse> {
  const body = (await req.json().catch(() => ({}))) as ProposeBody;
  const action = typeof body.action === 'string' ? body.action : '';
  if (!action) return NextResponse.json({ error: 'Missing action' }, { status: 400 });
  const params =
    body.params && typeof body.params === 'object' && !Array.isArray(body.params)
      ? body.params
      : {};

  try {
    const upstream = await fetchFastApiResponse('/api/v1/assistant/actions/propose', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ action, params }),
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
