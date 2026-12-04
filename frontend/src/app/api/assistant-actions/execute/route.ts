import { NextResponse } from 'next/server';
import { fetchFastApiResponse } from '@/lib/server/fastapi';

export const runtime = 'nodejs';

interface ExecuteBody {
  action?: unknown;
  params?: unknown;
  conversationId?: unknown;
}

/**
 * BFF proxy over FastAPI `POST /api/v1/assistant/actions/execute` — runs an
 * approved action. Operator-gated upstream, so a 401/403 is forwarded with its
 * status (and any `{ok:false, error}` body) intact — the panel renders the
 * not-authorized state rather than crashing.
 */
export async function POST(req: Request): Promise<NextResponse> {
  const body = (await req.json().catch(() => ({}))) as ExecuteBody;
  const action = typeof body.action === 'string' ? body.action : '';
  if (!action) return NextResponse.json({ error: 'Missing action' }, { status: 400 });
  const params =
    body.params && typeof body.params === 'object' && !Array.isArray(body.params)
      ? body.params
      : {};
  const conversationId =
    typeof body.conversationId === 'string' && body.conversationId.length > 0
      ? body.conversationId
      : undefined;

  try {
    const upstream = await fetchFastApiResponse('/api/v1/assistant/actions/execute', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ action, params, conversationId }),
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
