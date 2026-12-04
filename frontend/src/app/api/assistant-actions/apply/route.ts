import { NextResponse } from 'next/server';
import { fetchFastApiResponse } from '@/lib/server/fastapi';

export const runtime = 'nodejs';

interface ApplyBody {
  ops?: unknown;
  runRef?: unknown;
  registryPath?: unknown;
  conversationId?: unknown;
}

/**
 * BFF proxy over FastAPI `POST /api/v1/assistant/changeset/apply` — commits a
 * previewed change-set as one atomic, audited, undoable unit of work.
 * Operator-gated + double-flagged upstream, so a 401/403 (or disabled body) is
 * forwarded with its status intact — the panel renders the right state.
 */
export async function POST(req: Request): Promise<NextResponse> {
  const body = (await req.json().catch(() => ({}))) as ApplyBody;
  const ops = Array.isArray(body.ops) ? body.ops : [];
  const runRef = typeof body.runRef === 'string' ? body.runRef : undefined;
  const registryPath = typeof body.registryPath === 'string' ? body.registryPath : undefined;
  const conversationId =
    typeof body.conversationId === 'string' && body.conversationId.length > 0
      ? body.conversationId
      : undefined;

  try {
    const upstream = await fetchFastApiResponse('/api/v1/assistant/changeset/apply', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ ops, runRef, registryPath, conversationId }),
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
