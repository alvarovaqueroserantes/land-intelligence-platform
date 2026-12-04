import { NextResponse } from 'next/server';
import { fetchFastApiResponse } from '@/lib/server/fastapi';

export const runtime = 'nodejs';

interface UndoBody {
  snapshotId?: unknown;
  registryPath?: unknown;
}

/**
 * BFF proxy over FastAPI `POST /api/v1/assistant/changeset/undo` — operator-only
 * restore of a prior apply's snapshot (never an agent tool). Operator-gated
 * upstream; a 401/403 (or disabled body) is forwarded with its status intact.
 */
export async function POST(req: Request): Promise<NextResponse> {
  const body = (await req.json().catch(() => ({}))) as UndoBody;
  const snapshotId = typeof body.snapshotId === 'string' ? body.snapshotId : '';
  if (!snapshotId) return NextResponse.json({ error: 'Missing snapshotId' }, { status: 400 });
  const registryPath = typeof body.registryPath === 'string' ? body.registryPath : undefined;

  try {
    const upstream = await fetchFastApiResponse('/api/v1/assistant/changeset/undo', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ snapshotId, registryPath }),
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
