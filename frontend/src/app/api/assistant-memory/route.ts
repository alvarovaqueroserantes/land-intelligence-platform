import { NextResponse } from 'next/server';
import { fetchFastApiResponse } from '@/lib/server/fastapi';

export const runtime = 'nodejs';

/**
 * BFF proxy over FastAPI `GET /api/v1/assistant/memory` (the agent's long-term
 * memory: core profile + long-term notes + the `enabled` flag) and
 * `POST /api/v1/assistant/memory` (add a memory; `core:true` pins to profile).
 *
 * On any upstream failure returns a 500 with an `error` message so the memory
 * surface can show its error/disabled state without crashing the Inspector.
 */
export async function GET(): Promise<NextResponse> {
  try {
    const upstream = await fetchFastApiResponse('/api/v1/assistant/memory');
    const payload = await upstream.json().catch(() => null);
    return NextResponse.json(payload ?? { enabled: false }, {
      status: upstream.ok ? 200 : upstream.status || 502,
    });
  } catch (error) {
    return NextResponse.json(
      { error: error instanceof Error ? error.message : 'Unknown error' },
      { status: 500 },
    );
  }
}

interface MemoryBody {
  text?: unknown;
  core?: unknown;
}

export async function POST(req: Request): Promise<NextResponse> {
  const body = (await req.json().catch(() => ({}))) as MemoryBody;
  const text = typeof body.text === 'string' ? body.text.trim() : '';
  if (!text) return NextResponse.json({ error: 'Missing text' }, { status: 400 });
  const core = body.core === true;

  try {
    const upstream = await fetchFastApiResponse('/api/v1/assistant/memory', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ text, core }),
    });
    const payload = await upstream.json().catch(() => null);
    return NextResponse.json(payload ?? { ok: false }, {
      status: upstream.ok ? 200 : upstream.status || 502,
    });
  } catch (error) {
    return NextResponse.json(
      { ok: false, error: error instanceof Error ? error.message : 'Unknown error' },
      { status: 502 },
    );
  }
}
