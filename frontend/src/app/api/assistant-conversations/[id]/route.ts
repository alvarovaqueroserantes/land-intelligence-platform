import { NextResponse } from 'next/server';
import { fetchFastApiResponse } from '@/lib/server/fastapi';

export const runtime = 'nodejs';

type RouteProps = { params: Promise<{ id: string }> };

function upstreamPath(id: string): string {
  return `/api/v1/assistant/conversations/${encodeURIComponent(id)}`;
}

async function forward(path: string, init?: RequestInit): Promise<NextResponse> {
  const response = await fetchFastApiResponse(path, init);
  const payload = await response.json().catch(() => null);
  if (!response.ok) {
    return NextResponse.json(
      {
        error:
          payload && typeof payload === 'object' && 'detail' in payload
            ? String((payload as { detail: unknown }).detail)
            : `Conversation request failed (${response.status})`,
      },
      { status: response.status || 502 },
    );
  }
  return NextResponse.json(payload);
}

/** BFF proxy — GET one full conversation thread. */
export async function GET(_req: Request, props: RouteProps): Promise<NextResponse> {
  const { id } = await props.params;
  if (!id) return NextResponse.json({ error: 'id required' }, { status: 400 });
  try {
    return await forward(upstreamPath(id));
  } catch (error) {
    return NextResponse.json(
      { error: error instanceof Error ? error.message : 'Unknown error' },
      { status: 500 },
    );
  }
}

interface PatchBody {
  title?: unknown;
  pinned?: unknown;
}

/** BFF proxy — PATCH `{ title?, pinned? }` to rename / pin a conversation. */
export async function PATCH(req: Request, props: RouteProps): Promise<NextResponse> {
  const { id } = await props.params;
  if (!id) return NextResponse.json({ error: 'id required' }, { status: 400 });

  const body = (await req.json().catch(() => ({}))) as PatchBody;
  const patch: { title?: string; pinned?: boolean } = {};
  if (typeof body.title === 'string') patch.title = body.title;
  if (typeof body.pinned === 'boolean') patch.pinned = body.pinned;

  if (Object.keys(patch).length === 0) {
    return NextResponse.json({ error: 'Nothing to update' }, { status: 400 });
  }

  try {
    return await forward(upstreamPath(id), {
      method: 'PATCH',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(patch),
    });
  } catch (error) {
    return NextResponse.json(
      { error: error instanceof Error ? error.message : 'Unknown error' },
      { status: 500 },
    );
  }
}

/** BFF proxy — DELETE a conversation. */
export async function DELETE(_req: Request, props: RouteProps): Promise<NextResponse> {
  const { id } = await props.params;
  if (!id) return NextResponse.json({ error: 'id required' }, { status: 400 });
  try {
    return await forward(upstreamPath(id), { method: 'DELETE' });
  } catch (error) {
    return NextResponse.json(
      { error: error instanceof Error ? error.message : 'Unknown error' },
      { status: 500 },
    );
  }
}
