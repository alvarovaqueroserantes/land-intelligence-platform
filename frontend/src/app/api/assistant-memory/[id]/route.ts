import { NextResponse } from 'next/server';
import { fetchFastApiResponse } from '@/lib/server/fastapi';

export const runtime = 'nodejs';

type RouteProps = { params: Promise<{ id: string }> };

/** BFF proxy — DELETE one memory (`DELETE /api/v1/assistant/memory/{id}`). */
export async function DELETE(_req: Request, props: RouteProps): Promise<NextResponse> {
  const { id } = await props.params;
  if (!id) return NextResponse.json({ error: 'id required' }, { status: 400 });
  try {
    const upstream = await fetchFastApiResponse(
      `/api/v1/assistant/memory/${encodeURIComponent(id)}`,
      { method: 'DELETE' },
    );
    const payload = await upstream.json().catch(() => null);
    return NextResponse.json(payload ?? { ok: false }, {
      status: upstream.ok ? 200 : upstream.status || 502,
    });
  } catch (error) {
    return NextResponse.json(
      { ok: false, error: error instanceof Error ? error.message : 'Unknown error' },
      { status: 500 },
    );
  }
}
