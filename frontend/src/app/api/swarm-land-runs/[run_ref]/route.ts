import { NextResponse } from 'next/server';
import { fetchFastApiJson } from '@/lib/server/fastapi';

export const runtime = 'nodejs';

type RouteProps = { params: Promise<{ run_ref: string }> };

/**
 * BFF proxy over FastAPI `GET /api/v1/swarm/land-runs/{run_ref}`.
 *
 * Returns the full land-run result dict. Surfaces a 404 when the run does not
 * exist (so the caller can distinguish "missing" from "backend down"); any
 * other failure surfaces as a 500 with an `error` message.
 */
export async function GET(_req: Request, props: RouteProps): Promise<NextResponse> {
  const { run_ref: runRef } = await props.params;
  if (!runRef) return NextResponse.json({ error: 'run_ref required' }, { status: 400 });
  try {
    const upstream = await fetchFastApiJson<unknown>(
      `/api/v1/swarm/land-runs/${encodeURIComponent(runRef)}`,
    );
    return NextResponse.json(upstream);
  } catch (error) {
    const message = error instanceof Error ? error.message : 'Unknown error';
    if (message.includes('404')) {
      return NextResponse.json({ error: 'not found' }, { status: 404 });
    }
    return NextResponse.json({ error: message }, { status: 500 });
  }
}
