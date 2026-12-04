import { NextResponse } from 'next/server';
import { fetchFastApiJson } from '@/lib/server/fastapi';

export const runtime = 'nodejs';

/**
 * BFF proxy over FastAPI GET /api/v1/dashboard/typed (typed DashboardPayload).
 * Forwards an optional `?runRef=` so the cockpit can open a specific run's
 * tribunal decision; omitted → the latest run.
 */
export async function GET(request: Request): Promise<NextResponse> {
  try {
    const runRef = new URL(request.url).searchParams.get('runRef');
    const path = runRef
      ? `/api/v1/dashboard/typed?runRef=${encodeURIComponent(runRef)}`
      : '/api/v1/dashboard/typed';
    const upstream = await fetchFastApiJson<unknown>(path);
    return NextResponse.json(upstream);
  } catch (error) {
    return NextResponse.json(
      { error: error instanceof Error ? error.message : 'Unknown error' },
      { status: 500 },
    );
  }
}
