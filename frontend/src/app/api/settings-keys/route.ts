import { NextResponse } from 'next/server';
import { fetchFastApiJson } from '@/lib/server/fastapi';

export const runtime = 'nodejs';

/** BFF proxy over FastAPI GET /api/v1/settings/keys */
export async function GET(): Promise<NextResponse> {
  try {
    const upstream = await fetchFastApiJson<unknown>('/api/v1/settings/keys');
    return NextResponse.json(upstream);
  } catch (error) {
    return NextResponse.json(
      { error: error instanceof Error ? error.message : 'Unknown error' },
      { status: 500 },
    );
  }
}

/** BFF proxy over FastAPI POST /api/v1/settings/keys */
export async function POST(req: Request): Promise<NextResponse> {
  try {
    const body = await req.json();
    const upstream = await fetchFastApiJson<unknown>('/api/v1/settings/keys', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(body),
    });
    return NextResponse.json(upstream);
  } catch (error) {
    return NextResponse.json(
      { error: error instanceof Error ? error.message : 'Unknown error' },
      { status: 500 },
    );
  }
}
