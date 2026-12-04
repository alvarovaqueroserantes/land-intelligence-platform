import { type NextRequest, NextResponse } from 'next/server';
import { fetchFastApiJson } from '@/lib/server/fastapi';

export const runtime = 'nodejs';

/**
 * BFF proxy over FastAPI `GET /api/v1/swarm/wiki/{section}/{name}`.
 *
 * Fetches the raw Markdown content of a specific LLM-Wiki entry by its
 * `section` and `name`.  Returns 404 when the entry hasn't been synthesised
 * yet (consolidation daemon hasn't run for that region/asset-class yet).
 */
export async function GET(
  _req: NextRequest,
  { params }: { params: Promise<{ slug: string[] }> },
): Promise<NextResponse> {
  const { slug } = await params;
  if (!slug || slug.length < 2) {
    return NextResponse.json(
      { error: 'Invalid wiki path — expected /swarm-wiki-entry/[section]/[name]' },
      { status: 400 },
    );
  }
  const [section, name] = slug;
  try {
    const upstream = await fetchFastApiJson<unknown>(
      `/api/v1/swarm/wiki/${encodeURIComponent(section)}/${encodeURIComponent(name)}`,
    );
    return NextResponse.json(upstream);
  } catch (error) {
    const status = error instanceof Error && error.message.includes('404') ? 404 : 500;
    return NextResponse.json(
      { error: error instanceof Error ? error.message : 'Unknown error' },
      { status },
    );
  }
}
