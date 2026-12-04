import { NextResponse } from 'next/server';
import { fetchFastApiJson } from '@/lib/server/fastapi';

export const runtime = 'nodejs';

/**
 * BFF proxy over FastAPI `GET /api/v1/assistant/agents` (the swarm hierarchy:
 * Planner Master → Workflows → Agents with each agent's system prompt, tools,
 * and default/effective model) and `GET /api/v1/assistant/agents/models` (the
 * selectable model list, when `?models=1` is present).
 *
 * Read-only. On any upstream failure returns a 500 with an `error` message so
 * the Agent Console can surface it without crashing the Inspector.
 */
export async function GET(req: Request): Promise<NextResponse> {
  const { searchParams } = new URL(req.url);
  const path = searchParams.get('models')
    ? '/api/v1/assistant/agents/models'
    : '/api/v1/assistant/agents';
  try {
    const upstream = await fetchFastApiJson<unknown>(path);
    return NextResponse.json(upstream);
  } catch (error) {
    return NextResponse.json(
      { error: error instanceof Error ? error.message : 'Unknown error' },
      { status: 500 },
    );
  }
}
