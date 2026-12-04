import { NextResponse } from 'next/server';
import { fetchFastApiJson } from '@/lib/server/fastapi';

export const runtime = 'nodejs';

/**
 * BFF proxy over FastAPI `GET /api/v1/assistant/actions` — the operator-gated
 * action catalog: which actions exist, their danger tier + reversibility, the
 * per-conversation budget (remaining executes), and a recent audit trail.
 *
 * Forwards `conversationId` so the budget is scoped to the active thread. Read
 * -only; on any upstream failure returns a 500 with an `error` message so the
 * `useAgentActions` hook can surface it without crashing the panel.
 */
export async function GET(req: Request): Promise<NextResponse> {
  const { searchParams } = new URL(req.url);
  const conversationId = searchParams.get('conversationId');
  const qs = conversationId
    ? `?conversationId=${encodeURIComponent(conversationId)}`
    : '';
  try {
    const upstream = await fetchFastApiJson<unknown>(`/api/v1/assistant/actions${qs}`);
    return NextResponse.json(upstream);
  } catch (error) {
    return NextResponse.json(
      { error: error instanceof Error ? error.message : 'Unknown error' },
      { status: 500 },
    );
  }
}
