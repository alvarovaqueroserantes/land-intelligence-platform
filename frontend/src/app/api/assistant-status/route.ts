import { NextResponse } from 'next/server';
import { fetchFastApiJson } from '@/lib/server/fastapi';

export const runtime = 'nodejs';

/**
 * BFF proxy over FastAPI `GET /api/v1/assistant/status` — the Agent Platform
 * observability snapshot powering the cockpit's Agent Inspector: conversation
 * store backend (redis/json) + reachability + count, runtime posture, and live
 * LLM cost/token/call metrics.
 *
 * Read-only. On any upstream failure returns a 500 with an `error` message so
 * the `useAgentStatus` hook can surface it without crashing the Inspector.
 */
export async function GET(): Promise<NextResponse> {
  try {
    const upstream = await fetchFastApiJson<unknown>('/api/v1/assistant/status');
    return NextResponse.json(upstream);
  } catch (error) {
    return NextResponse.json(
      { error: error instanceof Error ? error.message : 'Unknown error' },
      { status: 500 },
    );
  }
}
