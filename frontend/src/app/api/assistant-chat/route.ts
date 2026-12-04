import { NextResponse } from 'next/server';
import { fetchFastApiResponse } from '@/lib/server/fastapi';
import type { AssistantProvider } from '@/lib/api/assistant';

export const runtime = 'nodejs';
// SSE must not be buffered/cached by Next's fetch cache or any edge layer.
export const dynamic = 'force-dynamic';

const PROVIDERS: ReadonlySet<string> = new Set<AssistantProvider>(['claude', 'deepseek', 'auto']);

interface ChatBody {
  messages?: Array<{ role?: unknown; content?: unknown }>;
  provider?: unknown;
  conversationId?: unknown;
}

/**
 * BFF proxy over FastAPI `POST /api/v1/assistant/chat` (SSE).
 *
 * Mirrors `app/api/chat/route.ts`: forwards the request body, then streams the
 * upstream response body straight through to the browser via a `ReadableStream`
 * — but here we pass the raw `data: {json}\n\n` frames through UNCHANGED (the
 * client parses them with the SSE parser in `lib/api/assistant.ts`). The BFF
 * never parses the stream, so a new event type added server-side reaches the
 * client without a route change.
 */
export async function POST(req: Request): Promise<Response> {
  const body = (await req.json().catch(() => ({}))) as ChatBody;

  const messages = Array.isArray(body.messages)
    ? body.messages
        .filter((m): m is { role: unknown; content: unknown } => !!m && typeof m === 'object')
        .map((m) => ({
          role: m.role === 'assistant' ? 'assistant' : 'user',
          content: typeof m.content === 'string' ? m.content : '',
        }))
        .filter((m) => m.content.length > 0)
    : [];

  if (messages.length === 0) {
    return NextResponse.json({ error: 'Missing messages' }, { status: 400 });
  }

  const provider: AssistantProvider =
    typeof body.provider === 'string' && PROVIDERS.has(body.provider)
      ? (body.provider as AssistantProvider)
      : 'auto';

  // Resume token — omitted on the first turn of a brand-new conversation (the
  // backend mints the id and streams it back as the `conversation` event).
  const conversationId =
    typeof body.conversationId === 'string' && body.conversationId.length > 0
      ? body.conversationId
      : undefined;

  let upstream: Response;
  try {
    upstream = await fetchFastApiResponse('/api/v1/assistant/chat', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json', Accept: 'text/event-stream' },
      body: JSON.stringify({ messages, provider, conversationId }),
      signal: req.signal,
    });
  } catch (error) {
    return NextResponse.json(
      { error: error instanceof Error ? error.message : 'Assistant backend unavailable' },
      { status: 502 },
    );
  }

  if (!upstream.ok || !upstream.body) {
    const detail = await upstream.text().catch(() => '');
    return NextResponse.json(
      { error: `Assistant request failed (${upstream.status})${detail ? `: ${detail}` : ''}` },
      { status: upstream.status || 502 },
    );
  }

  // Stream the upstream SSE body through unchanged. A small ReadableStream
  // pump (like app/api/chat/route.ts) keeps backpressure honest and forwards
  // an upstream abort to the reader.
  const reader = upstream.body.getReader();
  const stream = new ReadableStream<Uint8Array>({
    async pull(controller) {
      try {
        const { done, value } = await reader.read();
        if (done) {
          controller.close();
          return;
        }
        if (value) controller.enqueue(value);
      } catch {
        controller.close();
      }
    },
    cancel() {
      void reader.cancel();
    },
  });

  return new Response(stream, {
    headers: {
      'Content-Type': 'text/event-stream; charset=utf-8',
      'Cache-Control': 'no-cache, no-transform',
      Connection: 'keep-alive',
      'X-Accel-Buffering': 'no',
    },
  });
}
