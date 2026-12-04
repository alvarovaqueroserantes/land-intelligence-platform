/**
 * Agent Platform — long-term memory (Phase 4): defensive narrowers + fetchers.
 */
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { __test, addMemory, deleteMemory, getMemory } from '@/lib/api/agentMemory';

const { normalizeMemorySnapshot, normalizeMemoryItem } = __test;

function jsonResponse(body: unknown, status = 200): Response {
  return new Response(JSON.stringify(body), {
    status,
    headers: { 'Content-Type': 'application/json' },
  });
}

describe('normalizeMemorySnapshot', () => {
  it('maps both groups (snake_case created_at) and drops items without id/text', () => {
    const out = normalizeMemorySnapshot({
      enabled: true,
      namespace: 'user:alvaro',
      core: [
        { id: 'm1', text: 'Focus on poultry in MY', kind: 'preference', source: 'user', created_at: '2026-06-18T10:00:00Z' },
        { id: 'm2' }, // no text → dropped
      ],
      longTerm: [{ id: 'm3', text: 'IWK runs Region A sites' }, { text: 'no id' }],
    });
    expect(out.enabled).toBe(true);
    expect(out.namespace).toBe('user:alvaro');
    expect(out.core).toHaveLength(1);
    expect(out.core[0]).toEqual({
      id: 'm1',
      text: 'Focus on poultry in MY',
      kind: 'preference',
      source: 'user',
      createdAt: '2026-06-18T10:00:00Z',
    });
    expect(out.longTerm).toHaveLength(1);
    expect(out.longTerm[0].id).toBe('m3');
  });

  it('defaults a disabled / non-object payload safely', () => {
    expect(normalizeMemorySnapshot({ enabled: false })).toEqual({
      enabled: false,
      namespace: '',
      core: [],
      longTerm: [],
    });
    expect(normalizeMemorySnapshot(null).enabled).toBe(false);
  });
});

describe('normalizeMemoryItem', () => {
  it('unwraps a {memory} envelope and a bare item', () => {
    expect(normalizeMemoryItem({ memory: { id: 'm1', text: 'x' } })?.id).toBe('m1');
    expect(normalizeMemoryItem({ id: 'm2', text: 'y' })?.id).toBe('m2');
    expect(normalizeMemoryItem({ id: 'm3' })).toBeNull();
  });
});

describe('memory fetchers', () => {
  beforeEach(() => vi.restoreAllMocks());
  afterEach(() => vi.restoreAllMocks());

  it('getMemory hits the BFF and normalizes', async () => {
    const spy = vi.spyOn(globalThis, 'fetch').mockResolvedValue(jsonResponse({ enabled: true, core: [], longTerm: [] }));
    const out = await getMemory();
    expect(String(spy.mock.calls[0][0])).toBe('/api/assistant-memory');
    expect(out.enabled).toBe(true);
  });

  it('addMemory POSTs text + core and returns the item', async () => {
    const spy = vi
      .spyOn(globalThis, 'fetch')
      .mockResolvedValue(jsonResponse({ ok: true, memory: { id: 'm9', text: 'remember this' } }));
    const ok = await addMemory('remember this', true);
    const init = spy.mock.calls[0][1] as RequestInit;
    expect(init.method).toBe('POST');
    expect(JSON.parse(init.body as string)).toEqual({ text: 'remember this', core: true });
    expect(ok).not.toBeNull();
    expect(ok?.id).toBe('m9');
  });

  it('deleteMemory DELETEs the id and returns the flag', async () => {
    const spy = vi.spyOn(globalThis, 'fetch').mockResolvedValue(jsonResponse({ ok: true, deleted: true }));
    const ok = await deleteMemory('m9');
    expect(String(spy.mock.calls[0][0])).toBe('/api/assistant-memory/m9');
    expect((spy.mock.calls[0][1] as RequestInit).method).toBe('DELETE');
    expect(ok).toBe(true);
  });
});
