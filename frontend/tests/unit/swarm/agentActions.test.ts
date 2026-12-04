/**
 * Agent Platform — operator-gated actions (Phase 3): defensive narrowers +
 * fetchers for the catalog / propose / execute contract.
 */
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import {
  __test,
  executeAction,
  getActionsCatalog,
  proposeAction,
} from '@/lib/api/agentActions';

const { normalizeActionsCatalog, normalizeProposeResult, normalizeExecuteResult } = __test;

function jsonResponse(body: unknown, status = 200): Response {
  return new Response(JSON.stringify(body), {
    status,
    headers: { 'Content-Type': 'application/json' },
  });
}

describe('normalizeActionsCatalog', () => {
  it('maps the catalog, coerces a bad danger, and drops keyless rows', () => {
    const out = normalizeActionsCatalog({
      enabled: true,
      maxPerConversation: 3,
      remaining: 2,
      actions: [
        { name: 'launch_discovery_run', label: 'Launch run', danger: 'high', reversible: false },
        { name: 'optimize_portfolio', danger: 'weird' }, // bad danger → medium; label → name
        { label: 'no name' }, // dropped
      ],
      recentAudit: [
        { ts: '2026-06-18T10:00:00Z', phase: 'execute', action: 'stop_discovery_run', status: 'ok' },
        { phase: 'x' }, // dropped (no action)
      ],
    });
    expect(out.enabled).toBe(true);
    expect(out.remaining).toBe(2);
    expect(out.actions).toHaveLength(2);
    expect(out.actions[1]).toEqual({
      name: 'optimize_portfolio',
      label: 'optimize_portfolio',
      description: '',
      danger: 'medium',
      reversible: false,
    });
    expect(out.recentAudit).toHaveLength(1);
    expect(out.recentAudit[0].action).toBe('stop_discovery_run');
    expect(out.recentAudit[0].extra).toEqual({ status: 'ok' });
  });

  it('defaults a disabled / partial snapshot safely (remaining null when absent)', () => {
    const out = normalizeActionsCatalog({ enabled: false });
    expect(out.enabled).toBe(false);
    expect(out.remaining).toBeNull();
    expect(out.actions).toEqual([]);
    expect(out.recentAudit).toEqual([]);
  });

  it('coerces a non-object payload to a disabled default', () => {
    const out = normalizeActionsCatalog(null);
    expect(out.enabled).toBe(false);
    expect(out.maxPerConversation).toBe(0);
  });
});

describe('normalizeProposeResult', () => {
  it('keeps a valid proposal and marks ok', () => {
    const out = normalizeProposeResult({
      ok: true,
      enabled: true,
      proposal: {
        action: 'launch_discovery_run',
        summary: 'Launch a live run across MY, ID',
        danger: 'high',
        reversible: false,
        estimate: '~$40 · 6h cap',
        details: { countries: 'MY, ID', workers: 1 },
      },
    });
    expect(out.ok).toBe(true);
    expect(out.enabled).toBe(true);
    expect(out.proposal?.danger).toBe('high');
    expect(out.proposal?.details).toEqual({ countries: 'MY, ID', workers: 1 });
  });

  it('returns ok:false when the proposal is missing or actions are disabled', () => {
    expect(normalizeProposeResult({ ok: true }).ok).toBe(false);
    const disabled = normalizeProposeResult({ ok: false, enabled: false, error: 'off' });
    expect(disabled.enabled).toBe(false);
    expect(disabled.error).toBe('off');
  });
});

describe('normalizeExecuteResult', () => {
  it('maps a success with remaining', () => {
    const out = normalizeExecuteResult({ ok: true, summary: 'Run started', data: { pid: 42 }, remaining: 1 });
    expect(out.ok).toBe(true);
    expect(out.summary).toBe('Run started');
    expect(out.data).toEqual({ pid: 42 });
    expect(out.remaining).toBe(1);
  });

  it('maps an error result', () => {
    const out = normalizeExecuteResult({ ok: false, error: 'not authorized' });
    expect(out.ok).toBe(false);
    expect(out.error).toBe('not authorized');
    expect(out.remaining).toBeNull();
  });
});

describe('action fetchers', () => {
  beforeEach(() => vi.restoreAllMocks());
  afterEach(() => vi.restoreAllMocks());

  it('getActionsCatalog hits the BFF with conversationId', async () => {
    const spy = vi.spyOn(globalThis, 'fetch').mockResolvedValue(jsonResponse({ enabled: true, actions: [] }));
    await getActionsCatalog('c1');
    const url = String(spy.mock.calls[0][0]);
    expect(url).toMatch(/^\/api\/assistant-actions\?/);
    expect(url).toContain('conversationId=c1');
  });

  it('proposeAction POSTs action + params', async () => {
    const spy = vi
      .spyOn(globalThis, 'fetch')
      .mockResolvedValue(jsonResponse({ ok: true, enabled: true, proposal: { action: 'stop_discovery_run', summary: 's', danger: 'medium', reversible: true, estimate: '', details: {} } }));
    const out = await proposeAction('stop_discovery_run', {});
    const [url, init] = spy.mock.calls[0];
    expect(String(url)).toBe('/api/assistant-actions/propose');
    expect((init as RequestInit).method).toBe('POST');
    expect(JSON.parse((init as RequestInit).body as string)).toEqual({ action: 'stop_discovery_run', params: {} });
    expect(out.ok).toBe(true);
  });

  it('executeAction POSTs action + params + conversationId', async () => {
    const spy = vi.spyOn(globalThis, 'fetch').mockResolvedValue(jsonResponse({ ok: true, summary: 'done', remaining: 0 }));
    await executeAction('curate_kg', { canonical_name: 'X' }, 'c9');
    const init = spy.mock.calls[0][1] as RequestInit;
    expect(JSON.parse(init.body as string)).toEqual({
      action: 'curate_kg',
      params: { canonical_name: 'X' },
      conversationId: 'c9',
    });
  });

  it('execute surfaces a 403 as a friendly error (operator-gated)', async () => {
    vi.spyOn(globalThis, 'fetch').mockResolvedValue(jsonResponse({ error: 'Operator approval required' }, 403));
    await expect(executeAction('launch_discovery_run', {})).rejects.toThrow(/Operator approval required/);
  });
});
