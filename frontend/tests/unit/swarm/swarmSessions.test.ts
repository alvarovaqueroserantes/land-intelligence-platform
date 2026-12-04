/**
 * `SwarmSession` normalizer tests — Monitor · History.
 *
 * Verifies the defensive narrowing of one session record: type coercion,
 * honest nulls for `durationSeconds` / `candidatesDiscovered`, status fallback,
 * and rejection of a record without a usable `sessionId`.
 */
import { describe, expect, it } from 'vitest';
import { __normalizeSwarmSessionForTest as normalize } from '@/lib/api/swarm';

describe('normalizeSwarmSession', () => {
  it('forwards a complete record verbatim', () => {
    const out = normalize({
      sessionId: 'swarm-20260616T120000Z',
      status: 'running',
      startedAt: '2026-06-16T12:00:00Z',
      stoppedAt: null,
      durationSeconds: 3600,
      countries: ['MY', 'SG'],
      provider: 'claude',
      mode: 'live',
      maxHours: 12,
      daemonPid: 4242,
      regionsReset: 5,
      cycles: 8,
      desksRun: 24,
      regionsCovered: 40,
      geoEnriched: 12,
      usdSpent: 13.37,
      candidatesDiscovered: 56,
    });
    expect(out).not.toBeNull();
    expect(out!.sessionId).toBe('swarm-20260616T120000Z');
    expect(out!.status).toBe('running');
    expect(out!.countries).toEqual(['MY', 'SG']);
    expect(out!.usdSpent).toBe(13.37);
    expect(out!.candidatesDiscovered).toBe(56);
    expect(out!.durationSeconds).toBe(3600);
  });

  it('keeps honest nulls for non-derivable fields', () => {
    const out = normalize({
      sessionId: 's1',
      status: 'stopped',
      startedAt: '2026-06-16T12:00:00Z',
      stoppedAt: '2026-06-16T13:00:00Z',
      durationSeconds: null,
      candidatesDiscovered: null,
      provider: 'deepseek',
      mode: 'live',
    });
    expect(out).not.toBeNull();
    expect(out!.durationSeconds).toBeNull();
    expect(out!.candidatesDiscovered).toBeNull();
    // Missing numeric fields default to 0, not null.
    expect(out!.cycles).toBe(0);
    expect(out!.usdSpent).toBe(0);
  });

  it('falls back to a safe status and shadow mode on garbage', () => {
    const out = normalize({
      sessionId: 's2',
      status: 'bogus',
      startedAt: 12345 as unknown as string,
      countries: ['MY', 42 as unknown as string],
    });
    expect(out).not.toBeNull();
    expect(out!.status).toBe('ended');
    expect(out!.mode).toBe('shadow');
    expect(out!.startedAt).toBe(''); // non-string coerced away
    expect(out!.countries).toEqual(['MY']); // non-string entry dropped
  });

  it('rejects a record without a usable sessionId', () => {
    expect(normalize({ status: 'running' })).toBeNull();
    expect(normalize({ sessionId: '' })).toBeNull();
    expect(normalize(null)).toBeNull();
    expect(normalize('nope')).toBeNull();
  });
});
