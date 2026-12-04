/**
 * Backbone provider client — defensive narrowing of the routing matrix +
 * live health, and the failure-rate → health-level mapping.
 */
import { describe, expect, it } from 'vitest';
import { __test } from '@/lib/api/providers';

const { normalizeRoutingMatrix, normalizeProviderHealthLive, healthLevel } = __test;

describe('normalizeRoutingMatrix', () => {
  it('maps roles + ordered candidates and coerces types', () => {
    const m = normalizeRoutingMatrix({
      cascadeEnabled: true,
      defaultTier: 't1_extract',
      roles: [
        {
          role: 'qualify',
          tier: 't1_extract',
          candidates: [
            { provider: 'deepseek', id: 'deepseek-v4-flash', inPerMtok: 0.14, outPerMtok: 0.28, rpm: 500, keyPresent: true, order: 0 },
            { provider: 'claude', id: 'claude-haiku-4-5', inPerMtok: 1, outPerMtok: 5, rpm: 50, keyPresent: false, order: 1 },
          ],
        },
        { role: '' }, // dropped — no role
        { tier: 'x' }, // dropped — no role
      ],
      providerLayer: { providers: {}, tiers: {} },
    });
    expect(m.cascadeEnabled).toBe(true);
    expect(m.defaultTier).toBe('t1_extract');
    expect(m.roles).toHaveLength(1);
    expect(m.roles[0].candidates).toHaveLength(2);
    expect(m.roles[0].candidates[1].keyPresent).toBe(false);
    expect(m.providerLayer).toHaveProperty('providers');
  });

  it('surfaces a per-role error instead of throwing', () => {
    const m = normalizeRoutingMatrix({
      roles: [{ role: 'debate', tier: 't3', candidates: [], error: "tier 't3' not in config" }],
    });
    expect(m.roles[0].error).toContain('not in config');
    expect(m.roles[0].candidates).toEqual([]);
  });

  it('defaults to empty on a malformed payload', () => {
    const m = normalizeRoutingMatrix(null);
    expect(m.roles).toEqual([]);
    expect(m.cascadeEnabled).toBe(false);
    expect(m.providerLayer).toEqual({});
  });
});

describe('normalizeProviderHealthLive', () => {
  it('narrows provider rows + windowSize', () => {
    const h = normalizeProviderHealthLive({
      windowSize: 50,
      providers: [
        { provider: 'brave', successes: 48, failures: 2, total: 50, failureRate: 0.04 },
        { successes: 1 }, // dropped — no provider
      ],
    });
    expect(h.windowSize).toBe(50);
    expect(h.providers).toHaveLength(1);
    expect(h.providers[0].provider).toBe('brave');
  });
});

describe('healthLevel', () => {
  it('maps failure rate → level, quiet providers read ready', () => {
    expect(healthLevel({ provider: 'x', successes: 0, failures: 0, total: 0, failureRate: 0 })).toBe('ready');
    expect(healthLevel({ provider: 'x', successes: 50, failures: 0, total: 50, failureRate: 0.0 })).toBe('ready');
    expect(healthLevel({ provider: 'x', successes: 35, failures: 15, total: 50, failureRate: 0.3 })).toBe('warming');
    expect(healthLevel({ provider: 'x', successes: 10, failures: 40, total: 50, failureRate: 0.8 })).toBe('down');
  });
});
