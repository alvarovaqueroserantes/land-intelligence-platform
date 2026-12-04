/**
 * Backbone feature-flag client — defensive narrowing of the flag matrix.
 */
import { describe, expect, it } from 'vitest';
import { __test } from '@/lib/api/systemFlags';

const { normalizeSystemFlags } = __test;

describe('normalizeSystemFlags', () => {
  it('narrows grouped flags + coerces booleans', () => {
    const sf = normalizeSystemFlags({
      groups: ['governance', 'safe-mutation', 'provider-layer'],
      flags: [
        {
          key: 'REOS_CATALOG_GOVERNS_ASSISTANT',
          label: 'Catalog governs — Assistant',
          description: 'x',
          group: 'governance',
          default: true,
          value: true,
          needsKeys: false,
          scope: 'env',
          toggleable: false,
        },
        {
          key: 'REOS_TRIBUNAL_PROVIDER_LAYER',
          group: 'provider-layer',
          default: false,
          value: false,
          needsKeys: true,
          scope: 'env',
          toggleable: false,
        },
        { description: 'no key — dropped' },
      ],
    });
    expect(sf.groups).toEqual(['governance', 'safe-mutation', 'provider-layer']);
    expect(sf.flags).toHaveLength(2);
    expect(sf.flags[0].label).toBe('Catalog governs — Assistant');
    expect(sf.flags[1].label).toBe('REOS_TRIBUNAL_PROVIDER_LAYER'); // falls back to key
    expect(sf.flags[1].needsKeys).toBe(true);
  });

  it('derives groups from flags when the groups array is absent', () => {
    const sf = normalizeSystemFlags({
      flags: [{ key: 'A', group: 'observability', default: false, value: false }],
    });
    expect(sf.groups).toEqual(['observability']);
  });

  it('defaults to empty on a malformed payload', () => {
    expect(normalizeSystemFlags(undefined)).toEqual({ groups: [], flags: [] });
  });
});
