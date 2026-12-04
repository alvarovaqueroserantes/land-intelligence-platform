/**
 * `SwarmWikiEntry` normalizer tests.
 *
 * Verifies defensive narrowing of one wiki entry record: section, name, path fallback,
 * size calculation, and rejection of malformed objects.
 */
import { describe, expect, it } from 'vitest';
import { __normalizeWikiEntryForTest as normalize } from '@/lib/api/swarm';

describe('normalizeWikiEntry', () => {
  it('forwards a complete record verbatim', () => {
    const out = normalize({
      section: 'regions',
      name: 'MY',
      path: 'regions/MY.md',
      sizeBytes: 1024,
      modifiedAt: '2026-06-21T12:00:00Z',
    });
    expect(out).not.toBeNull();
    expect(out!.section).toBe('regions');
    expect(out!.name).toBe('MY');
    expect(out!.path).toBe('regions/MY.md');
    expect(out!.sizeBytes).toBe(1024);
    expect(out!.modifiedAt).toBe('2026-06-21T12:00:00Z');
  });

  it('provides safe fallbacks for missing optional attributes', () => {
    const out = normalize({
      name: 'heuristics',
    });
    expect(out).not.toBeNull();
    expect(out!.section).toBe('');
    expect(out!.name).toBe('heuristics');
    expect(out!.path).toBe('/heuristics.md'); // empty section defaults to path prefix /
    expect(out!.sizeBytes).toBe(0);
    expect(out!.modifiedAt).toBe('');
  });

  it('coerces types defensively', () => {
    const out = normalize({
      section: 123 as unknown as string,
      name: 'MY',
      sizeBytes: '512' as unknown as number, // string coerced to number
    });
    expect(out).not.toBeNull();
    expect(out!.section).toBe(''); // non-string section drops to fallback
    expect(out!.sizeBytes).toBe(512);
  });

  it('rejects a record without a usable name', () => {
    expect(normalize({ section: 'regions' })).toBeNull();
    expect(normalize({ name: '' })).toBeNull();
    expect(normalize(null)).toBeNull();
    expect(normalize('bogus')).toBeNull();
  });
});
