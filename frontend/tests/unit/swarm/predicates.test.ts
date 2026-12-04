/**
 * Run A — `lib/swarm/predicates` centralized predicate presentation.
 *
 * SwarmGraphPanel and KgForceGraph previously each carried their own copy of the
 * predicate colors; both now import from here. These tests pin the exact brand
 * colors (so the Map/Graph/Assistant legends never silently diverge) and the
 * fallback behavior for unknown predicates. The vocabulary is the land-domain
 * `GRAPHRAG_PREDICATES` set.
 */
import { describe, expect, it } from 'vitest';
import { KG_PREDICATES, KG_PREDICATE_LABEL } from '@/lib/api/kg';
import {
  PREDICATE_COLOR,
  PREDICATE_FALLBACK,
  PREDICATE_LABEL,
  PREDICATE_ORDER,
  predicateColor,
  predicateLabel,
} from '@/lib/swarm/predicates';

describe('predicate colors', () => {
  it('defines the exact brand color for each canonical predicate', () => {
    expect(PREDICATE_COLOR.OWNS).toBe('#F59E0B');
    expect(PREDICATE_COLOR.LISTED_BY).toBe('#5B6CFF');
    expect(PREDICATE_COLOR.ANCHORED_BY).toBe('#8B5CF6');
    expect(PREDICATE_COLOR.NEAR).toBe('#14B8A6');
    expect(PREDICATE_COLOR.WITHIN).toBe('#22C55E');
    expect(PREDICATE_COLOR.ADJACENT_TO).toBe('#1E90FF');
    expect(PREDICATE_COLOR.REZONING_CANDIDATE_OF).toBe('#E11D48');
  });

  it('covers every canonical predicate', () => {
    for (const p of KG_PREDICATES) {
      expect(PREDICATE_COLOR[p]).toMatch(/^#[0-9A-Fa-f]{6}$/);
    }
  });

  it('falls back to the neutral color for unknown / nullish predicates', () => {
    expect(predicateColor('SOMETHING_ELSE')).toBe(PREDICATE_FALLBACK);
    expect(predicateColor(null)).toBe(PREDICATE_FALLBACK);
    expect(predicateColor(undefined)).toBe(PREDICATE_FALLBACK);
    expect(predicateColor('OWNS')).toBe('#F59E0B');
  });
});

describe('predicate labels + order', () => {
  it('re-exports the canonical labels + order from the API contract', () => {
    expect(PREDICATE_LABEL).toBe(KG_PREDICATE_LABEL);
    expect(PREDICATE_ORDER).toBe(KG_PREDICATES);
  });

  it('resolves a human label, falling back to the raw token', () => {
    expect(predicateLabel('REZONING_CANDIDATE_OF')).toBe('Rezoning candidate of');
    expect(predicateLabel('UNKNOWN_PREDICATE')).toBe('UNKNOWN_PREDICATE');
  });
});
