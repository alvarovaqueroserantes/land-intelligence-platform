/**
 * Single source of truth for KG edge-predicate presentation (color + label)
 * across the /swarm surface.
 *
 * Spec 11: colors now derive from CSS custom properties (``--platform-predicate-*``)
 * via ``getComputedStyle`` so a theme switch flips them. Hardcoded hex fallbacks
 * match the Platform light palette and keep MapLibre / Canvas2D rendering working
 * where CSS vars are unavailable (SSR or missing var).
 */
import { KG_PREDICATES, KG_PREDICATE_LABEL } from '@/lib/api/kg';

/** Read a CSS custom property from the document root, falling back to hex. */
function cssProp(name: string, fallbackHex: string): string {
  if (typeof window === 'undefined') return fallbackHex;
  const v = window.getComputedStyle(document.documentElement).getPropertyValue(name).trim();
  return v || fallbackHex;
}

/** Predicate → CSS var name. */
const PREDICATE_VAR: Record<string, string> = {
  OWNS: '--platform-predicate-owns',
  LISTED_BY: '--platform-predicate-listed_by',
  ANCHORED_BY: '--platform-predicate-anchored_by',
  NEAR: '--platform-predicate-near',
  WITHIN: '--platform-predicate-within',
  ADJACENT_TO: '--platform-predicate-adjacent_to',
  REZONING_CANDIDATE_OF: '--platform-predicate-rezoning_candidate_of',
};

/** Hardcoded fallback hex values — Platform light palette. */
const PREDICATE_FALLBACK_MAP: Record<string, string> = {
  OWNS: '#F59E0B',
  LISTED_BY: '#5B6CFF',
  ANCHORED_BY: '#8B5CF6',
  NEAR: '#14B8A6',
  WITHIN: '#22C55E',
  ADJACENT_TO: '#1E90FF',
  REZONING_CANDIDATE_OF: '#E11D48',
};

const FALLBACK_DEFAULT = '#6B7394';

/**
 * Predicate → edge color. Resolves from CSS vars in the browser,
 * falling back to the Platform light hex palette.
 */
export const PREDICATE_COLOR: Record<string, string> = new Proxy({} as Record<string, string>, {
  get(_target, key: string) {
    const varName = PREDICATE_VAR[key];
    const fallback = PREDICATE_FALLBACK_MAP[key] ?? FALLBACK_DEFAULT;
    return varName ? cssProp(varName, fallback) : fallback;
  },
});

export const PREDICATE_FALLBACK = FALLBACK_DEFAULT;

export const PREDICATE_LABEL = KG_PREDICATE_LABEL;
export const PREDICATE_ORDER = KG_PREDICATES;

export function predicateColor(predicate: string | null | undefined): string {
  if (!predicate) return FALLBACK_DEFAULT;
  const varName = PREDICATE_VAR[predicate];
  const fallback = PREDICATE_FALLBACK_MAP[predicate] ?? FALLBACK_DEFAULT;
  return varName ? cssProp(varName, fallback) : fallback;
}

export function predicateLabel(predicate: string): string {
  return PREDICATE_LABEL[predicate] ?? predicate;
}
