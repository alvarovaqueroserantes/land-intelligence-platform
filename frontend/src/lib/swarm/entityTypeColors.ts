/**
 * Platform LandIntel — single source of truth for KG entity-type + asset-class
 * brand colors across the /swarm surface (Map, Graph, Assistant mini-maps).
 *
 * Spec 11: colors now derive from CSS custom properties (``--platform-entity-*``,
 * ``--platform-predicate-*``) via ``getComputedStyle`` so a theme switch flips
 * them without touching TypeScript. Hardcoded hex fallbacks match the Platform
 * light palette and keep MapLibre paint expressions (which cannot consume
 * CSS vars) working identically.
 */

/** Read a CSS custom property from the document root, falling back to a hex
 *  literal when SSR or when the variable isn't defined. */
function cssProp(name: string, fallbackHex: string): string {
  if (typeof window === 'undefined') return fallbackHex;
  const v = window.getComputedStyle(document.documentElement).getPropertyValue(name).trim();
  return v || fallbackHex;
}

/** KG entity type → CSS var name. */
const ENTITY_VAR: Record<string, string> = {
  parcel: '--platform-entity-parcel',
  catalyst: '--platform-entity-catalyst',
  zoning_district: '--platform-entity-zoning_district',
  company: '--platform-entity-company',
  region: '--platform-entity-region',
};

/** Asset class → CSS var name (maps to the closest entity var). */
const ASSET_VAR: Record<string, string> = {
  industrial_land: '--platform-entity-parcel',
  residential_land: '--platform-entity-zoning_district',
  commercial_land: '--platform-entity-company',
  agricultural_land: '--platform-entity-region',
  mixed_development_land: '--platform-entity-catalyst',
  transit_oriented_land: '--platform-entity-parcel',
};

/** Hardcoded fallback hexes — the Platform light palette, used when CSS vars
 *  are unavailable (SSR, no document, or the var is missing). Also the
 *  canonical source for MapLibre paint expressions which need literal colors. */
const ENTITY_FALLBACK: Record<string, string> = {
  parcel: '#1E90FF',
  catalyst: '#8B5CF6',
  zoning_district: '#22C55E',
  company: '#F59E0B',
  region: '#14B8A6',
};

const ASSET_FALLBACK: Record<string, string> = {
  industrial_land: '#1E90FF',
  residential_land: '#22C55E',
  commercial_land: '#F59E0B',
  agricultural_land: '#14B8A6',
  mixed_development_land: '#8B5CF6',
  transit_oriented_land: '#5CB8FF',
};

const FALLBACK_DEFAULT = '#6B7394';

// ── Public color records (theme-aware reads — dynamic at call time) ──────

/** Entity-type color — resolved from CSS vars in the browser, fallback hex otherwise. */
export const ENTITY_TYPE_COLOR: Record<string, string> = new Proxy({} as Record<string, string>, {
  get(_target, key: string) {
    const varName = ENTITY_VAR[key];
    const fallback = ENTITY_FALLBACK[key] ?? FALLBACK_DEFAULT;
    return varName ? cssProp(varName, fallback) : fallback;
  },
});

/** Asset-class color — resolved from CSS vars in the browser. */
export const ASSET_CLASS_COLOR: Record<string, string> = new Proxy({} as Record<string, string>, {
  get(_target, key: string) {
    const varName = ASSET_VAR[key];
    const fallback = ASSET_FALLBACK[key] ?? FALLBACK_DEFAULT;
    return varName ? cssProp(varName, fallback) : fallback;
  },
});

/** Combined palette for single-lookup convenience. */
export const ENTITY_COLOR: Record<string, string> = new Proxy({} as Record<string, string>, {
  get(_target, key: string) {
    const eVar = ENTITY_VAR[key];
    const aVar = ASSET_VAR[key];
    const eFallback = ENTITY_FALLBACK[key];
    const aFallback = ASSET_FALLBACK[key];
    const varName = eVar ?? aVar;
    const fallback = eFallback ?? aFallback ?? FALLBACK_DEFAULT;
    return varName ? cssProp(varName, fallback) : fallback;
  },
});

export const ENTITY_TYPE_FALLBACK = FALLBACK_DEFAULT;

/** Resolve any key to its theme-aware color. */
export function entityTypeColor(key: string | null | undefined): string {
  if (!key) return FALLBACK_DEFAULT;
  const varName = ENTITY_VAR[key] ?? ASSET_VAR[key];
  const fallback = ENTITY_FALLBACK[key] ?? ASSET_FALLBACK[key] ?? FALLBACK_DEFAULT;
  return varName ? cssProp(varName, fallback) : fallback;
}

// ── MapLibre paint expressions (need literal hex strings) ─────────────────

/** Build a ``match`` expression colored by ``asset_class`` or ``entity_type``.
 *  Uses the FALLBACK hexes because MapLibre paint properties cannot consume CSS
 *  custom properties at runtime — the expression must resolve to a literal. */
export function entityTypeColorExpression(
  property: 'asset_class' | 'entity_type' | string = 'assetClass',
): unknown[] {
  const palette = property === 'entity_type' ? ENTITY_FALLBACK : ASSET_FALLBACK;
  const expr: unknown[] = ['match', ['get', property]];
  for (const [key, color] of Object.entries(palette)) {
    expr.push(key, color);
  }
  expr.push(FALLBACK_DEFAULT);
  return expr;
}

/** Build a ``case`` expression: entity_type first, then asset_class fallback,
 *  then neutral. Uses FALLBACK hexes for MapLibre compatibility. */
export function landColorExpression(): unknown[] {
  const expr: unknown[] = ['case'];
  for (const [key, color] of Object.entries(ENTITY_FALLBACK)) {
    expr.push(['==', ['get', 'entityType'], key], color);
  }
  for (const [key, color] of Object.entries(ASSET_FALLBACK)) {
    expr.push(['==', ['get', 'assetClass'], key], color);
  }
  expr.push(FALLBACK_DEFAULT);
  return expr;
}
