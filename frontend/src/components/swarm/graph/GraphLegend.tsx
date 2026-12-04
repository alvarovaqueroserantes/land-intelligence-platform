'use client';

/**
 * GraphLegend — the read-only key for the Graph tab. Two blocks:
 *   1. **Entity types** — the five land KG node kinds (parcel · catalyst ·
 *      zoning_district · company/owner · region) in their brand colors, so the
 *      node fills are decodable at a glance.
 *   2. **Relations** — the seven land edge predicates (OWNS / LISTED_BY /
 *      ANCHORED_BY / NEAR / WITHIN / ADJACENT_TO / REZONING_CANDIDATE_OF) in
 *      their flowing-edge colors.
 * Asset-class node colors remain legible via the interactive asset-class chips
 * in the control rail (which double as that legend).
 */
import { ENTITY_TYPE_COLOR } from '@/lib/swarm/entityTypeColors';
import { PREDICATE_ORDER, predicateColor, predicateLabel } from '@/lib/swarm/predicates';
import { cn } from '@/lib/utils';

export interface GraphLegendProps {
  className?: string;
}

/** Display-ordered land KG entity types + their human labels. */
const ENTITY_TYPE_LEGEND: ReadonlyArray<{ key: string; label: string }> = [
  { key: 'parcel', label: 'Plot' },
  { key: 'catalyst', label: 'Catalyst' },
  { key: 'zoning_district', label: 'Zoning district' },
  { key: 'company', label: 'Owner' },
  { key: 'region', label: 'Region' },
];

export function GraphLegend({ className }: GraphLegendProps) {
  return (
    <div className={cn('space-y-2.5', className)}>
      <div className="space-y-1">
        <p className="text-caption-xs font-medium uppercase tracking-[0.14em] text-text-muted">
          Entity types
        </p>
        <ul className="space-y-1">
          {ENTITY_TYPE_LEGEND.map((e) => (
            <li key={e.key} className="flex items-center gap-2">
              <span
                aria-hidden="true"
                className="inline-block h-2.5 w-2.5 shrink-0 rounded-full"
                style={{ backgroundColor: ENTITY_TYPE_COLOR[e.key] }}
              />
              <span className="truncate text-caption-xs text-text-secondary">{e.label}</span>
            </li>
          ))}
        </ul>
      </div>

      <div className="space-y-1 border-t border-border-subtle pt-2">
        <p className="text-caption-xs font-medium uppercase tracking-[0.14em] text-text-muted">
          Relations
        </p>
        <ul className="space-y-1">
          {PREDICATE_ORDER.map((p) => (
            <li key={p} className="flex items-center gap-2">
              <span
                aria-hidden="true"
                className="inline-block h-1 w-4 shrink-0 rounded-full"
                style={{ backgroundColor: predicateColor(p) }}
              />
              <span className="truncate text-caption-xs text-text-secondary">{predicateLabel(p)}</span>
            </li>
          ))}
        </ul>
      </div>
    </div>
  );
}
