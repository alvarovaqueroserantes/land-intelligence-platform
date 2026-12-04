'use client';

/**
 * GraphControlRail — the floating "different assumptions" rail for the Graph
 * tab. Extracted from `SwarmGraphPanel` so the panel stays a thin orchestrator.
 *
 * It owns no data fetching: every knob is a controlled prop driven by the panel.
 * The **Group by** segmented switch (Country · Region · Asset class · Entity
 * type) sits on top of the filters, all preserved verbatim: asset-class chips
 * (which double as the node-color legend), country chips, predicate toggles,
 * min-confidence, grown-since-run, and the node cap. The entity-type + relation
 * legend lives at the bottom via `GraphLegend`.
 */
import { Filter, RefreshCcw, Spline, X } from 'lucide-react';
import { Card } from '@/components/ui-v2/Card';
import { Chip } from '@/components/ui-v2/Chip';
import { IconButton } from '@/components/ui-v2/IconButton';
import { KG_PREDICATES, KG_PREDICATE_LABEL } from '@/lib/api/kg';
import { entityTypeColor } from '@/lib/swarm/entityTypeColors';
import {
  GROUP_DIMENSIONS,
  GROUP_DIMENSION_LABEL,
  type GroupDimension,
} from '@/lib/swarm/kgGraphModel';
import { PREDICATE_COLOR } from '@/lib/swarm/predicates';
import { cn } from '@/lib/utils';
import { GraphLegend } from './GraphLegend';

function fmtScore(v: number): string {
  return `${Math.round(v * 100)}%`;
}

function fmtInt(v: number): string {
  return v.toLocaleString('en-US');
}

export interface GraphControlRailProps {
  /** Group-by dimension (drives clustering + hull territories). */
  groupBy: GroupDimension;
  onGroupByChange: (dim: GroupDimension) => void;

  /** "Connect groups" hub overlay — anchor each territory on a synthetic hub. */
  connectGroups: boolean;
  onToggleConnectGroups: () => void;

  // --- existing filter knobs (unchanged behavior) -------------------------
  assetClass: string;
  onToggleAssetClass: (f: string) => void;
  assetClassOpts: string[];

  country: string;
  onToggleCountry: (c: string) => void;
  countryOpts: string[];

  predicates: string[];
  onTogglePredicate: (p: string) => void;

  minConfidence: number;
  onMinConfidenceChange: (v: number) => void;

  sinceRun: string;
  onSinceRunChange: (v: string) => void;
  runOpts: string[];

  limit: number;
  onLimitChange: (v: number) => void;
  limitOptions: readonly number[];

  hasFilters: boolean;
  onClearFilters: () => void;
  onRefresh: () => void;
  loading: boolean;
}

export function GraphControlRail({
  groupBy,
  onGroupByChange,
  connectGroups,
  onToggleConnectGroups,
  assetClass,
  onToggleAssetClass,
  assetClassOpts,
  country,
  onToggleCountry,
  countryOpts,
  predicates,
  onTogglePredicate,
  minConfidence,
  onMinConfidenceChange,
  sinceRun,
  onSinceRunChange,
  runOpts,
  limit,
  onLimitChange,
  limitOptions,
  hasFilters,
  onClearFilters,
  onRefresh,
  loading,
}: GraphControlRailProps) {
  return (
    <Card
      variant="floating"
      padding="sm"
      className="absolute left-3 top-3 z-chrome w-[260px] max-h-[calc(100%-24px)] space-y-3 overflow-y-auto"
    >
      <div className="flex items-center justify-between gap-2">
        <span className="inline-flex items-center gap-1.5 text-caption-sm font-medium text-text-secondary">
          <Filter size={14} strokeWidth={1.5} aria-hidden="true" />
          Assumptions
        </span>
        <div className="flex items-center gap-1">
          {hasFilters ? (
            <Chip
              interactive
              variant="neutral"
              size="sm"
              suffix={<X size={12} strokeWidth={1.5} />}
              onClick={onClearFilters}
            >
              Clear
            </Chip>
          ) : null}
          <IconButton
            aria-label="Refresh graph"
            variant="ghost"
            size="sm"
            tooltip="Refresh"
            onClick={onRefresh}
          >
            <RefreshCcw
              size={14}
              strokeWidth={1.5}
              className={loading ? 'motion-safe:animate-spin' : ''}
            />
          </IconButton>
        </div>
      </div>

      {/* Group by — segmented control (clusters + hull territories). */}
      <div>
        <p className="mb-1.5 text-caption-xs font-medium uppercase tracking-[0.14em] text-text-muted">
          Group by
        </p>
        <div
          role="radiogroup"
          aria-label="Group nodes by"
          className="grid grid-cols-2 gap-1 rounded-md border border-border-subtle bg-surface-sheet p-0.5"
        >
          {GROUP_DIMENSIONS.map((dim) => {
            const active = groupBy === dim;
            return (
              <button
                key={dim}
                type="button"
                role="radio"
                aria-checked={active}
                onClick={() => onGroupByChange(dim)}
                className={cn(
                  'rounded-[5px] px-2 py-1 text-caption-sm font-medium transition-colors duration-micro',
                  'focus-visible:outline-none focus-visible:shadow-focus-green',
                  active
                    ? 'bg-brand-green-700 text-white shadow-sm'
                    : 'text-text-secondary hover:bg-brand-green-100/60 hover:text-text-primary',
                )}
              >
                {GROUP_DIMENSION_LABEL[dim]}
              </button>
            );
          })}
        </div>

        {/* Connect groups — anchor each territory on a synthetic hub. */}
        <button
          type="button"
          role="switch"
          aria-checked={connectGroups}
          onClick={onToggleConnectGroups}
          className={cn(
            'mt-2 flex w-full items-center justify-between gap-2 rounded-md border px-2 py-1.5 text-left transition-colors duration-micro',
            'focus-visible:outline-none focus-visible:shadow-focus-green',
            connectGroups
              ? 'border-brand-green-300 bg-brand-green-100/60'
              : 'border-border-subtle bg-surface-sheet hover:bg-stone-100',
          )}
        >
          <span className="flex items-center gap-1.5">
            <Spline
              size={13}
              strokeWidth={1.5}
              aria-hidden="true"
              className={connectGroups ? 'text-brand-green-700' : 'text-text-muted'}
            />
            <span
              className={cn(
                'text-caption-sm font-medium',
                connectGroups ? 'text-text-primary' : 'text-text-secondary',
              )}
            >
              Connect groups
            </span>
          </span>
          <span
            aria-hidden="true"
            className={cn(
              'relative inline-flex h-4 w-7 shrink-0 items-center rounded-full transition-colors duration-micro',
              connectGroups ? 'bg-brand-green-700' : 'bg-stone-300',
            )}
          >
            <span
              className={cn(
                'inline-block h-3 w-3 transform rounded-full bg-white shadow-sm transition-transform duration-micro',
                connectGroups ? 'translate-x-3.5' : 'translate-x-0.5',
              )}
            />
          </span>
        </button>
        <p className="mt-1 text-caption-xs text-text-muted">
          Synthetic UI-only anchors that connect territories — display only, not stored in the KG.
        </p>
      </div>

      {/* Asset-class chips — these double as the node color legend. */}
      <div>
        <p className="mb-1.5 text-caption-xs font-medium uppercase tracking-[0.14em] text-text-muted">
          Asset class · legend
        </p>
        <div className="flex flex-wrap gap-1.5">
          {assetClassOpts.length === 0 ? (
            <span className="text-caption-xs text-text-muted">No asset classes yet</span>
          ) : (
            assetClassOpts.map((f) => (
              <Chip
                key={f}
                interactive
                size="sm"
                selected={assetClass === f}
                onClick={() => onToggleAssetClass(f)}
                prefix={
                  <span
                    aria-hidden="true"
                    className="inline-block h-2 w-2 rounded-full"
                    style={{ backgroundColor: entityTypeColor(f) }}
                  />
                }
              >
                {f}
              </Chip>
            ))
          )}
        </div>
      </div>

      {/* Country chips */}
      {countryOpts.length > 0 ? (
        <div>
          <p className="mb-1.5 text-caption-xs font-medium uppercase tracking-[0.14em] text-text-muted">
            Country
          </p>
          <div className="flex flex-wrap gap-1.5">
            {countryOpts.map((c) => (
              <Chip
                key={c}
                interactive
                size="sm"
                selected={country === c}
                onClick={() => onToggleCountry(c)}
              >
                {c}
              </Chip>
            ))}
          </div>
        </div>
      ) : null}

      {/* Predicate toggles (edge relations) */}
      <div>
        <p className="mb-1.5 text-caption-xs font-medium uppercase tracking-[0.14em] text-text-muted">
          Relations
        </p>
        <div className="flex flex-col gap-1.5">
          {KG_PREDICATES.map((p) => {
            // Empty selection = all relations shown; treat that as "all on".
            const active = predicates.length === 0 || predicates.includes(p);
            return (
              <button
                key={p}
                type="button"
                aria-pressed={active}
                onClick={() => onTogglePredicate(p)}
                className={cn(
                  'flex items-center gap-2 rounded-md border px-2 py-1 text-left text-caption-sm transition-colors duration-micro',
                  'focus-visible:outline-none focus-visible:shadow-focus-green',
                  active
                    ? 'border-brand-green-300 bg-brand-green-100/60 text-text-primary'
                    : 'border-border-subtle bg-surface-sheet text-text-muted',
                )}
              >
                <span
                  aria-hidden="true"
                  className="inline-block h-2 w-3 shrink-0 rounded-full"
                  style={{ backgroundColor: PREDICATE_COLOR[p], opacity: active ? 1 : 0.35 }}
                />
                <span className="truncate">{KG_PREDICATE_LABEL[p] ?? p}</span>
              </button>
            );
          })}
        </div>
      </div>

      {/* Min-confidence slider */}
      <div>
        <label
          htmlFor="kg-min-confidence"
          className="mb-1 flex items-center justify-between text-caption-xs font-medium uppercase tracking-[0.14em] text-text-muted"
        >
          Min confidence
          <span className="tabular-nums-strict text-text-secondary">{fmtScore(minConfidence)}</span>
        </label>
        <input
          id="kg-min-confidence"
          type="range"
          min={0}
          max={1}
          step={0.05}
          value={minConfidence}
          onChange={(e) => onMinConfidenceChange(Number(e.target.value))}
          className="h-1.5 w-full cursor-pointer accent-brand-green-700"
        />
      </div>

      {/* Grown-since-run selector */}
      {runOpts.length > 0 ? (
        <div>
          <label
            htmlFor="kg-since-run"
            className="mb-1 block text-caption-xs font-medium uppercase tracking-[0.14em] text-text-muted"
          >
            Grown since run
          </label>
          <select
            id="kg-since-run"
            value={sinceRun}
            onChange={(e) => onSinceRunChange(e.target.value)}
            className="h-8 w-full rounded-md border border-border-strong bg-surface-sheet px-2 text-body-sm text-text-primary focus-visible:outline-none focus-visible:shadow-focus-green"
          >
            <option value="">All of history</option>
            {runOpts.map((r) => (
              <option key={r} value={r}>
                {r}
              </option>
            ))}
          </select>
        </div>
      ) : null}

      {/* Node-count cap */}
      <div>
        <label
          htmlFor="kg-limit"
          className="mb-1 block text-caption-xs font-medium uppercase tracking-[0.14em] text-text-muted"
        >
          Node cap
        </label>
        <select
          id="kg-limit"
          value={limit}
          onChange={(e) => onLimitChange(Number(e.target.value))}
          className="h-8 w-full rounded-md border border-border-strong bg-surface-sheet px-2 text-body-sm text-text-primary focus-visible:outline-none focus-visible:shadow-focus-green"
        >
          {limitOptions.map((n) => (
            <option key={n} value={n}>
              {fmtInt(n)} nodes
            </option>
          ))}
        </select>
      </div>

      {/* Edge-color legend (predicates). */}
      <div className="border-t border-border-subtle pt-2">
        <GraphLegend />
      </div>
    </Card>
  );
}
