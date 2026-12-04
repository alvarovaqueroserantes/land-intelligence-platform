'use client';

/**
 * InteractiveArtifact — inline controls that regenerate an artifact in place
 * (Phase 5 generative UI).
 *
 * When an artifact carries a refreshable-tool provenance (`{tool, params}` for
 * one of `ARTIFACT_TOOLS` — e.g. `chart_kg_distribution`, `entities_map`,
 * `kg_subgraph`), this wraps the rendered card with a small control row: a
 * dimension dropdown, or country / asset-class filters. Changing a control calls
 * `POST /api/v1/assistant/artifact` and swaps the artifact in place (with a
 * quiet loading state). Without provenance it renders the card as-is (no
 * controls) — degrading gracefully when the backend omits the hint.
 *
 * The card body itself is rendered by the parent via `renderArtifact` so this
 * stays decoupled from the renderer switch (no circular import).
 */
import { useCallback, useState, type ReactNode } from 'react';
import { Loader2 } from 'lucide-react';
import {
  ARTIFACT_TOOLS,
  generateArtifact,
  type ArtifactControl,
  type ArtifactProvenance,
} from '@/lib/api/agentArtifact';
import type { AssistantArtifact } from '@/lib/api/assistant';
import { SWARM_COUNTRY_GROUPS } from '@/lib/swarm/countries';
import { ASSET_CLASSES } from '@/lib/swarm/actionSpecs';
import { cn } from '@/lib/utils';

const ANY = '__any__';

function ControlSelect({
  control,
  value,
  onChange,
  disabled,
}: {
  control: Extract<ArtifactControl, { kind: 'select' }>;
  value: string;
  onChange: (next: string) => void;
  disabled: boolean;
}) {
  const id = `artifact-ctl-${control.param}`;
  return (
    <label htmlFor={id} className="inline-flex items-center gap-1.5 text-caption-xs text-text-muted">
      {control.label}
      <select
        id={id}
        value={value}
        disabled={disabled}
        onChange={(e) => onChange(e.target.value)}
        className="h-7 rounded-sm border border-border-subtle bg-surface-sheet px-2 text-caption-sm text-text-primary transition-colors duration-micro focus-visible:border-border-focus focus-visible:outline-none focus-visible:shadow-focus-green disabled:opacity-40"
      >
        {control.options.map((opt) => (
          <option key={opt.value} value={opt.value}>
            {opt.label}
          </option>
        ))}
      </select>
    </label>
  );
}

function FilterSelect({
  param,
  label,
  value,
  options,
  onChange,
  disabled,
}: {
  param: string;
  label: string;
  value: string;
  options: ReadonlyArray<{ value: string; label: string }>;
  onChange: (next: string) => void;
  disabled: boolean;
}) {
  const id = `artifact-flt-${param}`;
  return (
    <label htmlFor={id} className="inline-flex items-center gap-1.5 text-caption-xs text-text-muted">
      {label}
      <select
        id={id}
        value={value}
        disabled={disabled}
        onChange={(e) => onChange(e.target.value)}
        className="h-7 rounded-sm border border-border-subtle bg-surface-sheet px-2 text-caption-sm text-text-primary transition-colors duration-micro focus-visible:border-border-focus focus-visible:outline-none focus-visible:shadow-focus-green disabled:opacity-40"
      >
        <option value={ANY}>Any</option>
        {options.map((opt) => (
          <option key={opt.value} value={opt.value}>
            {opt.label}
          </option>
        ))}
      </select>
    </label>
  );
}

const COUNTRY_OPTIONS = SWARM_COUNTRY_GROUPS.flatMap((g) =>
  g.countries.map((c) => ({ value: c.code, label: c.name })),
);
const ASSET_CLASS_OPTIONS = ASSET_CLASSES.map((c) => ({ value: c, label: c.replace(/_/g, ' ') }));

export interface InteractiveArtifactProps {
  artifact: AssistantArtifact;
  provenance: ArtifactProvenance | null;
  renderArtifact: (artifact: AssistantArtifact) => ReactNode;
}

export function InteractiveArtifact({
  artifact,
  provenance,
  renderArtifact,
}: InteractiveArtifactProps) {
  const spec = provenance ? ARTIFACT_TOOLS[provenance.tool] : undefined;

  const [current, setCurrent] = useState<AssistantArtifact>(artifact);
  const [params, setParams] = useState<Record<string, unknown>>(provenance?.params ?? {});
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const refresh = useCallback(
    async (nextParams: Record<string, unknown>) => {
      if (!provenance) return;
      setLoading(true);
      setError(null);
      try {
        const result = await generateArtifact(provenance.tool, nextParams);
        if (result.ok && result.artifact) {
          setCurrent(result.artifact);
        } else {
          setError(result.error ?? 'Could not refresh this view.');
        }
      } catch (err) {
        setError(err instanceof Error ? err.message : 'Could not refresh this view.');
      } finally {
        setLoading(false);
      }
    },
    [provenance],
  );

  const onParam = useCallback(
    (param: string, raw: string) => {
      // `Any` clears the filter so the tool returns the unfiltered view.
      const next = { ...params };
      if (raw === ANY) delete next[param];
      else next[param] = raw;
      setParams(next);
      void refresh(next);
    },
    [params, refresh],
  );

  // No provenance / no controls → render the card untouched (graceful degrade).
  if (!provenance || !spec || spec.controls.length === 0) {
    return <>{renderArtifact(current)}</>;
  }

  const currentValue = (param: string): string => {
    const v = params[param];
    return typeof v === 'string' && v.length > 0 ? v : ANY;
  };

  return (
    <div>
      <div className={cn('mb-1.5 flex flex-wrap items-center gap-3', loading ? 'opacity-80' : '')}>
        {spec.controls.map((control) => {
          if (control.kind === 'select') {
            return (
              <ControlSelect
                key={control.param}
                control={control}
                value={
                  typeof params[control.param] === 'string'
                    ? (params[control.param] as string)
                    : control.options[0]?.value ?? ''
                }
                onChange={(next) => onParam(control.param, next)}
                disabled={loading}
              />
            );
          }
          const options = control.kind === 'country' ? COUNTRY_OPTIONS : ASSET_CLASS_OPTIONS;
          return (
            <FilterSelect
              key={control.param}
              param={control.param}
              label={control.label}
              value={currentValue(control.param)}
              options={options}
              onChange={(next) => onParam(control.param, next)}
              disabled={loading}
            />
          );
        })}
        {loading ? (
          <span className="inline-flex items-center gap-1 text-caption-xs text-text-muted" aria-live="polite">
            <Loader2 size={11} strokeWidth={1.75} aria-hidden="true" className="motion-safe:animate-spin" />
            Updating…
          </span>
        ) : null}
      </div>
      {error ? (
        <p role="alert" className="mb-1.5 text-caption-xs text-signal-halt">
          {error}
        </p>
      ) : null}
      {renderArtifact(current)}
    </div>
  );
}
