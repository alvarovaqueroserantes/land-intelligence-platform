'use client';

/**
 * Agent Console — discovery-stage selector.
 *
 * Only meaningful for discovery-stage definitions; the backend validates the
 * value is one of `_STAGES`. Commits immediately on change via `onChange(stage)`.
 */
import { Layers } from 'lucide-react';
import { cn } from '@/lib/utils';

export function StageSelect({
  value,
  stages,
  saving,
  onChange,
}: {
  value: string | null;
  stages: string[];
  saving?: boolean;
  onChange: (stage: string) => void;
}) {
  if (stages.length === 0) return null;
  return (
    <div className="flex flex-wrap items-center gap-2">
      <label className="inline-flex items-center gap-1 text-caption-xs font-medium text-text-muted">
        <Layers size={12} strokeWidth={1.75} aria-hidden="true" />
        Stage
      </label>
      <select
        value={value ?? ''}
        disabled={saving}
        onChange={(e) => onChange(e.target.value)}
        className={cn(
          'h-7 rounded-md border border-border-strong bg-surface-canvas px-2 text-caption-sm text-text-primary',
          'transition-colors duration-micro focus-visible:border-border-focus focus-visible:outline-none focus-visible:shadow-focus-green disabled:opacity-60',
        )}
      >
        {value == null || value === '' ? <option value="">—</option> : null}
        {stages.map((s) => (
          <option key={s} value={s}>
            {s}
          </option>
        ))}
      </select>
    </div>
  );
}
