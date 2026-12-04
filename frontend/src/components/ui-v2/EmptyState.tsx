'use client';

/**
 * Platform · Phase 5 Slice 3.3 — EmptyState
 * Single primitive backing the 6 canonical empty states from Phase 3 §B.3.
 * Voice: declarative, verb-led, no apology.
 */
import type { ReactNode } from 'react';
import { cn } from '@/lib/utils';

export interface EmptyStateProps {
  /** Lucide icon or custom SVG, rendered at ~48px. */
  icon?: ReactNode;
  /** display-xs */
  title: ReactNode;
  /** body-md text-muted */
  description?: ReactNode;
  /** Optional CTAs. Render Button primitives. */
  actions?: ReactNode;
  /** Tone hint — drives a subtle background tint. */
  tone?: 'neutral' | 'info' | 'warning' | 'error';
  className?: string;
}

const toneStyles: Record<NonNullable<EmptyStateProps['tone']>, string> = {
  neutral: 'bg-surface-sheet',
  info:    'bg-signal-info-soft/40',
  warning: 'bg-signal-conditional-soft/40',
  error:   'bg-signal-halt-soft/40',
};

export function EmptyState({
  icon,
  title,
  description,
  actions,
  tone = 'neutral',
  className,
}: EmptyStateProps) {
  return (
    <div
      className={cn(
        'flex flex-col items-center justify-center gap-3 rounded-lg border border-dashed border-border-subtle px-6 py-12 text-center',
        toneStyles[tone],
        className,
      )}
    >
      {icon ? (
        <span className="text-text-muted" aria-hidden="true">
          {icon}
        </span>
      ) : null}
      <div className="max-w-md space-y-1.5">
        <h3 className="font-display text-display-xs text-text-primary">{title}</h3>
        {description ? <p className="text-body-md text-text-muted">{description}</p> : null}
      </div>
      {actions ? <div className="mt-2 flex items-center gap-2">{actions}</div> : null}
    </div>
  );
}
