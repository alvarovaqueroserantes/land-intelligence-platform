'use client';

/**
 * Platform · Phase 5 Slice 3.1 — StatusPill
 *
 * One component, nine variants. Powers:
 *   - verdict pills (proceed/halt/conditional)
 *   - run status pills (active/complete/failed)
 *   - provider-readiness pills (ready/warming/down)
 *
 * Always `radius-full`. Tabular numerals on numeric content.
 */
import { forwardRef, type HTMLAttributes, type ReactNode } from 'react';
import { cva, type VariantProps } from 'class-variance-authority';
import { cn } from '@/lib/utils';

const statusPillVariants = cva(
  [
    'inline-flex items-center gap-1.5 rounded-full',
    'font-medium select-none whitespace-nowrap',
    'tabular-nums-strict',
  ],
  {
    variants: {
      variant: {
        'verdict-proceed': 'bg-brand-gradient text-text-inverse',
        'verdict-halt': 'bg-signal-halt text-text-inverse',
        'verdict-conditional':
          'bg-signal-conditional text-brand-ink',
        'run-active':
          'bg-overlay-pill text-text-inverse',
        'run-complete':
          'bg-overlay-pill text-text-inverse',
        'run-failed':
          'bg-overlay-pill text-text-inverse',
        'provider-ready':
          'bg-signal-proceed-soft text-brand-green-700 border border-brand-green-300',
        'provider-warming':
          'bg-signal-conditional-soft text-stone-900 border border-signal-conditional/40',
        'provider-down':
          'bg-signal-halt-soft text-signal-halt border border-signal-halt/30',
      },
      size: {
        sm: 'h-5 px-2 text-caption-xs',
        md: 'h-6 px-2.5 text-caption-sm',
        lg: 'h-8 px-3.5 text-body-sm',
      },
    },
    defaultVariants: {
      size: 'md',
    },
  },
);

const dotColor: Record<NonNullable<VariantProps<typeof statusPillVariants>['variant']>, string> = {
  'verdict-proceed':     'bg-white',
  'verdict-halt':        'bg-white',
  'verdict-conditional': 'bg-brand-ink',
  'run-active':          'bg-brand-green-300 animate-pulse',
  'run-complete':        'bg-brand-green-500',
  'run-failed':          'bg-signal-halt',
  'provider-ready':      'bg-brand-green-500',
  'provider-warming':    'bg-signal-conditional',
  'provider-down':       'bg-signal-halt',
};

export interface StatusPillProps
  extends Omit<HTMLAttributes<HTMLSpanElement>, 'prefix'>,
    VariantProps<typeof statusPillVariants> {
  /** Required: the kind of status. */
  variant: NonNullable<VariantProps<typeof statusPillVariants>['variant']>;
  /** Show the leading status dot. Default true. */
  dot?: boolean;
  /** Optional prefix node (e.g. an icon). */
  prefix?: ReactNode;
}

export const StatusPill = forwardRef<HTMLSpanElement, StatusPillProps>(function StatusPill(
  { className, variant, size, dot = true, prefix, children, ...props },
  ref,
) {
  return (
    <span
      ref={ref}
      className={cn(statusPillVariants({ variant, size }), className)}
      {...props}
    >
      {prefix}
      {dot && !prefix ? (
        <span
          aria-hidden="true"
          className={cn('h-1.5 w-1.5 rounded-full', dotColor[variant])}
        />
      ) : null}
      <span>{children}</span>
    </span>
  );
});

export { statusPillVariants };
