'use client';

/**
 * Platform · Phase 5 Slice 3.1 — Chip
 *
 * Collapses: readiness chips, layer toggles, filter chips, suggested-question chips.
 * Variants: neutral · proceed · halt · conditional · info · brand
 */
import { forwardRef, type ButtonHTMLAttributes, type ReactNode } from 'react';
import { cva, type VariantProps } from 'class-variance-authority';
import { cn } from '@/lib/utils';

const chipVariants = cva(
  [
    'inline-flex items-center gap-1.5',
    'border font-medium select-none',
    'transition-colors duration-micro ease-out-expo',
    'focus-visible:outline-none focus-visible:shadow-focus-green',
    'disabled:opacity-40 disabled:cursor-not-allowed',
  ],
  {
    variants: {
      variant: {
        neutral:
          'bg-surface-sheet border-border-subtle text-text-secondary',
        proceed:
          'bg-signal-proceed-soft border-brand-green-300 text-brand-green-700',
        halt:
          'bg-signal-halt-soft border-signal-halt/30 text-signal-halt',
        conditional:
          'bg-signal-conditional-soft border-signal-conditional/40 text-stone-900',
        info:
          'bg-signal-info-soft border-signal-info/30 text-signal-info',
        brand:
          'bg-brand-green-100 border-brand-green-300 text-brand-green-700',
      },
      size: {
        sm: 'h-6 rounded-sm px-2 text-caption-sm',
        md: 'h-7 rounded-md px-2.5 text-caption-sm',
        lg: 'h-8 rounded-md px-3 text-body-sm',
      },
      selected: {
        true: '',
        false: '',
      },
    },
    compoundVariants: [
      {
        variant: 'neutral',
        selected: true,
        className: 'bg-brand-green-100 border-brand-green-300 text-brand-green-700',
      },
    ],
    defaultVariants: {
      variant: 'neutral',
      size: 'md',
      selected: false,
    },
  },
);

export interface ChipProps
  extends Omit<ButtonHTMLAttributes<HTMLButtonElement>, 'prefix'>,
    VariantProps<typeof chipVariants> {
  prefix?: ReactNode;
  suffix?: ReactNode;
  /** When true, renders as a `<button>` with keyboard activation; otherwise `<span>`. */
  interactive?: boolean;
}

export const Chip = forwardRef<HTMLElement, ChipProps>(function Chip(
  {
    className,
    variant,
    size,
    selected,
    prefix,
    suffix,
    interactive = false,
    children,
    ...props
  },
  ref,
) {
  const cls = cn(chipVariants({ variant, size, selected }), className);
  const content = (
    <>
      {prefix ? <span className="inline-flex shrink-0">{prefix}</span> : null}
      <span>{children}</span>
      {suffix ? <span className="inline-flex shrink-0">{suffix}</span> : null}
    </>
  );

  if (interactive) {
    return (
      <button
        ref={ref as React.RefObject<HTMLButtonElement>}
        type="button"
        aria-pressed={selected ? true : undefined}
        className={cls}
        {...props}
      >
        {content}
      </button>
    );
  }
  return (
    <span ref={ref as React.RefObject<HTMLSpanElement>} className={cls}>
      {content}
    </span>
  );
});

export { chipVariants };
