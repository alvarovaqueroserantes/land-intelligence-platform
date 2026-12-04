'use client';

/**
 * Platform · Phase 5 Slice 3.1 — IconButton
 * Square button for icon-only contexts (close, expand, dropdown).
 * Requires `aria-label`. Optionally wraps in a Tooltip.
 */
import { forwardRef, type ButtonHTMLAttributes, type ReactNode } from 'react';
import { cva, type VariantProps } from 'class-variance-authority';
import * as Tooltip from '@radix-ui/react-tooltip';
import { cn } from '@/lib/utils';

const iconButtonVariants = cva(
  [
    'inline-flex items-center justify-center',
    'transition-colors duration-micro ease-out-expo',
    'focus-visible:outline-none focus-visible:shadow-focus-green',
    'disabled:opacity-40 disabled:cursor-not-allowed',
    'active:scale-[0.95]',
  ],
  {
    variants: {
      variant: {
        ghost: 'bg-transparent text-text-primary hover:bg-stone-100',
        tonal: 'bg-brand-green-100 text-brand-green-700 hover:bg-brand-green-300/60',
        floating:
          'bg-overlay-card text-text-primary shadow-float backdrop-blur-md hover:bg-stone-100',
      },
      size: {
        sm: 'h-7 w-7 rounded-sm',
        md: 'h-8 w-8 rounded-md',
        lg: 'h-10 w-10 rounded-md',
      },
    },
    defaultVariants: {
      variant: 'ghost',
      size: 'md',
    },
  },
);

export interface IconButtonProps
  extends ButtonHTMLAttributes<HTMLButtonElement>,
    VariantProps<typeof iconButtonVariants> {
  /** Required for screen-reader access. */
  'aria-label': string;
  /** Optional tooltip auto-mounted on hover/focus. */
  tooltip?: ReactNode;
  /** Tooltip side. */
  tooltipSide?: 'top' | 'right' | 'bottom' | 'left';
}

export const IconButton = forwardRef<HTMLButtonElement, IconButtonProps>(function IconButton(
  { className, variant, size, tooltip, tooltipSide = 'top', children, ...props },
  ref,
) {
  const button = (
    <button
      ref={ref}
      type="button"
      className={cn(iconButtonVariants({ variant, size }), className)}
      {...props}
    >
      {children}
    </button>
  );

  if (!tooltip) return button;

  return (
    <Tooltip.Root>
      <Tooltip.Trigger asChild>{button}</Tooltip.Trigger>
      <Tooltip.Portal>
        <Tooltip.Content
          side={tooltipSide}
          sideOffset={8}
          className="z-toast rounded-sm bg-brand-ink px-2 py-1 text-caption-sm font-medium text-text-inverse shadow-float"
        >
          {tooltip}
          <Tooltip.Arrow className="fill-brand-ink" />
        </Tooltip.Content>
      </Tooltip.Portal>
    </Tooltip.Root>
  );
});

export { iconButtonVariants };
