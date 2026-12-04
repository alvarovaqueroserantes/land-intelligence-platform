'use client';

/**
 * Platform · Phase 5 Slice 3.1 — Button
 *
 * Collapses 7+ ad-hoc button treatments across legacy pages.
 * Variants: primary · secondary · ghost · tonal · destructive
 * Sizes:    xs · sm · md · lg
 */
import { forwardRef, type ButtonHTMLAttributes, type ReactNode } from 'react';
import { cva, type VariantProps } from 'class-variance-authority';
import { Slot, Slottable } from '@radix-ui/react-slot';
import { cn } from '@/lib/utils';

const buttonVariants = cva(
  [
    'inline-flex items-center justify-center gap-2',
    'font-medium select-none whitespace-nowrap',
    'transition-colors duration-micro ease-out-expo',
    'focus-visible:outline-none focus-visible:shadow-focus-green',
    'disabled:opacity-40 disabled:cursor-not-allowed disabled:pointer-events-none',
    'active:scale-[0.98]',
  ],
  {
    variants: {
      variant: {
        primary:
          'bg-brand-green-500 text-text-inverse hover:bg-brand-green-600 active:bg-brand-green-700',
        secondary:
          'bg-surface-sheet text-text-primary border border-border-strong hover:bg-stone-100',
        ghost:
          'bg-transparent text-text-primary hover:bg-stone-100',
        tonal:
          'bg-brand-green-100 text-brand-green-700 hover:bg-brand-green-300/60',
        destructive:
          'bg-signal-halt text-text-inverse hover:opacity-90 active:opacity-80',
      },
      size: {
        xs: 'h-6 rounded-sm px-2 text-caption-sm',
        sm: 'h-8 rounded-md px-3 text-body-sm',
        md: 'h-10 rounded-md px-4 text-body-md',
        lg: 'h-12 rounded-md px-5 text-body-lg',
      },
      fullWidth: {
        true: 'w-full',
        false: '',
      },
    },
    defaultVariants: {
      variant: 'primary',
      size: 'md',
      fullWidth: false,
    },
  },
);

export interface ButtonProps
  extends ButtonHTMLAttributes<HTMLButtonElement>,
    VariantProps<typeof buttonVariants> {
  /** Render as a `<Slot>` for composition (e.g. wrapping a Next.js `<Link>`). */
  asChild?: boolean;
  /** Icon node positioned before the label. */
  iconLeft?: ReactNode;
  /** Icon node positioned after the label. */
  iconRight?: ReactNode;
  /** Replaces children with a spinner while keeping width stable. */
  loading?: boolean;
}

export const Button = forwardRef<HTMLButtonElement, ButtonProps>(function Button(
  {
    className,
    variant,
    size,
    fullWidth,
    asChild = false,
    iconLeft,
    iconRight,
    loading = false,
    disabled,
    children,
    ...props
  },
  ref,
) {
  const Comp = asChild ? Slot : 'button';
  return (
    <Comp
      ref={ref}
      className={cn(buttonVariants({ variant, size, fullWidth }), className)}
      aria-busy={loading || undefined}
      disabled={disabled || loading}
      {...props}
    >
      {loading ? (
        <span
          aria-hidden="true"
          className="inline-block h-4 w-4 animate-spin rounded-full border-2 border-current border-r-transparent"
        />
      ) : (
        // Icons + `<Slottable>` as direct children (no wrapping Fragment) so
        // Radix `Slot` merges props onto the real element, not a Fragment.
        [
          iconLeft ? (
            <span key="il" className="-ml-0.5 inline-flex">
              {iconLeft}
            </span>
          ) : null,
          <Slottable key="ch">{children}</Slottable>,
          iconRight ? (
            <span key="ir" className="-mr-0.5 inline-flex">
              {iconRight}
            </span>
          ) : null,
        ]
      )}
    </Comp>
  );
});

export { buttonVariants };
