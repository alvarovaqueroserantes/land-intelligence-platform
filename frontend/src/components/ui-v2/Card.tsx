'use client';

/**
 * Platform · Phase 5 Slice 3.2 — Card
 *
 * Base surface primitive. Three variants: flat (border only), raised
 * (border + tonal lift), interactive (adds hover/focus, becomes clickable).
 */
import {
  forwardRef,
  type HTMLAttributes,
  type ReactNode,
} from 'react';
import { cva, type VariantProps } from 'class-variance-authority';
import { cn } from '@/lib/utils';

const cardVariants = cva(
  'rounded-lg text-text-primary',
  {
    variants: {
      variant: {
        flat:
          'bg-surface-sheet border border-border-subtle',
        raised:
          'bg-surface-elevated border border-border-subtle shadow-float',
        interactive:
          'bg-surface-sheet border border-border-subtle transition-all duration-micro ease-out-expo cursor-pointer ' +
          'hover:border-border-strong hover:shadow-float ' +
          'focus-visible:outline-none focus-visible:shadow-focus-green',
        floating:
          'bg-overlay-card border border-border-subtle shadow-float backdrop-blur-xl',
      },
      padding: {
        none: '',
        sm:  'p-3',
        md:  'p-4',
        lg:  'p-5',
        xl:  'p-6',
      },
    },
    defaultVariants: {
      variant: 'flat',
      padding: 'md',
    },
  },
);

export interface CardProps
  extends HTMLAttributes<HTMLDivElement>,
    VariantProps<typeof cardVariants> {
  as?: 'div' | 'article' | 'section' | 'button' | 'a';
}

export const Card = forwardRef<HTMLDivElement, CardProps>(function Card(
  { className, variant, padding, as = 'div', children, ...props },
  ref,
) {
  const Comp = as as 'div';
  return (
    <Comp
      ref={ref}
      className={cn(cardVariants({ variant, padding }), className)}
      {...props}
    >
      {children}
    </Comp>
  );
});

export function CardHeader({
  children,
  className,
}: {
  children: ReactNode;
  className?: string;
}) {
  return <header className={cn('mb-3 space-y-1', className)}>{children}</header>;
}

export function CardTitle({
  children,
  className,
}: {
  children: ReactNode;
  className?: string;
}) {
  return (
    <h3 className={cn('text-title-sm font-semibold text-text-primary', className)}>
      {children}
    </h3>
  );
}

export function CardKicker({
  children,
  className,
}: {
  children: ReactNode;
  className?: string;
}) {
  return (
    <p
      className={cn(
        'text-caption-xs font-medium uppercase tracking-[0.16em] text-text-muted',
        className,
      )}
    >
      {children}
    </p>
  );
}

export function CardDescription({
  children,
  className,
}: {
  children: ReactNode;
  className?: string;
}) {
  return <p className={cn('text-body-sm text-text-secondary', className)}>{children}</p>;
}

export function CardFooter({
  children,
  className,
}: {
  children: ReactNode;
  className?: string;
}) {
  return (
    <footer className={cn('mt-4 flex items-center gap-2', className)}>{children}</footer>
  );
}

export { cardVariants };
