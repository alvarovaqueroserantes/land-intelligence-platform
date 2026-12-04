'use client';

/**
 * Platform · Phase 5 Slice 3.1 — Input / Field
 * Single source for text/number/select/textarea controls. Adds optional
 * label/description/error/hint chrome with proper ARIA wiring.
 */
import {
  forwardRef,
  useId,
  type InputHTMLAttributes,
  type ReactNode,
} from 'react';
import { cva, type VariantProps } from 'class-variance-authority';
import { cn } from '@/lib/utils';

const inputVariants = cva(
  [
    'w-full rounded-md border bg-surface-sheet text-text-primary',
    'placeholder:text-text-muted',
    'transition-colors duration-micro ease-out-expo',
    'focus-visible:outline-none focus-visible:shadow-focus-green focus-visible:border-border-focus',
    'disabled:opacity-40 disabled:cursor-not-allowed',
  ],
  {
    variants: {
      size: {
        sm: 'h-8 px-2.5 text-body-sm',
        md: 'h-10 px-3 text-body-md',
        lg: 'h-12 px-4 text-body-lg',
      },
      state: {
        default: 'border-border-strong',
        error: 'border-signal-halt bg-signal-halt-soft/40',
      },
    },
    defaultVariants: {
      size: 'md',
      state: 'default',
    },
  },
);

export interface InputProps
  extends Omit<InputHTMLAttributes<HTMLInputElement>, 'size' | 'prefix'>,
    VariantProps<typeof inputVariants> {
  label?: ReactNode;
  description?: ReactNode;
  error?: ReactNode;
  hint?: ReactNode;
  prefix?: ReactNode;
  suffix?: ReactNode;
}

export const Input = forwardRef<HTMLInputElement, InputProps>(function Input(
  {
    className,
    size,
    state,
    label,
    description,
    error,
    hint,
    prefix,
    suffix,
    id: idProp,
    ...props
  },
  ref,
) {
  const generatedId = useId();
  const id = idProp ?? generatedId;
  const descId = `${id}-desc`;
  const errId = `${id}-err`;
  const resolvedState = error ? 'error' : state;

  return (
    <div className="flex flex-col gap-1.5">
      {label ? (
        <label htmlFor={id} className="text-caption-sm font-medium text-text-secondary">
          {label}
        </label>
      ) : null}
      <div className="relative">
        {prefix ? (
          <span
            aria-hidden="true"
            className="pointer-events-none absolute left-3 top-1/2 -translate-y-1/2 text-text-muted"
          >
            {prefix}
          </span>
        ) : null}
        <input
          ref={ref}
          id={id}
          aria-describedby={cn(description ? descId : undefined, error ? errId : undefined) || undefined}
          aria-invalid={error ? 'true' : undefined}
          className={cn(
            inputVariants({ size, state: resolvedState }),
            prefix ? 'pl-9' : undefined,
            suffix ? 'pr-9' : undefined,
            className,
          )}
          {...props}
        />
        {suffix ? (
          <span className="absolute right-3 top-1/2 -translate-y-1/2 text-text-muted">
            {suffix}
          </span>
        ) : null}
      </div>
      {description && !error ? (
        <p id={descId} className="text-caption-sm text-text-muted">
          {description}
        </p>
      ) : null}
      {error ? (
        <p id={errId} role="alert" className="text-caption-sm text-signal-halt">
          {error}
        </p>
      ) : hint ? (
        <p className="text-caption-sm text-text-muted">{hint}</p>
      ) : null}
    </div>
  );
});

export { inputVariants };
