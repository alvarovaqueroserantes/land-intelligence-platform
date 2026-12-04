'use client';

/**
 * Platform · Phase 5 Slice 3.2 — Tabs
 * Wraps @radix-ui/react-tabs. Two variants: `underline` (default — used
 * in info card + memo) and `pills` (used in cognitive board).
 */
import {
  forwardRef,
  type ComponentPropsWithoutRef,
  type ElementRef,
} from 'react';
import * as TabsPrimitive from '@radix-ui/react-tabs';
import { cva, type VariantProps } from 'class-variance-authority';
import { cn } from '@/lib/utils';

export const Tabs = TabsPrimitive.Root;

const tabsListVariants = cva('inline-flex gap-1', {
  variants: {
    variant: {
      underline:
        'border-b border-border-subtle gap-4',
      pills:
        'bg-stone-100 rounded-md p-1',
    },
  },
  defaultVariants: { variant: 'underline' },
});

export const TabsList = forwardRef<
  ElementRef<typeof TabsPrimitive.List>,
  ComponentPropsWithoutRef<typeof TabsPrimitive.List> & VariantProps<typeof tabsListVariants>
>(function TabsList({ className, variant, ...props }, ref) {
  return (
    <TabsPrimitive.List
      ref={ref}
      data-variant={variant ?? 'underline'}
      className={cn(tabsListVariants({ variant }), className)}
      {...props}
    />
  );
});

const tabsTriggerVariants = cva(
  [
    'inline-flex items-center justify-center text-body-sm font-medium select-none',
    'transition-colors duration-micro ease-out-expo',
    'focus-visible:outline-none focus-visible:shadow-focus-green',
    'disabled:opacity-40 disabled:cursor-not-allowed',
  ],
  {
    variants: {
      variant: {
        underline:
          'pb-2 -mb-px border-b-2 border-transparent text-text-secondary ' +
          'hover:text-text-primary ' +
          'data-[state=active]:text-text-primary data-[state=active]:border-brand-green-500',
        pills:
          'h-7 rounded-sm px-3 text-text-secondary hover:text-text-primary ' +
          'data-[state=active]:bg-surface-sheet data-[state=active]:text-text-primary data-[state=active]:shadow-float',
      },
    },
    defaultVariants: { variant: 'underline' },
  },
);

export interface TabsTriggerProps
  extends ComponentPropsWithoutRef<typeof TabsPrimitive.Trigger>,
    VariantProps<typeof tabsTriggerVariants> {}

export const TabsTrigger = forwardRef<
  ElementRef<typeof TabsPrimitive.Trigger>,
  TabsTriggerProps
>(function TabsTrigger({ className, variant, ...props }, ref) {
  return (
    <TabsPrimitive.Trigger
      ref={ref}
      className={cn(tabsTriggerVariants({ variant }), className)}
      {...props}
    />
  );
});

export const TabsContent = forwardRef<
  ElementRef<typeof TabsPrimitive.Content>,
  ComponentPropsWithoutRef<typeof TabsPrimitive.Content>
>(function TabsContent({ className, ...props }, ref) {
  return (
    <TabsPrimitive.Content
      ref={ref}
      className={cn(
        'focus-visible:outline-none focus-visible:shadow-focus-green rounded-sm',
        className,
      )}
      {...props}
    />
  );
});
