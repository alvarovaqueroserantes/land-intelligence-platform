'use client';

/**
 * Platform · Phase 5 Slice 3.3 — Skeleton
 *
 * Four canonical shapes (InfoCard, ListRow, KPICard, Chart) + a base
 * `Skeleton` primitive for ad-hoc shapes. Stone-200 base, stone-100
 * shimmer, 1400ms cycle, respects prefers-reduced-motion.
 */
import type { HTMLAttributes } from 'react';
import { cn } from '@/lib/utils';

const base = 'block bg-stone-200 motion-safe:animate-pulse rounded-md';

export function Skeleton({ className, ...props }: HTMLAttributes<HTMLDivElement>) {
  return <span className={cn(base, className)} {...props} />;
}

/** Matches slot C info-card eventual shape (~180px tall). */
export function SkeletonInfoCard({ className }: { className?: string }) {
  return (
    <div className={cn('flex flex-col gap-3 p-4', className)} aria-busy="true">
      <Skeleton className="h-3 w-20" />
      <Skeleton className="h-6 w-3/5" />
      <Skeleton className="h-3 w-full" />
      <Skeleton className="h-3 w-4/5" />
      <Skeleton className="h-3 w-3/5" />
      <div className="mt-1 flex gap-1.5">
        <Skeleton className="h-6 w-14 rounded-full" />
        <Skeleton className="h-6 w-12 rounded-full" />
        <Skeleton className="h-6 w-16 rounded-full" />
      </div>
    </div>
  );
}

/** Matches a DataTable row (avatar + title/subtitle + value, ~56px). */
export function SkeletonListRow({ className }: { className?: string }) {
  return (
    <div className={cn('flex items-center gap-3 px-3 py-3', className)} aria-busy="true">
      <Skeleton className="h-8 w-8 rounded-full" />
      <div className="flex-1 space-y-1.5">
        <Skeleton className="h-3 w-1/3" />
        <Skeleton className="h-2.5 w-1/4" />
      </div>
      <Skeleton className="h-3 w-16" />
    </div>
  );
}

/** Matches a KPI hero (label + 36px numeral + delta, ~88px). */
export function SkeletonKPICard({ className }: { className?: string }) {
  return (
    <div className={cn('flex flex-col gap-2 p-4', className)} aria-busy="true">
      <Skeleton className="h-3 w-16" />
      <Skeleton className="h-9 w-24" />
      <Skeleton className="h-3 w-12" />
    </div>
  );
}

/** Matches a chart pane (axis + bars). */
export function SkeletonChart({
  className,
  bars = 6,
}: {
  className?: string;
  bars?: number;
}) {
  return (
    <div
      className={cn('flex h-40 items-end gap-2 border-b border-border-subtle p-3', className)}
      aria-busy="true"
    >
      {Array.from({ length: bars }, (_, i) => (
        <span
          key={i}
          className={cn(base, 'flex-1 opacity-30')}
          style={{ height: `${30 + ((i * 13) % 65)}%` }}
        />
      ))}
    </div>
  );
}
