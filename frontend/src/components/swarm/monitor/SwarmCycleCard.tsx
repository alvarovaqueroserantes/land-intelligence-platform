'use client';

/**
 * Autonomous Asset-Class Swarm — single-cycle report card.
 *
 * Renders one `SwarmCycleReport`: a header strip of cycle KPIs plus a compact
 * table of its per-desk reports. Desk `action` drives a colored Chip so the
 * spend posture of each desk reads at a glance.
 */
import { Bot, ChevronDown } from 'lucide-react';
import { useState } from 'react';
import { Card, CardKicker } from '@/components/ui-v2/Card';
import { Chip, type ChipProps } from '@/components/ui-v2/Chip';
import { Button } from '@/components/ui-v2/Button';
import type { DeskAction, DeskCycleReport, SwarmCycleReport } from '@/lib/api/swarm';
import { cn } from '@/lib/utils';

const ACTION_META: Record<
  DeskAction,
  { variant: NonNullable<ChipProps['variant']>; label: string }
> = {
  planned: { variant: 'info', label: 'planned' },
  enqueued: { variant: 'proceed', label: 'enqueued' },
  skipped_budget: { variant: 'conditional', label: 'skipped · budget' },
  skipped_disabled: { variant: 'conditional', label: 'skipped · disabled' },
  error: { variant: 'halt', label: 'error' },
};

function actionMeta(action: string): { variant: NonNullable<ChipProps['variant']>; label: string } {
  return ACTION_META[action as DeskAction] ?? { variant: 'neutral', label: action };
}

function fmtDate(iso?: string | null): string {
  if (!iso) return '—';
  const ts = Date.parse(iso);
  if (!Number.isFinite(ts)) return iso;
  return new Date(ts).toISOString().replace('T', ' ').slice(0, 16);
}

function fmtNum(v?: number | null): string {
  if (v == null || !Number.isFinite(v)) return '—';
  return v.toLocaleString('en-US');
}

function KPI({ label, value }: { label: string; value: React.ReactNode }) {
  return (
    <div className="min-w-0">
      <p className="text-caption-xs font-medium uppercase tracking-[0.16em] text-text-muted">
        {label}
      </p>
      <p className="mt-0.5 truncate font-display text-title-sm tabular-nums-strict text-text-primary">
        {value}
      </p>
    </div>
  );
}

export interface SwarmCycleCardProps {
  cycle: SwarmCycleReport;
  /** Render the desk table expanded on mount. Default true. */
  defaultOpen?: boolean;
  className?: string;
}

export function SwarmCycleCard({ cycle, defaultOpen = true, className }: SwarmCycleCardProps) {
  const [open, setOpen] = useState(defaultOpen);
  const desks = cycle.reports ?? [];

  return (
    <Card variant="flat" padding="none" className={cn('overflow-hidden', className)}>
      <header className="flex flex-wrap items-start justify-between gap-3 border-b border-border-subtle p-4">
        <div className="min-w-0">
          <CardKicker>Cycle</CardKicker>
          <p className="mt-1 truncate font-mono text-mono-md text-text-primary">{cycle.cycleId}</p>
          <p className="mt-1 text-caption-sm text-text-muted">
            {fmtDate(cycle.startedAt)}
            {cycle.activeGatv2Version ? ` · GATv2 ${cycle.activeGatv2Version}` : ''}
          </p>
        </div>
        <Chip
          variant={cycle.enabled && cycle.mode === 'live' ? 'proceed' : 'neutral'}
          size="sm"
          prefix={<Bot size={12} strokeWidth={1.5} />}
        >
          {cycle.mode}
        </Chip>
      </header>

      <section className="grid grid-cols-2 gap-4 border-b border-border-subtle p-4 sm:grid-cols-3 lg:grid-cols-5">
        <KPI label="Desks run" value={fmtNum(cycle.desksRun)} />
        <KPI label="Est. cost" value={`${fmtNum(cycle.totalEstimatedCostUnits)} u`} />
        <KPI label="Budget left" value={`${fmtNum(cycle.budgetRemainingUnits)} u`} />
        <KPI label="KG priors" value={fmtNum(cycle.totalKgPriors)} />
        <KPI label="Lessons" value={fmtNum(cycle.lessonsIngested)} />
      </section>

      <div className="flex items-center justify-between px-4 py-2.5">
        <CardKicker>{desks.length} desk{desks.length === 1 ? '' : 's'}</CardKicker>
        {desks.length > 0 ? (
          <Button
            size="xs"
            variant="ghost"
            onClick={() => setOpen((o) => !o)}
            iconRight={
              <ChevronDown
                size={14}
                strokeWidth={1.5}
                className={cn('transition-transform duration-micro', open && 'rotate-180')}
              />
            }
            aria-expanded={open}
          >
            {open ? 'Hide desks' : 'Show desks'}
          </Button>
        ) : null}
      </div>

      {open && desks.length > 0 ? (
        <div className="overflow-x-auto border-t border-border-subtle">
          <table className="w-full border-collapse text-body-sm">
            <thead>
              <tr className="border-b border-border-subtle text-left text-caption-xs font-medium uppercase tracking-[0.12em] text-text-muted">
                <th scope="col" className="px-4 py-2 font-medium">Asset class</th>
                <th scope="col" className="px-4 py-2 font-medium">Action</th>
                <th scope="col" className="px-4 py-2 text-right font-medium">Queries</th>
                <th scope="col" className="px-4 py-2 text-right font-medium">KG priors</th>
                <th scope="col" className="px-4 py-2 font-medium">Specialist</th>
              </tr>
            </thead>
            <tbody>
              {desks.map((desk, i) => (
                <DeskRow key={`${desk.assetClass}-${desk.regionLabel}-${i}`} desk={desk} />
              ))}
            </tbody>
          </table>
        </div>
      ) : null}
    </Card>
  );
}

/** Coloured demand-regime dot: hot=green, neutral=amber, cold=slate. */
function MacroRegimeDot({ regime }: { regime: DeskCycleReport['macroRegimeDemand'] }) {
  const cls =
    regime === 'hot' ? 'bg-emerald-500' : regime === 'cold' ? 'bg-slate-400' : 'bg-amber-500';
  return (
    <span
      className={cn('inline-block h-2 w-2 shrink-0 rounded-full', cls)}
      title={`Macro regime: ${regime}`}
      aria-label={`Macro regime: ${regime}`}
    />
  );
}

/** Compact metric badge appended under the asset-class cell. */
function MiniBadge({ children }: { children: React.ReactNode }) {
  return (
    <span className="inline-flex items-center rounded-sm border border-border-subtle bg-surface-sheet px-1.5 py-0.5 text-caption-xs font-medium tabular-nums-strict text-text-secondary">
      {children}
    </span>
  );
}

function DeskRow({ desk }: { desk: DeskCycleReport }) {
  const meta = actionMeta(desk.action);
  const hasBadges =
    desk.portfolioSites > 0 || desk.fastTrackEligibleCount > 0 || desk.topArbitrageSpreadEur > 0;
  return (
    <tr className="border-b border-border-subtle last:border-b-0 hover:bg-surface-sheet">
      <td className="px-4 py-2.5">
        <div className="flex items-center gap-2">
          <span className="font-medium text-text-primary">{desk.assetClass}</span>
          {desk.regionLabel ? (
            <span className="text-caption-sm text-text-muted">{desk.regionLabel}</span>
          ) : null}
          <MacroRegimeDot regime={desk.macroRegimeDemand} />
        </div>
        {hasBadges ? (
          <div className="mt-1 flex flex-wrap items-center gap-1.5">
            {desk.portfolioSites > 0 ? (
              <MiniBadge>Portfolio: {fmtNum(desk.portfolioSites)}</MiniBadge>
            ) : null}
            {desk.fastTrackEligibleCount > 0 ? (
              <MiniBadge>Fast-track: {fmtNum(desk.fastTrackEligibleCount)}</MiniBadge>
            ) : null}
            {desk.topArbitrageSpreadEur > 0 ? (
              <MiniBadge>Best spread: {fmtNum(desk.topArbitrageSpreadEur)} EUR</MiniBadge>
            ) : null}
          </div>
        ) : null}
      </td>
      <td className="px-4 py-2.5">
        <Chip variant={meta.variant} size="sm">{meta.label}</Chip>
      </td>
      <td className="px-4 py-2.5 text-right tabular-nums-strict text-text-secondary">
        {fmtNum(desk.plannedQueryCount)}
      </td>
      <td className="px-4 py-2.5 text-right tabular-nums-strict text-text-secondary">
        {fmtNum(desk.kgPriorCount)}
      </td>
      <td className="px-4 py-2.5 text-text-secondary">{desk.specialist ?? '—'}</td>
    </tr>
  );
}
